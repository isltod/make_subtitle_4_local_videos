"""
The job list and the single worker thread that processes it.

Jobs belong to the server, not to the page: closing or refreshing the browser never affects them.
Exactly one job runs at a time (two at once overload the GPU).
"""
import json
import os
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import List, Optional

from config import SUPPORTED_AUDIO_EXTS, SUPPORTED_SUBTITLE_EXTS, SUPPORTED_VIDEO_EXTS, TEMP_DIR
from core.assets import missing_cublas_bytes, missing_model_bytes
from core.cleaner_translator import GeminiSubtitleCleaner
from core.pipeline import SoftStopRequested, SubtitlePipeline
from core.subtitle_parser import SubtitleParser
from core.transcriber import WhisperTranscriber
from webapp import settings
from webapp.settings import UserError

QUEUE_FILE = TEMP_DIR / "queue.json"

WAITING, RUNNING, PAUSED, DONE, FAILED = "waiting", "running", "paused", "done", "failed"


class _Closing(BaseException):
    """Raised inside a running job when the server shuts down (the last checkpoint is kept)."""


@dataclass
class Job:
    id: str
    path: str
    status: str = WAITING
    found_subtitle: Optional[str] = None  # same-name subtitle next to the video
    use_found: bool = True  # translate that subtitle instead of running speech recognition
    done_minutes: Optional[float] = None  # where an unfinished run stopped
    note: str = ""  # result or error shown in the list
    lines: int = 0
    untranslated: int = 0
    elapsed: float = 0.0
    # Live values of the running job (not saved)
    message: str = ""
    percent: float = 0.0
    eta: Optional[float] = None
    saved_minutes: Optional[float] = None
    stopping: bool = False
    device: str = ""

    @property
    def output(self) -> Path:
        p = Path(self.path)
        return p.with_name(f"{p.stem}.ko.srt")

    @property
    def is_subtitle(self) -> bool:
        return Path(self.path).suffix.lower() in SUPPORTED_SUBTITLE_EXTS


_SAVED_FIELDS = ("id", "path", "status", "found_subtitle", "use_found", "done_minutes", "note", "lines", "untranslated", "elapsed")
_MINUTES = re.compile(r"([\d.]+)분 / ([\d.]+)분")
_BLOCK_DONE = re.compile(r"~([\d.]+)분 구간 번역 완료")


def _is_untranslated(text: str) -> bool:
    return not re.search(r"[가-힣]", text) and re.search(r"[^\W\d_]", text) is not None


class JobManager:
    def __init__(self):
        self._cond = threading.Condition(threading.RLock())
        self._active = False  # the worker may take the next job
        self._stop = False  # soft stop requested
        self._closing = False
        self._prep_requested = False
        self.prep = {"running": False, "message": "", "fraction": 0.0, "error": ""}
        self.jobs: List[Job] = self._load()
        self._worker = threading.Thread(target=self._loop, name="job-worker", daemon=True)
        self._worker.start()

    # ------------------------------------------------------------ list
    def _load(self) -> List[Job]:
        try:
            rows = json.loads(QUEUE_FILE.read_text(encoding="utf-8"))
            known = {f.name for f in fields(Job)}
            jobs = [Job(**{k: v for k, v in row.items() if k in known}) for row in rows]
        except (OSError, ValueError, TypeError, AttributeError):
            return []
        for job in jobs:
            if job.status in (RUNNING, PAUSED) or (job.status == DONE and not job.output.exists()):
                self._reset(job)  # the program ended mid-job, or the result is gone
        return jobs

    def _save(self) -> None:
        rows = [{k: getattr(j, k) for k in _SAVED_FIELDS} for j in self.jobs]
        try:
            tmp = QUEUE_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, QUEUE_FILE)
        except OSError as e:
            print(f"⚠️ 작업 목록을 저장하지 못했습니다: {e}")

    @staticmethod
    def _reset(job: Job) -> None:
        """Back to the state the files on disk say: unfinished run or not started."""
        job.done_minutes = SubtitlePipeline.checkpoint_minutes(job.path)
        job.status = WAITING if job.done_minutes is None else PAUSED
        job.note, job.lines, job.untranslated, job.elapsed = "", 0, 0, 0.0
        job.message, job.percent, job.eta, job.saved_minutes, job.stopping = "", 0.0, None, None, False

    def add(self, paths: List[str], recursive: bool = False) -> dict:
        found: List[Path] = []
        for raw in paths:
            p = Path(raw.strip().strip('"'))
            if not p.is_absolute() or not p.exists():
                raise UserError(f"찾을 수 없는 경로예요: {raw.strip()}")
            if p.is_dir():
                for root, dirs, files in os.walk(p):
                    if not recursive:
                        dirs.clear()
                    dirs.sort()
                    found += [Path(root) / f for f in sorted(files) if Path(f).suffix.lower() in SUPPORTED_VIDEO_EXTS]
            elif p.suffix.lower() in SUPPORTED_VIDEO_EXTS | SUPPORTED_AUDIO_EXTS | SUPPORTED_SUBTITLE_EXTS:
                found.append(p)
            else:
                raise UserError(f"지원하지 않는 형식이에요: {p.name}")

        new = [self._new_job(p.resolve()) for p in found]
        with self._cond:
            listed = {os.path.normcase(j.path) for j in self.jobs}
            added = []
            for job in new:
                key = os.path.normcase(job.path)
                if key not in listed:
                    listed.add(key)
                    added.append(job)
            self.jobs += added
            self._save()
            self._cond.notify_all()
        return {"found": len(found), "added": len(added), "already_done": sum(j.status == DONE for j in added)}

    def _new_job(self, path: Path) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], path=str(path))
        self._reset(job)
        if not job.is_subtitle:
            sub = SubtitlePipeline._find_existing_subtitle(path)
            job.found_subtitle = sub.name if sub else None
            job.use_found = job.done_minutes is None  # an unfinished run was already using the audio
        if job.status == WAITING and job.output.exists():
            job.status, job.note = DONE, "전에 만든 자막이 있어요"
            self._count_lines(job)
        return job

    @staticmethod
    def _count_lines(job: Job) -> None:
        try:
            items = SubtitleParser.load(job.output)
        except Exception:
            return
        job.lines = len(items)
        job.untranslated = sum(_is_untranslated(i.text) for i in items)

    def get(self, job_id: str) -> Job:
        with self._cond:
            for job in self.jobs:
                if job.id == job_id:
                    return job
        raise UserError("목록에 없는 작업이에요. 화면을 새로 고쳐 주세요.")

    def remove(self, job_id: str) -> None:
        """Takes a job off the list. Files are never touched."""
        with self._cond:
            job = self.get(job_id)
            if job.status == RUNNING:
                raise UserError("진행 중인 영상은 먼저 멈춰 주세요.")
            self.jobs.remove(job)
            self._save()

    def clear_done(self) -> None:
        with self._cond:
            self.jobs = [j for j in self.jobs if j.status != DONE]
            self._save()

    def set_source(self, job_id: str, use_found: bool) -> None:
        with self._cond:
            job = self.get(job_id)
            if job.status == RUNNING:
                raise UserError("진행 중에는 바꿀 수 없어요.")
            job.use_found = use_found
            self._save()

    # ------------------------------------------------------------ run / stop
    def start(self, job_id: Optional[str] = None) -> None:
        """Starts everything unfinished, or puts one job first (again, if it was finished) and starts."""
        if not settings.gemini_key():
            raise UserError("번역에 쓸 Gemini API 키를 먼저 연결해 주세요.")
        with self._cond:
            if self.prep["running"]:
                raise UserError("필요한 파일을 내려받는 중이에요. 끝나면 시작해 주세요.")
            if self._stop:
                raise UserError("멈추는 중이에요. 정리가 끝나면 다시 시작해 주세요.")
            if job_id:
                job = self.get(job_id)
                if job.status == RUNNING:
                    return
                self._reset(job)
                self.jobs.remove(job)
                first = next((i for i, j in enumerate(self.jobs) if j.status in (WAITING, PAUSED)), len(self.jobs))
                self.jobs.insert(first, job)
                self._save()
            elif not self._next():
                raise UserError("시작할 영상이 없어요.")
            self._active = True
            self._cond.notify_all()

    def stop(self) -> None:
        """Soft stop: the running job translates and saves what it has, then the queue rests."""
        with self._cond:
            if self._active or self.prep["running"]:
                self._stop = True
                for job in self.jobs:
                    job.stopping = job.status == RUNNING

    def prepare(self) -> None:
        with self._cond:
            if self._active or self.prep["running"]:
                raise UserError("지금은 다른 작업이 진행 중이에요.")
            self.prep = {"running": True, "message": "내려받기 준비 중", "fraction": 0.0, "error": ""}
            self._prep_requested = True
            self._cond.notify_all()

    def close(self, timeout: float = 20.0) -> None:
        with self._cond:
            self._closing = True
            self._cond.notify_all()
        self._worker.join(timeout)
        if not self._worker.is_alive():
            WhisperTranscriber._invalidate_model_cache()

    def _next(self) -> Optional[Job]:
        return next((j for j in self.jobs if j.status in (WAITING, PAUSED)), None)

    # ------------------------------------------------------------ worker
    def _loop(self) -> None:
        while True:
            with self._cond:
                while not (self._closing or self._prep_requested or self._active):
                    self._cond.wait()
                if self._closing:
                    return
                prep, self._prep_requested = self._prep_requested, False
                job = None
                if not prep:
                    job = None if self._stop else self._next()
                    if job is None:
                        self._active = self._stop = False
                    else:
                        self._reset(job)
                        job.status, job.message = RUNNING, "준비 중"
                        self._save()
            try:
                if prep:
                    self._run_prepare()
                elif job:
                    self._run_job(job)
                else:
                    WhisperTranscriber._invalidate_model_cache()  # idle: give the GPU memory back
            except _Closing:
                return
            except Exception as e:  # keep the worker alive whatever happens
                print(f"⚠️ 작업 스레드 오류: {e}")

    def _run_prepare(self) -> None:
        def progress(message: str, fraction: float):
            if self._closing:
                raise _Closing()
            if self._stop:
                raise SoftStopRequested()
            self.prep.update(message=message, fraction=fraction)

        error = ""
        try:
            options = settings.engine_options(settings.load())
            stt = WhisperTranscriber(**options)
            stt.prepare(progress)
            if stt.device != options["device"]:
                error = "GPU 가속 파일을 받지 못했어요. 이대로 시작하면 CPU로 느리게 진행돼요."
        except SoftStopRequested:
            pass
        except Exception as e:
            error = str(e)
        finally:
            with self._cond:
                self._stop = False
                self.prep = {"running": False, "message": "", "fraction": 0.0, "error": error}

    def _run_job(self, job: Job) -> None:
        started = time.time()
        raised = False
        anchor = None  # (time, percent) where steady progress began, for the remaining-time estimate
        chosen = settings.load()

        try:
            if not Path(job.path).exists():
                raise UserError("영상 파일을 찾을 수 없어요. 옮기거나 이름을 바꿨는지 확인해 주세요.")
            stt = WhisperTranscriber(**settings.engine_options(chosen))
            pipeline = SubtitlePipeline(stt=stt, cleaner=GeminiSubtitleCleaner(model_name=chosen["gemini_model"]))

            def progress(message: str, percent: float):
                nonlocal raised, anchor
                if self._closing:
                    raise _Closing()
                text = re.sub(r"^[^\w\[(]+", "", message)
                minutes = _MINUTES.search(text)
                recognizing = "음성 인식(STT) 진행 중" in text
                if recognizing and minutes:
                    text = f"음성 인식 {float(minutes[1]):.0f}분 / {float(minutes[2]):.0f}분"
                block = _BLOCK_DONE.search(text)
                now = time.time()
                if anchor is None and percent >= 10 and (recognizing or job.is_subtitle or (job.found_subtitle and job.use_found)):
                    anchor = (now, percent)
                eta = job.eta
                if anchor and now - anchor[0] >= 20 and percent - anchor[1] >= 1:
                    eta = max(0.0, 98 - percent) * (now - anchor[0]) / (percent - anchor[1])
                with self._cond:
                    job.message, job.percent, job.eta = text, percent, eta
                    job.device, job.elapsed = stt.device, now - started
                    if block:
                        job.saved_minutes = float(block[1])
                if self._stop and not raised:
                    raised = True
                    raise SoftStopRequested()

            pipeline.process_file(
                input_path=job.path,
                output_srt_path=job.output,
                source_language=chosen["language"] or None,
                custom_instructions=chosen["instructions"].strip() or None,
                progress_callback=progress,
                use_found_subtitle=job.use_found,
            )
            status, note = DONE, ""
        except SoftStopRequested as stop:
            status = PAUSED if SubtitlePipeline.has_checkpoint(job.path) else WAITING
            note = f"번역 {stop.translated_items}줄 저장됨" if stop.partial_srt else ""
        except _Closing:
            raise
        except Exception as e:
            status, note = FAILED, str(e) or type(e).__name__

        with self._cond:
            job.status, job.note, job.stopping, job.eta, job.message = status, note, False, None, ""
            job.elapsed = time.time() - started
            job.done_minutes = None if status == DONE else SubtitlePipeline.checkpoint_minutes(job.path)
            if status == DONE:
                self._count_lines(job)
            self._save()

    # ------------------------------------------------------------ subtitle view / edit
    @staticmethod
    def _version(path: Path) -> str:
        st = path.stat()
        return f"{st.st_mtime_ns}-{st.st_size}"

    def _editable(self, job: Job) -> bool:
        # An unfinished run rewrites the file from its checkpoint, which would discard edits.
        return job.status == DONE

    def read_subtitle(self, job_id: str) -> dict:
        job = self.get(job_id)
        if not job.output.exists():
            raise UserError("아직 만들어진 자막이 없어요.")
        version = self._version(job.output)
        return {
            "file": job.output.name,
            "version": version,
            "editable": self._editable(job),
            "lines": [
                {"id": i.index, "start": i.start_ms, "end": i.end_ms, "text": i.text, "check": _is_untranslated(i.text)}
                for i in SubtitleParser.load(job.output)
            ],
        }

    def write_subtitle(self, job_id: str, version: str, changes: dict) -> dict:
        """Applies {line id: new text}; an empty text removes the line."""
        with self._cond:
            job = self.get(job_id)
            if not self._editable(job):
                raise UserError("자막이 완성된 뒤에 고칠 수 있어요.")
            if not job.output.exists() or self._version(job.output) != version:
                raise UserError("그 사이 자막 파일이 다른 곳에서 바뀌었어요. 다시 불러온 뒤 고쳐 주세요.")
            items = SubtitleParser.load(job.output)
            for item in items:
                if item.index in changes:
                    # a blank line inside a cue would end it in .srt
                    rows = [r.strip() for r in changes[item.index].splitlines()]
                    item.text = "\n".join(r for r in rows if r)
            tmp = job.output.with_name(job.output.name + ".tmp")
            SubtitleParser.save_srt([i for i in items if i.text], tmp)
            os.replace(tmp, job.output)
            self._count_lines(job)
            self._save()
        return self.read_subtitle(job_id)

    # ------------------------------------------------------------ state for the page
    def state(self) -> dict:
        chosen = settings.load()
        key = settings.gemini_key()
        with self._cond:
            jobs = []
            for j in self.jobs:
                row = asdict(j)
                p = Path(j.path)
                row.update(name=p.name, folder=str(p.parent), subtitle_input=j.is_subtitle)
                row["elapsed"] = round(j.elapsed)
                row["eta"] = None if j.eta is None else round(j.eta)
                row["percent"] = round(j.percent, 1)
                jobs.append(row)
            running, stopping, prep = self._active, self._stop, dict(self.prep)
        return {
            "running": running,
            "stopping": stopping,
            "prep": prep,
            "jobs": jobs,
            "settings": chosen,
            "key": key[-4:] if key else "",
            "missing": {
                "model": missing_model_bytes(chosen["whisper_model"]),
                "gpu": missing_cublas_bytes() if settings.uses_gpu(chosen) else 0,
            },
            "uses_gpu": settings.uses_gpu(chosen),
        }
