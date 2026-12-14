import hashlib
import json
import os
import time
from pathlib import Path
from typing import List, Optional, Callable, Dict, Any

from config import (
    SUPPORTED_VIDEO_EXTS,
    SUPPORTED_SUBTITLE_EXTS,
    SUPPORTED_AUDIO_EXTS,
    CHECKPOINT_BLOCK_MINUTES,
    CHECKPOINT_COOLDOWN_SEC,
    CHECKPOINT_DIR,
)

CHECKPOINT_VERSION = 1
from core.audio_extractor import AudioExtractor, audio_extractor
from core.transcriber import WhisperTranscriber, transcriber
from core.cleaner_translator import GeminiSubtitleCleaner, cleaner_translator
from core.subtitle_parser import SubtitleParser, SubtitleItem


class SubtitlePipeline:
    """End-to-end pipeline for generating clean Korean subtitles from local videos or existing subtitle files."""

    def __init__(
        self,
        extractor: Optional[AudioExtractor] = None,
        stt: Optional[WhisperTranscriber] = None,
        cleaner: Optional[GeminiSubtitleCleaner] = None,
    ):
        self.extractor = extractor or audio_extractor
        self.stt = stt or transcriber
        self.cleaner = cleaner or cleaner_translator

    def process_file(
        self,
        input_path: str | Path,
        existing_subtitle_path: Optional[str | Path] = None,
        output_srt_path: Optional[str | Path] = None,
        source_language: Optional[str] = None,
        custom_instructions: Optional[str] = None,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> Path:
        """
        Processes a single video or subtitle file and generates a clean Korean .srt file.

        Args:
            input_path: Path to the video, audio, or subtitle file.
            existing_subtitle_path: Optional path to an existing foreign/dirty subtitle file.
            output_srt_path: Optional custom output path for the final .ko.srt.
            source_language: Optional hint for audio language (e.g. 'en', 'ja', 'zh').
            custom_instructions: Optional instructions for Gemini (character tone, glossary).
            progress_callback: Optional callback(message, progress_percent_0_to_100).

        Returns:
            Path to the generated clean .srt file.
        """
        input_file = Path(input_path).resolve()
        if not input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")

        suffix = input_file.suffix.lower()

        # Determine default output path if not specified
        if output_srt_path is None:
            # e.g., "video.mp4" -> "video.ko.srt"
            if suffix in SUPPORTED_SUBTITLE_EXTS and not input_file.name.endswith(".ko.srt"):
                output_srt_path = input_file.with_name(f"{input_file.stem}.ko.srt")
            else:
                output_srt_path = input_file.with_name(f"{input_file.stem}.ko.srt")
        else:
            output_srt_path = Path(output_srt_path).resolve()

        def notify(msg: str, pct: float):
            if progress_callback:
                progress_callback(msg, pct)
            print(f"[{pct:5.1f}%] {msg}")

        # Case A: Input is directly a Subtitle file
        if suffix in SUPPORTED_SUBTITLE_EXTS:
            notify(f"📄 기존 자막 파일 로드 중: {input_file.name}", 10.0)
            items = SubtitleParser.load(input_file)
            
            def sub_callback(current, total, msg):
                pct = 20.0 + (current / max(1, total)) * 70.0
                notify(f"✨ {msg}", pct)

            items = self.cleaner.process_subtitles(
                items=items,
                custom_instructions=custom_instructions,
                progress_callback=sub_callback,
            )
            notify(f"💾 최종 한국어 자막 저장 중: {output_srt_path.name}", 92.0)
            out_file = SubtitleParser.save_srt(items, output_srt_path, use_translated=True)
            notify(f"🎉 자막 생성 완료: {out_file}", 100.0)
            return out_file

        # Case B: Input is a Video or Audio file with an explicit existing subtitle file
        if existing_subtitle_path and Path(existing_subtitle_path).exists():
            sub_file = Path(existing_subtitle_path).resolve()
            notify(f"📄 지정된 자막 파일 로드: {sub_file.name}", 10.0)
            items = SubtitleParser.load(sub_file)

            def sub_callback(current, total, msg):
                pct = 20.0 + (current / max(1, total)) * 70.0
                notify(f"✨ {msg}", pct)

            items = self.cleaner.process_subtitles(
                items=items,
                custom_instructions=custom_instructions,
                progress_callback=sub_callback,
            )
            notify(f"💾 최종 한국어 자막 저장 중: {output_srt_path.name}", 92.0)
            out_file = SubtitleParser.save_srt(items, output_srt_path, use_translated=True)
            notify(f"🎉 자막 생성 완료: {out_file}", 100.0)
            return out_file

        # Check if an existing same-named subtitle exists in the same folder
        auto_found_sub = self._find_existing_subtitle(input_file)
        if auto_found_sub:
            notify(f"🔍 동일 폴더 내 기존 자막 자동 감지: {auto_found_sub.name}", 10.0)
            items = SubtitleParser.load(auto_found_sub)

            def sub_callback(current, total, msg):
                pct = 20.0 + (current / max(1, total)) * 70.0
                notify(f"✨ {msg}", pct)

            items = self.cleaner.process_subtitles(
                items=items,
                custom_instructions=custom_instructions,
                progress_callback=sub_callback,
            )
            notify(f"💾 최종 한국어 자막 저장 중: {output_srt_path.name}", 92.0)
            out_file = SubtitleParser.save_srt(items, output_srt_path, use_translated=True)
            notify(f"🎉 자막 생성 완료: {out_file}", 100.0)
            return out_file

        # Case C: Video / Audio without subtitle -> STT + Translation, block by block with checkpoints
        return self._process_media_resumable(
            input_file, output_srt_path, source_language, custom_instructions, notify
        )

    # ------------------------------------------------------------------
    # Checkpointed STT + translation for long media
    # ------------------------------------------------------------------
    @staticmethod
    def checkpoint_path(input_file: str | Path) -> Path:
        """Checkpoint file for this exact media file (changes if the file is replaced or edited)."""
        p = Path(input_file).resolve()
        st = p.stat()
        key = hashlib.sha1(f"{p}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")).hexdigest()[:16]
        return CHECKPOINT_DIR / f"{key}.json"

    @classmethod
    def has_checkpoint(cls, input_file: str | Path) -> bool:
        try:
            return cls.checkpoint_path(input_file).exists()
        except OSError:
            return False

    @staticmethod
    def _save_checkpoint(path: Path, state: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)  # atomic: a crash mid-write never corrupts the checkpoint

    @staticmethod
    def _load_checkpoint(path: Path) -> Optional[dict]:
        if not path.exists():
            return None
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            if state.get("version") == CHECKPOINT_VERSION:
                return state
        except (OSError, ValueError):
            pass
        return None

    @staticmethod
    def _items_from_state(state: dict) -> List[SubtitleItem]:
        return [
            SubtitleItem(
                index=i,
                start_ms=d["start_ms"],
                end_ms=d["end_ms"],
                text=d["text"],
                translated_text=d.get("translated_text"),
            )
            for i, d in enumerate(state["translated_items"], start=1)
        ]

    def _process_media_resumable(
        self,
        input_file: Path,
        output_srt_path: Path,
        source_language: Optional[str],
        custom_instructions: Optional[str],
        notify: Callable[[str, float], None],
    ) -> Path:
        """
        Transcribes and translates in blocks of CHECKPOINT_BLOCK_MINUTES of audio.
        After each block: translation is appended to the .ko.srt (usable partial result) and the
        checkpoint is saved. Re-running the same file after a crash resumes from the checkpoint.
        """
        ckpt_path = self.checkpoint_path(input_file)
        state = self._load_checkpoint(ckpt_path)
        if state:
            done_min = state["stt_segments"][-1]["end"] / 60 if state["stt_segments"] else 0.0
            notify(
                f"⏯️ 이전 작업 이어하기: 음성 인식 {done_min:.1f}분, "
                f"번역 {len(state['translated_items'])}개 항목까지 완료된 지점부터 재개합니다.",
                5.0,
            )
        else:
            state = {
                "version": CHECKPOINT_VERSION,
                "source": str(input_file),
                "language": source_language,
                "duration": None,
                "stt_segments": [],
                "stt_complete": False,
                "translated_upto": 0,  # number of stt_segments already translated
                "translated_items": [],
            }

        block_sec = max(0.0, CHECKPOINT_BLOCK_MINUTES * 60)
        last_save = [time.time()]

        def progress_pct() -> float:
            dur = state.get("duration") or 0
            done = state["stt_segments"][-1]["end"] if state["stt_segments"] else 0.0
            return 10.0 + 88.0 * min(1.0, done / dur) if dur else 10.0

        def translate_pending(final: bool) -> None:
            pending = state["stt_segments"][state["translated_upto"]:]
            if pending:
                span = ""
                prev_items = state["translated_items"]
                items = self.stt.segments_to_items(
                    pending,
                    state["language"],
                    start_index=len(prev_items) + 1,
                    min_start_ms=prev_items[-1]["end_ms"] if prev_items else 0,
                )
                if items:
                    span = f"{items[0].start_ms/60000:.1f}~{items[-1].end_ms/60000:.1f}분"

                    def sub_callback(current, total, msg):
                        notify(f"✨ [{span} 구간] {msg}", progress_pct())

                    items = self.cleaner.process_subtitles(
                        items=items,
                        custom_instructions=custom_instructions,
                        progress_callback=sub_callback,
                    )
                    prev_items.extend(
                        {
                            "start_ms": it.start_ms,
                            "end_ms": it.end_ms,
                            "text": it.text,
                            "translated_text": it.translated_text,
                        }
                        for it in items
                    )
                state["translated_upto"] += len(pending)
                self._save_checkpoint(ckpt_path, state)
                last_save[0] = time.time()
                if not final:
                    SubtitleParser.save_srt(self._items_from_state(state), output_srt_path, use_translated=True)
                    notify(f"💾 {span} 구간 번역 완료 — 중간 결과 저장됨", progress_pct())
            if not final and CHECKPOINT_COOLDOWN_SEC > 0:
                notify(f"🧊 GPU 휴식 {CHECKPOINT_COOLDOWN_SEC:.0f}초...", progress_pct())
                time.sleep(CHECKPOINT_COOLDOWN_SEC)

        def on_segment(seg_dict: dict, lang: str) -> None:
            state["language"] = state["language"] or lang
            state["stt_segments"].append(seg_dict)
            pending = state["stt_segments"][state["translated_upto"]:]
            if block_sec > 0 and pending[-1]["end"] - pending[0]["start"] >= block_sec:
                translate_pending(final=False)
            elif time.time() - last_save[0] >= 15.0:
                self._save_checkpoint(ckpt_path, state)
                last_save[0] = time.time()

        temp_wav_path = None
        try:
            if not state["stt_complete"]:
                notify(f"🎵 동영상에서 오디오 추출 중 (FFmpeg): {input_file.name}", 7.0)
                temp_wav_path = self.extractor.extract_audio(input_file)

                hw_label = f"GPU ({self.stt.device_index})" if self.stt.device == "cuda" else "CPU"
                notify(f"🎙️ 로컬 {hw_label} 음성 인식(STT) 준비 중...", 10.0)

                def stt_callback(idx, current_sec, total_sec, msg):
                    if total_sec > 1.0:
                        state["duration"] = total_sec
                    notify(f"🎙️ {msg}", progress_pct())

                start_offset = state["stt_segments"][-1]["end"] if state["stt_segments"] else 0.0
                self.stt.transcribe_segments(
                    audio_path=temp_wav_path,
                    language=state["language"],
                    progress_callback=stt_callback,
                    start_offset=start_offset,
                    on_segment=on_segment,
                )
                state["stt_complete"] = True
                self._save_checkpoint(ckpt_path, state)

            # Translate whatever is left after the last full block
            translate_pending(final=True)

            notify(f"💾 최종 한국어 자막 저장 중: {output_srt_path.name}", 99.0)
            out_file = SubtitleParser.save_srt(self._items_from_state(state), output_srt_path, use_translated=True)
            try:
                ckpt_path.unlink()
            except OSError:
                pass
            notify(f"🎉 자막 생성 완료: {out_file}", 100.0)
            return out_file

        finally:
            # Cleanup temporary wav file
            if temp_wav_path and Path(temp_wav_path).exists():
                try:
                    Path(temp_wav_path).unlink()
                except Exception:
                    pass

    def process_folder(
        self,
        folder_path: str | Path,
        recursive: bool = False,
        source_language: Optional[str] = None,
        custom_instructions: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> List[Path]:
        """
        Batch processes all supported video files in a folder.
        """
        folder = Path(folder_path).resolve()
        if not folder.exists() or not folder.is_dir():
            raise NotADirectoryError(f"Directory not found: {folder}")

        files: List[Path] = []
        pattern = "**/*" if recursive else "*"
        for p in folder.glob(pattern):
            if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTS:
                files.append(p)

        total_files = len(files)
        print(f"\n📁 폴더 내 처리 대상 영상 파일: 총 {total_files}개 발견")
        generated_files: List[Path] = []

        for idx, file_path in enumerate(files, start=1):
            print(f"\n==================================================")
            print(f"🎬 [{idx}/{total_files}] 처리 중: {file_path.name}")
            print(f"==================================================")

            if progress_callback:
                progress_callback(idx, total_files, f"처리 중: {file_path.name}")

            try:
                out_srt = self.process_file(
                    input_path=file_path,
                    source_language=source_language,
                    custom_instructions=custom_instructions,
                )
                generated_files.append(out_srt)
            except Exception as e:
                print(f"❌ 오류 발생 ({file_path.name}): {e}")

        return generated_files

    @staticmethod
    def _find_existing_subtitle(video_path: Path) -> Optional[Path]:
        """Searches for existing subtitle file matching the video name in the same directory."""
        parent = video_path.parent
        stem = video_path.stem
        # Candidates to look for: video.srt, video.en.srt, video.smi, video.SMI, etc.
        for ext in SUPPORTED_SUBTITLE_EXTS:
            for cand in [parent / f"{stem}{ext}", parent / f"{stem}{ext.upper()}"]:
                if cand.exists() and not cand.name.endswith(".ko.srt"):
                    return cand
            # Common language suffixes: .en, .ja, .zh, .und, .eng, .jpn, .kor
            for lang in ["en", "ja", "zh", "und", "eng", "jpn", "kor"]:
                for cand_lang in [parent / f"{stem}.{lang}{ext}", parent / f"{stem}.{lang}{ext.upper()}"]:
                    if cand_lang.exists() and not cand_lang.name.endswith(".ko.srt"):
                        return cand_lang
        return None


# Quick singleton instance
pipeline = SubtitlePipeline()
