import atexit
import gc
import os
import queue
import re
import sys
import threading
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Callable

import numpy as np
from faster_whisper import WhisperModel

from config import (
    WHISPER_MODEL_SIZE,
    WHISPER_DEVICE,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE_INDEX,
    WHISPER_BEAM_SIZE,
    WHISPER_VAD_FILTER,
    get_hardware_config,
)
from core.assets import AssetError, ensure_cublas, ensure_model
from core.audio_extractor import audio_extractor
from core.cuda_runtime import activate_cublas
from core.subtitle_parser import SubtitleItem, SubtitleParser
from core.text_cleanup import collapse_repetitions


class _ModelOwnerThread:
    """
    Runs everything that touches a CTranslate2 model (create / infer / destroy) on ONE long-lived thread.

    CTranslate2 ties GPU allocations to the thread that created the model. Streamlit runs every
    script run on its own short-lived thread, so a model created in run #1 and released in run #2
    (preset change, page refresh, CUDA recovery) or at interpreter shutdown crashed the whole
    process with a native access violation / heap corruption (0xc0000005 / 0xc0000374) inside
    ctranslate2.dll. Inferring on another thread than the creating one makes the process abort at
    exit (0xc0000409), so inference goes through run() / iterate() as well.
    """

    def __init__(self):
        self._jobs: "queue.Queue" = queue.Queue()
        self._retired: list = []
        self._thread = threading.Thread(target=self._loop, name="ct2-model-owner", daemon=True)
        self._thread.start()
        atexit.register(self.shutdown)

    def _loop(self):
        while True:
            job = self._jobs.get()
            if job is None:
                return
            fn, box = job
            try:
                box["result"] = fn()
            except BaseException as e:  # forwarded to the caller
                box["error"] = e
            finally:
                box["done"].set()
                del job, fn, box

    def run(self, fn):
        """Runs fn() on the owner thread and returns its result (re-raising its exception)."""
        if threading.current_thread() is self._thread or not self._thread.is_alive():
            return fn()
        box = {"done": threading.Event()}
        self._jobs.put((fn, box))
        box["done"].wait()
        if "error" in box:
            err = box.pop("error")
            raise err
        return box.get("result")

    def iterate(self, generator):
        """Yields generator's items to the calling thread while computing them on the owner thread."""
        end = object()
        try:
            while True:
                item = self.run(lambda: next(generator, end))
                if item is end:
                    return
                yield item
        finally:
            self.run(generator.close)

    def release_cached(self, owner_cls) -> None:
        """Detaches owner_cls's cached model and frees it on the owner thread only."""
        if owner_cls._model_instance is not None:
            self._retired.append(owner_cls._model_instance)
        owner_cls._model_instance = None
        owner_cls._model_key = None
        self.run(self._drain)

    def _drain(self):
        # Only drop a model when the retired list holds its last reference, so its destructor is
        # guaranteed to run here. Models still referenced elsewhere (e.g. a lingering traceback
        # of an interrupted run) stay parked and are retried on the next drain.
        keep = []
        while self._retired:
            m = self._retired.pop()
            if sys.getrefcount(m) > 2:  # local `m` + getrefcount argument
                keep.append(m)
            del m
        self._retired.extend(keep)
        gc.collect()

    def shutdown(self):
        """Frees the model, then ends the thread so its CUDA state is gone before the process exits."""
        if not self._thread.is_alive():
            return
        try:
            self.release_cached(WhisperTranscriber)
        except Exception:
            pass
        self._jobs.put(None)
        self._thread.join(timeout=15)


_MODEL_OWNER = _ModelOwnerThread()


class WhisperTranscriber:
    """Wraps faster-whisper for speech-to-text transcription on GPU/CPU with sleep/resume recovery."""

    _model_instance: Optional[WhisperModel] = None
    _model_key: Optional[tuple] = None

    # Language-specific punctuated prompts prevent Whisper large-v3 from slipping into
    # lowercase/no-punctuation mode when condition_on_previous_text=False.
    PUNCTUATION_PROMPTS = {
        "en": "Hello! Wait a second. What happened? Really? Yes, I understand.",
        "ja": "こんにちは。本当ですか？はい、分かりました！ちょっと待ってください。",
        "ko": "안녕하세요. 정말인가요? 네, 알겠습니다! 잠깐만요.",
        "zh": "你好。真的吗？是的，我明白了！请等一下。",
        "fr": "Bonjour ! Attendez une seconde. Que s'est-il passé ? Vraiment ? Oui, je comprends.",
        "de": "Hallo! Warte mal. Was ist passiert? Wirklich? Ja, ich verstehe.",
        "es": "¡Hola! Espera un segundo. ¿Qué pasó? ¿De verdad? Sí, entiendo.",
    }

    _CUDA_ERROR_MARKERS = (
        "cuda",
        "cublas",
        "cudnn",
        "parallel_for",
        "invalid device",
        "device ordinal",
        "out of memory",
        "gpu is lost",
    )

    _HALLUCINATION_SUBSTRINGS = (
        "dimatorzok",
        "amara.org",
        "subtitles by",
        "captions by",
        "transcribed by",
        "продолжение следует",
        "субтитры сделал",
        "синема",
        "시청해 주셔서 감사합니다",
        "구독과 좋아요",
    )

    _HALLUCINATION_EXACT = {
        "to be continued",
        "thank you for watching",
        "thanks for watching",
        "subscribe",
    }

    def __init__(
        self,
        model_size: str = WHISPER_MODEL_SIZE,
        device: str = WHISPER_DEVICE,
        compute_type: str = WHISPER_COMPUTE_TYPE,
        vad_filter: bool = WHISPER_VAD_FILTER,
        device_index: int = WHISPER_DEVICE_INDEX,
        beam_size: int = WHISPER_BEAM_SIZE,
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.vad_filter = vad_filter
        self.device_index = device_index
        self.beam_size = beam_size

    @classmethod
    def _invalidate_model_cache(cls):
        """Releases cached WhisperModel instance so a fresh CUDA or CPU context can be created."""
        _MODEL_OWNER.release_cached(cls)

    @classmethod
    def _is_cuda_runtime_error(cls, err: Exception) -> bool:
        msg = str(err).lower()
        return any(marker in msg for marker in cls._CUDA_ERROR_MARKERS)

    def prepare(self, progress: Optional[Callable[[str, float], None]] = None) -> str:
        """
        Makes sure the model (and cuBLAS for GPU runs) is on disk, downloading what is missing.
        Falls back to CPU when the GPU files cannot be obtained. Returns the model path.
        """
        if self.device == "cuda":
            try:
                ensure_cublas(progress)
            except (AssetError, OSError) as e:
                print(f"⚠️ {e} CPU 모드(int8)로 진행합니다.")
            if not activate_cublas():
                self.device, self.device_index, self.compute_type = "cpu", 0, "int8"
        return ensure_model(self.model_size, progress)

    def _get_model(self) -> WhisperModel:
        """Loads and caches the WhisperModel (with automatic CPU fallback if GPU fails)."""
        model_target = self.prepare()

        desired_key = (model_target, self.device, self.device_index, self.compute_type)
        if WhisperTranscriber._model_instance is None or WhisperTranscriber._model_key != desired_key:
            WhisperTranscriber._invalidate_model_cache()
            print(f"📦 Loading Whisper model [{model_target}] on [{self.device}:{self.device_index} ({self.compute_type})]...")
            t0 = time.time()
            try:
                kwargs = {"device": self.device, "compute_type": self.compute_type}
                if self.device == "cuda":
                    kwargs["device_index"] = self.device_index
                WhisperTranscriber._model_instance = _MODEL_OWNER.run(
                    lambda: WhisperModel(model_target, **kwargs)
                )
                WhisperTranscriber._model_key = desired_key
                print(f"✅ Whisper model loaded in {time.time() - t0:.2f}s")
            except Exception as e:
                if self.device != "cpu":
                    print(f"⚠️ GPU 모델 로드 실패 ({e}). 안전한 CPU 모드(int8)로 자동 전환합니다...")
                    self.device = "cpu"
                    self.device_index = 0
                    self.compute_type = "int8"
                    WhisperTranscriber._model_instance = _MODEL_OWNER.run(
                        lambda: WhisperModel(model_target, device="cpu", compute_type="int8")
                    )
                    WhisperTranscriber._model_key = (model_target, "cpu", 0, "int8")
                    print(f"✅ Whisper CPU 모드로 로드 완료 ({time.time() - t0:.2f}s)")
                else:
                    raise
        return WhisperTranscriber._model_instance

    @classmethod
    def _is_hallucinated_segment(cls, seg, repeat_count: int) -> tuple[bool, str]:
        """
        Detects Whisper non-speech hallucinations (punctuation-only loops, credits boilerplate,
        high no_speech_prob ghosts, and 3+ consecutive identical segment repeats).
        Returns (should_drop, normalized_text).
        """
        txt = (getattr(seg, "text", "") or "").strip()
        # 1. Punctuation/whitespace-only segments (e.g. ".", "...", "-")
        if not txt or not re.search(r"[0-9A-Za-z\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7a3]", txt):
            return True, ""

        norm = re.sub(r"[\s.,!?…\"'~:;()\[\]-]+", " ", txt.lower()).strip()

        # 2. High no-speech probability with weak acoustic log-probability
        ns = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        lp = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
        if ns >= 0.80 and lp < -0.50:
            return True, norm

        # 3. Known subtitle-credits / intro-outro hallucination boilerplate
        if any(sub in norm for sub in cls._HALLUCINATION_SUBSTRINGS):
            return True, norm
        if norm in cls._HALLUCINATION_EXACT and (ns >= 0.15 or float(getattr(seg, "start", 0.0)) < 60.0):
            return True, norm

        # 4. Suppress runaway identical loops (3rd+ consecutive occurrence)
        if repeat_count >= 2:
            return True, norm

        return False, norm

    @staticmethod
    def seg_to_dict(seg, offset: float = 0.0) -> dict:
        """Serializes a faster-whisper segment (shifted by offset seconds) for checkpoints."""
        words = getattr(seg, "words", None) or []
        return {
            "start": round(float(seg.start) + offset, 3),
            "end": round(float(seg.end) + offset, 3),
            "text": getattr(seg, "text", "") or "",
            "words": [
                [round(float(w.start) + offset, 3), round(float(w.end) + offset, 3), w.word]
                for w in words
            ],
        }

    @staticmethod
    def dict_to_seg(d: dict) -> SimpleNamespace:
        """Rebuilds a segment-like object usable by _segment_words_to_subtitles."""
        return SimpleNamespace(
            start=d["start"],
            end=d["end"],
            text=d["text"],
            words=[SimpleNamespace(start=s, end=e, word=w) for s, e, w in d.get("words", [])],
        )

    def _run_transcribe_once(
        self,
        model: WhisperModel,
        audio_array,
        language: Optional[str],
        actual_vad: bool,
        progress_callback: Optional[Callable[[int, float, float, str], None]],
        sink: Callable[[dict, str], None],
        offset_sec: float = 0.0,
    ) -> Optional[str]:
        """
        Executes language detection + segment decoding from offset_sec to the end of the audio.
        Every kept segment is passed to sink(segment_dict_with_absolute_times, language).
        Returns the language used.
        """
        total_duration = len(audio_array) / 16000.0
        audio = audio_array[int(offset_sec * 16000):] if offset_sec > 0 else audio_array
        if len(audio) < 8000:  # less than 0.5s left: nothing to transcribe
            return language

        target_language = language
        if not target_language:
            # Always prefer VAD-filtered speech chunks for language detection so intro music/noise
            # cannot misclassify the language (e.g. English opening theme misdetected as Russian).
            for lang_vad in (True, False):
                try:
                    detected_code, lang_prob_det, _ = _MODEL_OWNER.run(
                        lambda: model.detect_language(
                            audio,
                            vad_filter=lang_vad,
                            language_detection_segments=3,
                        )
                    )
                    if detected_code and (lang_prob_det >= 0.45 or not lang_vad):
                        target_language = detected_code
                        break
                except Exception as e:
                    if self.device != "cpu" and self._is_cuda_runtime_error(e):
                        raise
                    continue

        initial_prompt = self.PUNCTUATION_PROMPTS.get(target_language) if target_language else None

        # Run transcription with word-level timestamps & punctuation prompt.
        # condition_on_previous_text=False prevents 30s-window hallucination cascades across music/silence
        # while hallucination_silence_threshold and _is_hallucinated_segment suppress isolated artifacts.
        vad_params = dict(threshold=0.35, min_silence_duration_ms=350, speech_pad_ms=250) if actual_vad else None
        temp_fallback = (0.0, 0.2, 0.4) if self.beam_size <= 3 else (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)

        segments, info = _MODEL_OWNER.run(
            lambda: model.transcribe(
                audio,
                language=target_language,
                beam_size=self.beam_size,
                temperature=temp_fallback,
                condition_on_previous_text=False,
                initial_prompt=initial_prompt,
                vad_filter=actual_vad,
                vad_parameters=vad_params,
                word_timestamps=True,
                hallucination_silence_threshold=2.0,
            )
        )

        detected_lang = info.language
        lang_prob = info.language_probability
        duration = total_duration

        if progress_callback:
            resume_note = f", {offset_sec/60:.1f}분 지점부터 이어서 진행" if offset_sec > 0 else ""
            progress_callback(
                0,
                offset_sec,
                duration,
                f"감지된 언어: [{detected_lang.upper()}] (신뢰도: {lang_prob*100:.1f}%), 총 재생시간: {duration:.1f}초{resume_note}"
            )

        # Stream segments to the sink, filtering hallucinations and reporting progress
        last_reported_time = time.time()
        prev_norm = ""
        repeat_count = 0
        with closing(_MODEL_OWNER.iterate(segments)) as stream:
            for idx, seg in enumerate(stream, start=1):
                txt_raw = (getattr(seg, "text", "") or "").strip()
                norm_probe = re.sub(r"[\s.,!?…\"'~:;()\[\]-]+", " ", txt_raw.lower()).strip()
                cur_repeat = (repeat_count + 1) if (norm_probe and norm_probe == prev_norm) else 0
                should_drop, norm = self._is_hallucinated_segment(seg, cur_repeat)
                if norm:
                    repeat_count = cur_repeat if norm == prev_norm else 0
                    prev_norm = norm
                if not should_drop:
                    sink(self.seg_to_dict(seg, offset_sec), detected_lang)
                if progress_callback and (time.time() - last_reported_time > 0.5 or idx == 1):
                    last_reported_time = time.time()
                    abs_end = seg.end + offset_sec
                    progress_callback(
                        idx,
                        abs_end,
                        duration,
                        f"음성 인식(STT) 진행 중 ({self.device.upper()}): {abs_end/60:.1f}분 / {duration/60:.1f}분 ({idx}개 청크 처리됨)"
                    )

        return detected_lang

    def transcribe_segments(
        self,
        audio: str | Path | np.ndarray,
        language: Optional[str] = None,
        vad_filter: Optional[bool] = None,
        progress_callback: Optional[Callable[[int, float, float, str], None]] = None,
        start_offset: float = 0.0,
        on_segment: Optional[Callable[[dict, str], None]] = None,
    ) -> tuple[list[dict], Optional[str]]:
        """
        Transcribes audio (a media file or 16 kHz mono samples) from start_offset (seconds) to the end, streaming each kept segment
        (as a dict with absolute times) to on_segment. Returns (segments, language).

        Automatically recovers from stale CUDA contexts (e.g. after Windows Sleep/Resume)
        or incompatible GPU kernels by reloading CUDA or falling back to CPU (int8),
        resuming right after the last finished segment instead of starting over.
        """
        audio_array = audio if isinstance(audio, np.ndarray) else audio_extractor.load_audio(audio)
        actual_vad = self.vad_filter if vad_filter is None else vad_filter

        collected: list[dict] = []
        state = {"lang": language}

        def sink(seg_dict: dict, lang: str):
            state["lang"] = state["lang"] or lang
            collected.append(seg_dict)
            if on_segment:
                on_segment(seg_dict, lang)

        def resume_point() -> float:
            return collected[-1]["end"] if collected else start_offset

        had_cached_model = WhisperTranscriber._model_instance is not None

        # Note: the model is fetched inside the call (no long-lived local) and the recovery runs
        # outside the except block, so no frame/traceback keeps the broken model alive while it is
        # released on the owner thread.
        cuda_error = None
        try:
            self._run_transcribe_once(
                self._get_model(), audio_array, state["lang"], actual_vad, progress_callback, sink, start_offset
            )
        except Exception as e:
            if self.device == "cpu" or not self._is_cuda_runtime_error(e):
                raise
            cuda_error = str(e)

        if cuda_error is not None:
            print(f"⚠️ GPU 추론 중 CUDA 오류 발생 ({cuda_error}). 하드웨어 상태를 재점검하고 자동 복구를 시도합니다...")
            WhisperTranscriber._invalidate_model_cache()

            recovered = False
            # If failure happened on a previously cached model (e.g., pre-sleep CUDA context),
            # re-detect hardware once to see if a healthy GPU is still available and reload.
            if had_cached_model:
                # Keep the chosen compute type: switching a low-heat run to float16 right after a GPU
                # error would load the GPU harder at the worst moment.
                new_dev, _, _, new_idx = get_hardware_config()
                if new_dev == "cuda":
                    self.device = new_dev
                    self.device_index = new_idx
                    try:
                        if progress_callback:
                            progress_callback(0, resume_point(), 1.0, "🔄 절전 모드 복귀 감지: GPU 컨텍스트 재연결 시도 중...")
                        self._run_transcribe_once(
                            self._get_model(), audio_array, state["lang"], actual_vad, progress_callback, sink, resume_point()
                        )
                        recovered = True
                    except Exception as retry_err:
                        print(f"⚠️ GPU 재연결 실패 ({retry_err}). CPU 모드로 안전 전환합니다...")
                    if not recovered:
                        WhisperTranscriber._invalidate_model_cache()

            if not recovered:
                if progress_callback:
                    progress_callback(0, resume_point(), 1.0, "⚠️ GPU 연산 불가 — 안전한 CPU 모드(INT8)로 자동 전환하여 진행합니다...")
                self.device = "cpu"
                self.device_index = 0
                self.compute_type = "int8"
                self._run_transcribe_once(
                    self._get_model(), audio_array, state["lang"], actual_vad, progress_callback, sink, resume_point()
                )

        return collected, state["lang"]

    def segments_to_items(
        self,
        seg_dicts: list[dict],
        language: Optional[str],
        start_index: int = 1,
        min_start_ms: int = 0,
    ) -> List[SubtitleItem]:
        """
        Splits serialized segments into natural subtitle items, numbered from start_index
        and never starting before min_start_ms (the end of the previous block).
        """
        items = self._segment_words_to_subtitles(
            [self.dict_to_seg(d) for d in seg_dicts], language=language
        )
        for offset, item in enumerate(items):
            item.index = start_index + offset
        if items and items[0].start_ms < min_start_ms:
            items[0].start_ms = min_start_ms
            items[0].end_ms = max(items[0].end_ms, min_start_ms + 200)
        return items

    def transcribe(
        self,
        audio_path: str | Path,
        language: Optional[str] = None,
        vad_filter: Optional[bool] = None,
        progress_callback: Optional[Callable[[int, float, float, str], None]] = None,
    ) -> List[SubtitleItem]:
        """Transcribes a whole audio file to SubtitleItem objects with precise timestamps."""
        seg_dicts, detected_lang = self.transcribe_segments(
            audio_path, language=language, vad_filter=vad_filter, progress_callback=progress_callback
        )
        items = self.segments_to_items(seg_dicts, detected_lang)
        if progress_callback:
            progress_callback(len(items), 1.0, 1.0, f"✅ 음성 인식 완료: 총 {len(items)}개 정밀 자막 구간 생성 완료")
        return items

    def _segment_words_to_subtitles(
        self,
        segments,
        language: Optional[str] = None,
        max_duration: float = 7.0,
        min_duration: float = 0.8,
        max_chars: int = 40,
    ) -> List[SubtitleItem]:
        """
        Groups word-level timestamps into complete, natural sentences and readable subtitle lines.
        Includes:
        - Independent acoustic segment handling (prevents multi-speaker merging)
        - Word-level stretched timestamp sanitization (prevents VAD/DTW silence-spanning drift)
        - Inter-word silence-jump detection (snaps orphaned leading fragments or splits across long silences)
        """
        is_cjk = language in ("ja", "zh", "yue")
        PUNCT_END = (".", "?", "!", "…", "。", "？", "！")
        PUNCT_CLAUSE = (",", "、", ";", "；")
        HONORIFICS = {"dr.", "mr.", "mrs.", "ms.", "prof.", "st.", "jr.", "sr."}
        MAX_WORD_DUR = 1.8
        SILENCE_JUMP_SEC = 1.8
        SHORT_FRAG_LIMIT = 6 if is_cjk else 3

        def join_words(words_list) -> str:
            if is_cjk:
                return "".join(w_str for _, _, w_str in words_list)
            return " ".join(w_str for _, _, w_str in words_list)

        def sanitize_words(raw_words) -> tuple[list[tuple[float, float, str]], bool]:
            """
            Sanitizes abnormally stretched single-word durations caused by VAD chunk splicing
            or DTW alignment across long silences/music.
            Returns (sanitized_words, had_anomaly).
            """
            cleaned = []
            for w in raw_words:
                w_str = w.word.strip()
                if not w_str:
                    continue
                cleaned.append([float(w.start), float(w.end), w_str])

            had_anomaly = False
            n = len(cleaned)
            for i in range(n):
                st, en, _ = cleaned[i]
                dur = en - st
                if dur > MAX_WORD_DUR:
                    had_anomaly = True
                    gap_before = (st - cleaned[i - 1][1]) if i > 0 else 999.0
                    gap_after = (cleaned[i + 1][0] - en) if i + 1 < n else 999.0

                    if i + 1 < n and gap_after < 0.5:
                        # Anchored to following words: snap start forward close to end
                        cleaned[i][0] = max(st, en - 0.5)
                    elif i > 0 and gap_before < 0.5:
                        # Anchored to preceding words: snap end backward close to start
                        cleaned[i][1] = min(en, st + 0.6)
                    else:
                        # Isolated stretched word: anchor near end (actual speech onset)
                        cleaned[i][0] = max(st, en - 0.8)

            # Also check if there is any large inter-word silence jump
            for i in range(n - 1):
                if cleaned[i + 1][0] - cleaned[i][1] >= SILENCE_JUMP_SEC:
                    had_anomaly = True
                    break

            return [(st, en, txt) for st, en, txt in cleaned], had_anomaly

        subtitles: List[SubtitleItem] = []
        idx = 1

        def append_item(start_s: float, end_s: float, text: str):
            nonlocal idx
            # Shorten runaway vocalization loops (e.g. "あああ…" x2000) before they reach translation.
            text = collapse_repetitions(text.strip())
            if not text:
                return
            start_ms = max(0, int(round(start_s * 1000)))
            end_ms = max(start_ms + 200, int(round(end_s * 1000)))
            if subtitles and start_ms < subtitles[-1].end_ms:
                # Prevent timestamp overlap with previous subtitle
                start_ms = subtitles[-1].end_ms
                if end_ms < start_ms + 200:
                    end_ms = start_ms + 200
            subtitles.append(
                SubtitleItem(
                    index=idx,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=text,
                )
            )
            idx += 1

        for seg in segments:
            raw_words = getattr(seg, "words", None)
            seg_text = seg.text.strip()
            if not seg_text:
                continue

            if not raw_words:
                append_item(seg.start, seg.end, seg_text)
                continue

            words, had_anomaly = sanitize_words(raw_words)
            if not words:
                append_item(seg.start, seg.end, seg_text)
                continue

            # Fast path ONLY if segment is short, has zero word-timestamp anomalies/jumps,
            # AND contains no internal sentence boundary or conversational pause (>= 0.55s).
            seg_start = words[0][0]
            seg_end = words[-1][1]
            seg_duration = seg_end - seg_start
            has_internal_break = False
            for i in range(len(words) - 1):
                w_txt = words[i][2]
                if (w_txt.lower() not in HONORIFICS) and w_txt.endswith(PUNCT_END):
                    has_internal_break = True
                    break
                if words[i + 1][0] - words[i][1] >= 0.55:
                    has_internal_break = True
                    break

            if (
                not had_anomaly
                and not has_internal_break
                and seg_duration <= max_duration
                and len(seg_text) <= max_chars
            ):
                append_item(seg_start, seg_end, seg_text)
                continue

            # Split strictly at natural sentence/clause/pause boundaries while handling silence jumps
            STRONG_TURN_END = ("?", "!", "？", "！")
            curr_words: list[tuple[float, float, str]] = []
            curr_start: Optional[float] = None

            for i, (w_start, w_end, w_str) in enumerate(words):
                if curr_start is None:
                    curr_start = w_start

                curr_words.append((w_start, w_end, w_str))
                dur = w_end - curr_start
                curr_txt = join_words(curr_words)

                is_honorific = w_str.lower() in HONORIFICS
                ends_sentence = (not is_honorific) and w_str.endswith(PUNCT_END)
                ends_strong_turn = w_str.endswith(STRONG_TURN_END)
                ends_clause = w_str.endswith(PUNCT_CLAUSE)
                pause_after = (words[i + 1][0] - w_end) if i + 1 < len(words) else 0.0

                # Handle large silence jump (>= 1.8s) caused by VAD chunk splicing or long pauses
                if pause_after >= SILENCE_JUMP_SEC and i + 1 < len(words):
                    next_start = words[i + 1][0]
                    next_word = words[i + 1][2]
                    is_lowercase_continuation = is_cjk or (bool(next_word) and next_word[0].islower())
                    is_huge_vad_splice = (
                        pause_after >= 5.0
                        and not ends_sentence
                        and len(curr_words) <= (4 if is_cjk else 2)
                    )
                    is_mid_sentence_vad_splice = (
                        pause_after >= 2.5
                        and not ends_sentence
                        and len(curr_words) <= SHORT_FRAG_LIMIT
                        and is_lowercase_continuation
                    )
                    if is_huge_vad_splice or is_mid_sentence_vad_splice:
                        # Orphaned leading fragment snapped onto an earlier noise before a long gap:
                        # Move start forward to right before the real speech continuation.
                        est_lead = min(1.5, 0.35 * len(curr_words))
                        curr_start = max(curr_start, next_start - est_lead)
                        continue
                    else:
                        # Genuine separate utterance before a long silence: force split cleanly
                        append_item(curr_start, w_end, curr_txt)
                        curr_words = []
                        curr_start = None
                        continue

                should_split = False
                next_word_str = words[i + 1][2] if i + 1 < len(words) else ""
                next_starts_sentence = is_cjk or (bool(next_word_str) and next_word_str[0].isupper())
                # 1. Strong turn ending (? / !) followed by another utterance -> split cleanly
                if ends_strong_turn and (pause_after >= 0.15 or dur >= 0.6):
                    should_split = True
                # 2. Complete sentence (. / 。 / …) with reasonable duration or speaker pause
                elif ends_sentence and (dur >= min_duration or pause_after >= 0.25):
                    should_split = True
                # 3. Clear speaker/breath pause (>= 0.65s) without punctuation:
                #    Only split if the next word starts a new sentence/turn (uppercase) OR phrase is substantial,
                #    avoiding dramatic mid-phrase pauses after 1-2 words (e.g. "I... can't", "face... down").
                elif pause_after >= 0.65 and (
                    (next_starts_sentence and len(curr_words) >= (2 if is_cjk else 1))
                    or (len(curr_words) >= (4 if is_cjk else 3) and dur >= 1.5)
                ):
                    should_split = True
                # 4. Natural clause boundary (comma) when duration is already moderate (>= 3.5s)
                elif ends_clause and dur >= 3.5:
                    should_split = True
                # 5. Moderate pause (>= 0.4s) when duration is already moderate (>= 3.0s)
                elif pause_after >= 0.4 and dur >= 3.0:
                    should_split = True
                # 6. Long duration or long text: split at clause/pause or when exceeding max_duration
                elif (dur >= max_duration or len(curr_txt) >= max_chars) and (
                    ends_clause or pause_after >= 0.25 or dur >= 8.5
                ):
                    should_split = True

                if should_split and i + 1 < len(words):
                    append_item(curr_start, w_end, curr_txt)
                    curr_words = []
                    curr_start = None

            # Flush remaining words in this segment
            if curr_words and curr_start is not None:
                append_item(curr_start, curr_words[-1][1], join_words(curr_words))

        return subtitles


# Quick singleton instance
transcriber = WhisperTranscriber()
