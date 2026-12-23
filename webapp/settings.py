"""Choices made on the work screen (kept across restarts) and the Gemini key."""
import json
import os
import re
import threading

import requests
from dotenv import set_key

from config import (
    GEMINI_MODEL,
    PROJECT_ROOT,
    TEMP_DIR,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_HARDWARE_DESC,
    WHISPER_MODEL_SIZE,
    WHISPER_VAD_FILTER,
    get_hardware_config,
)
from core.cleaner_translator import GeminiSubtitleCleaner


class UserError(Exception):
    """Something the person can fix; the message is shown on the screen as is."""


# Same file and key names as app.py, so a preset chosen there carries over.
SETTINGS_FILE = TEMP_DIR / "ui_settings.json"

HAS_GPU = WHISPER_DEVICE == "cuda"
PRESET_KEY = "gpu_preset" if HAS_GPU else "cpu_preset"
PRESETS = {
    "standard": "표준 고품질",
    "stable": "GPU 안정화 / 저발열",
    "cpu_safe": "CPU로 실행",
} if HAS_GPU else {
    "balanced": "균형 (속도 우선)",
    "precise": "정밀 (정확도 우선)",
}

CHOICES = {
    PRESET_KEY: list(PRESETS),
    "whisper_model": list(dict.fromkeys([WHISPER_MODEL_SIZE, "large-v3", "medium", "small", "base"])),
    "gemini_model": list(dict.fromkeys([GEMINI_MODEL, *GeminiSubtitleCleaner.AVAILABLE_MODELS])),
    "language": ["", "ja", "en", "zh", "ko"],
}
DEFAULTS = {
    **{name: values[0] for name, values in CHOICES.items()},
    "vad_filter": WHISPER_VAD_FILTER,
    "include_subfolders": False,
    "instructions": "",
}
MAX_INSTRUCTIONS = 2000

_lock = threading.Lock()


def _valid(name: str, value) -> bool:
    if name in CHOICES:
        return value in CHOICES[name]
    if name == "instructions":
        return isinstance(value, str) and len(value) <= MAX_INSTRUCTIONS
    return name in DEFAULTS and isinstance(value, bool)


def _read_file() -> dict:
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def load() -> dict:
    saved = _read_file()
    return {k: saved[k] if k in saved and _valid(k, saved[k]) else v for k, v in DEFAULTS.items()}


def save(changes: dict) -> dict:
    for name, value in changes.items():
        if not _valid(name, value):
            raise UserError(f"저장할 수 없는 설정이에요: {name}")
    with _lock:
        tmp = SETTINGS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps({**_read_file(), **changes}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, SETTINGS_FILE)
    return load()


def engine_options(settings: dict) -> dict:
    """WhisperTranscriber arguments for the chosen preset, using the hardware present right now."""
    device, compute, _, index = get_hardware_config()
    preset = settings[PRESET_KEY]
    if preset == "stable" and device == "cuda":
        compute, beam = "int8_float16", 3
    elif preset in ("standard", "precise"):
        beam = 5
    else:
        device, compute, index, beam = "cpu", "int8", 0, 3
    return {
        "model_size": settings["whisper_model"],
        "device": device,
        "compute_type": compute,
        "device_index": index,
        "beam_size": beam,
        "vad_filter": settings["vad_filter"],
    }


def uses_gpu(settings: dict) -> bool:
    return HAS_GPU and settings[PRESET_KEY] != "cpu_safe"


def hardware() -> dict:
    name = re.search(r"\((.+?), VRAM", WHISPER_HARDWARE_DESC)
    return {"gpu": HAS_GPU, "name": name.group(1) if name else ("GPU" if HAS_GPU else "CPU"), "compute": WHISPER_COMPUTE_TYPE}


# ---------------------------------------------------------------- Gemini key
def gemini_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return "" if key == "GEMINI_API_KEY" or "your_gemini_api_key" in key else key


def save_gemini_key(key: str) -> None:
    """Checks the key with Google (listing models is free), then stores it in .env, keeping its other lines."""
    key = key.strip()
    if not re.fullmatch(r"[\w.\-]{20,200}", key, re.ASCII):
        raise UserError("API 키 형식이 아니에요. 앞뒤가 잘리지 않았는지 확인해 주세요.")
    try:
        resp = requests.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            params={"pageSize": 1},
            headers={"x-goog-api-key": key},
            timeout=15,
        )
    except requests.RequestException:
        raise UserError("Google에 연결하지 못해 키를 확인하지 못했어요. 인터넷 연결을 확인해 주세요.") from None
    if resp.status_code in (400, 401, 403):
        raise UserError("Google이 이 키를 받아들이지 않았어요. 키를 다시 복사해 주세요.")
    if resp.status_code != 200:
        raise UserError(f"Google 서버가 지금 응답하지 않아요({resp.status_code}). 잠시 뒤 다시 시도해 주세요.")
    set_key(str(PROJECT_ROOT / ".env"), "GEMINI_API_KEY", key, quote_mode="never", encoding="utf-8")
    os.environ["GEMINI_API_KEY"] = key
