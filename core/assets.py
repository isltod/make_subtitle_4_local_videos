"""
First-run download of the large files the app does not ship: the Whisper model (Hugging Face) and,
on NVIDIA PCs, cuBLAS (PyPI). They come straight from the official hosts, pinned to an exact
version and checked by size and SHA-256. Interrupted downloads resume from the .part file.
"""
import hashlib
import os
import shutil
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

import requests

from core.cuda_runtime import CUBLAS_DIR, CUBLAS_DLLS, find_cublas_dir, list_cuda_devices

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

Progress = Optional[Callable[[str, float], None]]  # (message, fraction 0..1 of this download)

_CHUNK = 1 << 18
_MAX_FAILURES = 6  # consecutive attempts without receiving anything new
_FREE_SPACE_MARGIN = 500 * 1024**2


class AssetError(RuntimeError):
    """A required file could not be downloaded (message is meant for the user)."""


@dataclass(frozen=True)
class RemoteFile:
    name: str
    url: str
    size: int
    sha256: Optional[str] = None


# model size -> (repo, revision, ((file, bytes, sha256), ...))
_MODELS = {
    "large-v3": ("Systran/faster-whisper-large-v3", "edaa852ec7e145841d8ffdb056a99866b5f0a478", (
        ("config.json", 2394, None),
        ("preprocessor_config.json", 340, None),
        ("tokenizer.json", 2480617, None),
        ("vocabulary.json", 1068114, None),
        ("model.bin", 3087284237, "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1"),
    )),
    "large-v3-turbo": ("mobiuslabsgmbh/faster-whisper-large-v3-turbo", "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf", (
        ("config.json", 2263, None),
        ("preprocessor_config.json", 340, None),
        ("tokenizer.json", 2710337, None),
        ("vocabulary.json", 1068114, None),
        ("model.bin", 1617884929, "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"),
    )),
    "medium": ("Systran/faster-whisper-medium", "08e178d48790749d25932bbc082711ddcfdfbc4f", (
        ("config.json", 2257, None),
        ("tokenizer.json", 2203239, None),
        ("vocabulary.txt", 459861, None),
        ("model.bin", 1527906378, "9b45e1009dcc4ab601eff815b61d80e60ce3fd8c74c1a14f4a282258286b51ae"),
    )),
    "small": ("Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120", (
        ("config.json", 2370, None),
        ("tokenizer.json", 2203239, None),
        ("vocabulary.txt", 459861, None),
        ("model.bin", 483546902, "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"),
    )),
    "base": ("Systran/faster-whisper-base", "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66", (
        ("config.json", 2309, None),
        ("tokenizer.json", 2203239, None),
        ("vocabulary.txt", 459861, None),
        ("model.bin", 145217532, "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9"),
    )),
}

# cuBLAS is pinned on purpose: 12.9 changes the encoder's numbers enough to produce different
# subtitles than 12.4, the version all quality tuning was done with. RTX 50 cards are newer than
# 12.4, so only they get 12.9 (the newest CUDA 12 build that has a Windows file).
_CUBLAS_WHEEL = RemoteFile(
    name="nvidia_cublas_cu12-12.4.2.65-py3-none-win_amd64.whl",
    url="https://files.pythonhosted.org/packages/4a/a9/6aeceadf197d949d872bc9f14e4513ab8b0241616b409719a9ab4f6a7ceb/"
        "nvidia_cublas_cu12-12.4.2.65-py3-none-win_amd64.whl",
    size=396452397,
    sha256="b61df23689c4d883a543f0b199e5f09260e5384cbd9bb1de6dbdbccc49c7daf1",
)
_CUBLAS_WHEEL_RTX50 = RemoteFile(
    name="nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl",
    url="https://files.pythonhosted.org/packages/20/e2/fc9a0e985249d873150276d5afb02e39a66817fedbf1a385724393e505ed/"
        "nvidia_cublas_cu12-12.9.2.10-py3-none-win_amd64.whl",
    size=553162896,
    sha256="623f43027d40d44ceadf0043f002bd25cf353e8f13ce90b9a87057019f560661",
)
_RTX50_CC_MAJOR = 10  # Blackwell starts at compute capability 10


def model_dir(model_size: str) -> Path:
    return MODELS_DIR / f"faster-whisper-{model_size}"


def _model_files(model_size: str) -> List[RemoteFile]:
    repo, revision, files = _MODELS[model_size]
    return [
        RemoteFile(name, f"https://huggingface.co/{repo}/resolve/{revision}/{name}", size, sha)
        for name, size, sha in files
    ]


def ensure_model(model_size: str, progress: Progress = None) -> str:
    """Returns a path WhisperModel can load, downloading the model first when needed."""
    folder = model_dir(model_size)
    if model_size not in _MODELS:
        # Not pinned here (e.g. large-v2): use a local copy if present, else let faster-whisper fetch it.
        return str(folder) if (folder / "model.bin").exists() else model_size
    _fetch_all(_model_files(model_size), folder, f"음성 인식 모델({model_size})", progress)
    return str(folder)


def missing_model_bytes(model_size: str) -> int:
    """Bytes ensure_model() would still download (0 when the model is ready or not pinned here)."""
    if model_size not in _MODELS:
        return 0
    folder = model_dir(model_size)
    missing = [f for f in _model_files(model_size) if not (folder / f.name).exists()]
    return sum(f.size - min(f.size, _part_size(folder, f)) for f in missing)


def _cublas_wheel() -> RemoteFile:
    is_rtx50 = any(d.cc_major >= _RTX50_CC_MAJOR for d in list_cuda_devices())
    return _CUBLAS_WHEEL_RTX50 if is_rtx50 else _CUBLAS_WHEEL


def missing_cublas_bytes() -> int:
    """Bytes ensure_cublas() would still download."""
    if os.name != "nt" or find_cublas_dir() is not None:
        return 0
    wheel = _cublas_wheel()
    if (CUBLAS_DIR.parent / wheel.name).exists():
        return 0
    return wheel.size - min(wheel.size, _part_size(CUBLAS_DIR.parent, wheel))


def ensure_cublas(progress: Progress = None) -> None:
    """Downloads cuBLAS (Windows only) unless a usable copy already exists."""
    if os.name != "nt" or find_cublas_dir() is not None:
        return
    remote = _cublas_wheel()
    download_dir = CUBLAS_DIR.parent
    _fetch_all([remote], download_dir, "GPU 가속 파일", progress, extra_space=800 * 1024**2)

    wheel = download_dir / remote.name
    CUBLAS_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(wheel) as zf:
        wanted = [n for n in zf.namelist() if Path(n).name in CUBLAS_DLLS or Path(n).name.lower() == "license.txt"]
        for member in wanted:
            target = CUBLAS_DIR / Path(member).name
            tmp = target.with_name(target.name + ".tmp")
            with zf.open(member) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, _CHUNK)
            os.replace(tmp, target)
    if find_cublas_dir() is None:
        raise AssetError("GPU 가속 파일의 구성이 예상과 다릅니다.")
    wheel.unlink()


def _fetch_all(files: List[RemoteFile], folder: Path, label: str, progress: Progress, extra_space: int = 0) -> None:
    missing = [f for f in files if not (folder / f.name).exists()]
    if not missing:
        return
    folder.mkdir(parents=True, exist_ok=True)

    total = sum(f.size for f in missing)
    done = sum(min(f.size, _part_size(folder, f)) for f in missing)
    if shutil.disk_usage(folder).free < total - done + extra_space + _FREE_SPACE_MARGIN:
        need = (total - done + extra_space + _FREE_SPACE_MARGIN) / 1024**3
        raise AssetError(f"{label}을 받을 디스크 공간이 부족합니다. {folder.drive or folder} 에 {need:.1f}GB 이상 필요합니다.")

    finished = 0
    last_report = [0.0]

    def report(current: int, verifying: bool = False):
        now = time.time()
        if progress and (verifying or now - last_report[0] >= 1.0):
            last_report[0] = now
            state = "확인 중" if verifying else "내려받는 중"
            amount = f"{(finished + current) / 1e6:,.0f} / {total / 1e6:,.0f}MB"
            progress(f"{label} {state}: {amount}", (finished + current) / total)

    for f in missing:
        _fetch(f, folder / f.name, label, report)
        finished += f.size


def _part_path(dest: Path) -> Path:
    return dest.with_name(dest.name + ".part")


def _part_size(folder: Path, f: RemoteFile) -> int:
    part = _part_path(folder / f.name)
    return part.stat().st_size if part.exists() else 0


def _fetch(f: RemoteFile, dest: Path, label: str, report: Callable[..., None]) -> None:
    """Downloads one file to dest. dest appears only once it is complete and verified."""
    part = _part_path(dest)
    error = "알 수 없는 오류"
    failures = 0
    best = part.stat().st_size if part.exists() else 0
    while failures < _MAX_FAILURES:
        if failures:
            time.sleep(min(2 ** failures, 15))
        have = part.stat().st_size if part.exists() else 0
        failures = 1 if have > best else failures + 1
        best = max(best, have)
        try:
            if have < f.size:
                have = _stream(f, part, have, report)
        except requests.RequestException as e:
            status = getattr(e.response, "status_code", None)
            if status is not None and 400 <= status < 500 and status not in (408, 416, 429):
                raise AssetError(f"{label}을 받을 수 없습니다 (서버 응답 {status}).") from e
            if status == 416:
                part.unlink(missing_ok=True)
            error = "인터넷 연결이 불안정합니다"
            continue
        if have < f.size:
            error = "다운로드가 중간에 끊겼습니다"
            continue  # connection closed early: resume
        if have == f.size and _hash_ok(f, part, report):
            os.replace(part, dest)
            return
        part.unlink(missing_ok=True)
        error = "받은 파일이 원본과 다릅니다"
    raise AssetError(f"{label}을 받지 못했습니다: {error}. 다시 실행하면 이어서 받습니다.")


def _stream(f: RemoteFile, part: Path, have: int, report: Callable[..., None]) -> int:
    # identity: compressed transfer would make sizes and resume offsets meaningless
    headers = {"Accept-Encoding": "identity"}
    if have:
        headers["Range"] = f"bytes={have}-"
    with requests.get(f.url, headers=headers, stream=True, timeout=(10, 30)) as resp:
        resp.raise_for_status()
        if have and resp.status_code != 206:
            have = 0  # server ignored the range: start over
        with open(part, "ab" if have else "wb") as out:
            for chunk in resp.iter_content(_CHUNK):
                out.write(chunk)
                have += len(chunk)
                report(have)
    return have


def _hash_ok(f: RemoteFile, part: Path, report: Callable[..., None]) -> bool:
    if f.sha256 is None:
        return True
    report(f.size, verifying=True)
    digest = hashlib.sha256()
    with open(part, "rb") as src:
        while chunk := src.read(32 * _CHUNK):
            digest.update(chunk)
    return digest.hexdigest() == f.sha256
