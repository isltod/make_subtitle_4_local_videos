"""
NVIDIA GPU detection and cuBLAS loading without PyTorch.

Whisper inference runs in CTranslate2, which needs only two things from CUDA: the driver
(nvcuda.dll, installed with the graphics driver) and cuBLAS. PyTorch (4.5 GB) and cuDNN (1 GB)
used to be installed just for device detection and for the cuBLAS files bundled inside torch/lib.
"""
import ctypes
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

# cuBLAS files downloaded by core.assets (order matters: cublas depends on cublasLt)
CUBLAS_DLLS = ("cublasLt64_12.dll", "cublas64_12.dll")
CUBLAS_DIR = Path(__file__).resolve().parent.parent / "runtime" / "cublas"

_CC_MAJOR, _CC_MINOR = 75, 76  # CUdevice_attribute ids

_dll_dir_handle = None  # keeps the add_dll_directory registration alive


@dataclass(frozen=True)
class CudaDevice:
    index: int  # CUDA ordering, the same index CTranslate2 uses
    name: str
    vram_gb: float
    cc_major: int
    cc_minor: int


def list_cuda_devices() -> List[CudaDevice]:
    """Queries the NVIDIA driver directly. Returns [] without an NVIDIA GPU or a CUDA 12 driver."""
    # With every GPU hidden, the driver (seen on 560.94) unloads nvdxgdmal64.dll but still calls into
    # it later, which kills the process. Don't load the driver at all in that case.
    if os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1"):
        return []
    try:
        cuda = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        if cuda.cuInit(0) != 0:
            return []
        version, count = ctypes.c_int(), ctypes.c_int()
        if cuda.cuDriverGetVersion(ctypes.byref(version)) != 0 or version.value < 12000:
            return []
        if cuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return []

        devices = []
        for idx in range(count.value):
            dev, mem = ctypes.c_int(), ctypes.c_size_t()
            major, minor = ctypes.c_int(), ctypes.c_int()
            name = ctypes.create_string_buffer(256)
            if cuda.cuDeviceGet(ctypes.byref(dev), idx) != 0:
                continue
            cuda.cuDeviceGetName(name, len(name), dev)
            cuda.cuDeviceTotalMem_v2(ctypes.byref(mem), dev)
            cuda.cuDeviceGetAttribute(ctypes.byref(major), _CC_MAJOR, dev)
            cuda.cuDeviceGetAttribute(ctypes.byref(minor), _CC_MINOR, dev)
            devices.append(
                CudaDevice(idx, name.value.decode("utf-8", "replace"), mem.value / 1024**3, major.value, minor.value)
            )
        return devices
    except (OSError, AttributeError):
        return []


def find_cublas_dir() -> Optional[Path]:
    """Folder holding the cuBLAS DLLs: our own download, else the copy inside an older torch install."""
    torch_lib = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
    for folder in (CUBLAS_DIR, torch_lib):
        if all((folder / dll).exists() for dll in CUBLAS_DLLS):
            return folder
    return None


def activate_cublas() -> bool:
    """
    Makes cuBLAS loadable by CTranslate2 (which looks it up by name on first GPU use).
    Returns False when the files are missing. Off Windows the system loader handles it.
    """
    global _dll_dir_handle
    if sys.platform != "win32":
        return True
    folder = find_cublas_dir()
    if folder is None:
        return False
    if _dll_dir_handle is None:
        _dll_dir_handle = os.add_dll_directory(str(folder))
        os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
    return True
