"""Read-only integrated/APU memory identity, without selecting a new runtime.

ROCm deliberately exposes its devices through torch.cuda. Only an actual
runtime property (not a product-name guess) may join its allocation to RAM.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path
import sys


def _flag(value):
    return bool(value) if type(value) in (bool, int) and value in (0, 1) else None


@lru_cache(maxsize=4)
def _hip_library(torch_file):
    if not isinstance(torch_file, str):
        return None
    root = Path(torch_file).resolve().parent / "lib"
    names = ("amdhip64.dll", "amdhip64_6.dll", "amdhip64_7.dll") if sys.platform == "win32" else ("libamdhip64.so",)
    for name in names:
        path = root / name
        if not path.is_file():
            continue
        try:
            library = ctypes.CDLL(str(path))
            query = library.hipDeviceGetAttribute
            query.argtypes = (ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int)
            query.restype = ctypes.c_int
            return library
        except (OSError, AttributeError):
            continue
    return None


def integrated_gpu_identity(torch_module, index, properties, *, hip_query=None):
    rocm = isinstance(getattr(getattr(torch_module, "version", None), "hip", None), str)
    for field in ("is_integrated", "integrated", "unified_memory"):
        value = _flag(getattr(properties, field, None))
        if value is not None:
            return {"integrated": value, "rocm": rocm, "evidence": "runtime-device-property"}
    if rocm:
        try:
            query = hip_query
            if query is None:
                library = _hip_library(getattr(torch_module, "__file__", None))
                query = getattr(library, "hipDeviceGetAttribute", None)
            if callable(query):
                value = ctypes.c_int(-1)
                # HIP hipDeviceAttributeIntegrated = 16 (not CUDA's enum).
                if query(ctypes.byref(value), 16, index) == 0 and _flag(value.value) is not None:
                    return {"integrated": bool(value.value), "rocm": True, "evidence": "hip-device-attribute"}
        except (OSError, RuntimeError, ValueError, TypeError):
            pass
    return {"integrated": None, "rocm": rocm, "evidence": "unavailable"}
