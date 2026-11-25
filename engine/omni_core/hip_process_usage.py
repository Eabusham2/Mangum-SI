"""Read-only AMD SMI per-process VRAM observations for exact HIP identities.

Uses the installed vendor Python interface, never a guessed ordinal or CLI
display-unit estimate. Missing APIs/identities/VRAM measurements stay unknown.
Primary ABI/field reference (independent adapter, no vendor source copied):
https://github.com/ROCm/amdsmi/blob/amd-staging/py-interface/amdsmi_interface.py
"""
from __future__ import annotations

import hashlib
import importlib
import re
import threading


_LOCK = threading.Lock()
_PROVIDER = None
_MAX_BYTES = (1 << 53) - 1
_MAX_HANDLES, _MAX_PROCESSES = 256, 16384
_IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9:._-]{0,240}\Z")


def _unavailable(message):
    from .process_device_usage import DeviceDriverUsageUnavailable
    raise DeviceDriverUsageUnavailable(message)


def _physical_id(value):
    if type(value) is not str or not value:
        _unavailable("AMD SMI did not provide the exact HIP UUID")
    # Match the existing Main topology identity encoding, including its
    # bounded hash fallback. No device ordinal or product name is accepted.
    return "cuda:" + (value if _IDENTITY.fullmatch(value) else hashlib.sha256(value.encode()).hexdigest())


class _AmdSmiProvider:
    def __init__(self, module):
        required = ("amdsmi_init", "amdsmi_get_processor_handles", "amdsmi_get_gpu_enumeration_info", "amdsmi_get_gpu_process_list")
        if any(not callable(getattr(module, name, None)) for name in required):
            _unavailable("Installed AMD SMI lacks exact HIP UUID/process VRAM APIs")
        self.module = module
        module.amdsmi_init()

    def sample(self, identities, pid):
        handles = self.module.amdsmi_get_processor_handles()
        if not isinstance(handles, (list, tuple)) or not 0 < len(handles) <= _MAX_HANDLES:
            _unavailable("AMD SMI device coverage is missing or exceeds its metadata bound")
        wanted = set(identities)
        found = {}
        for handle in handles:
            info = self.module.amdsmi_get_gpu_enumeration_info(handle)
            if type(info) is not dict:
                _unavailable("AMD SMI HIP enumeration identity is unavailable")
            identifier = _physical_id(info.get("hip_uuid"))
            if identifier not in wanted: continue
            if identifier in found:
                _unavailable("AMD SMI repeated a Main-selected physical HIP identity")
            processes = self.module.amdsmi_get_gpu_process_list(handle)
            if not isinstance(processes, (list, tuple)) or len(processes) > _MAX_PROCESSES:
                _unavailable("AMD SMI process coverage is missing or oversized")
            matches = []
            for row in processes:
                if type(row) is not dict or type(row.get("pid")) is not int or not 0 < row["pid"] < (1 << 32):
                    _unavailable("AMD SMI process identity is unavailable")
                if row["pid"] != pid: continue
                memory = row.get("memory_usage")
                used = memory.get("vram_mem") if type(memory) is dict else None
                if type(used) is not int or not 0 <= used <= _MAX_BYTES:
                    _unavailable("AMD SMI per-process VRAM is unavailable")
                matches.append(used)
            if len(matches) > 1:
                _unavailable("AMD SMI repeated an ambiguous process allocation")
            found[identifier] = matches[0] if matches else 0
        if set(found) != wanted:
            _unavailable("AMD SMI did not cover every Main-selected HIP UUID")
        return found


def query_amdsmi_process_usage(identities, *, pid):
    global _PROVIDER
    if type(pid) is not int or not 0 < pid < (1 << 32):
        _unavailable("AMD SMI process PID is unavailable")
    if not _LOCK.acquire(blocking=False):
        _unavailable("A current AMD SMI process query is still running")
    try:
        if _PROVIDER is None:
            try: module = importlib.import_module("amdsmi")
            except ImportError:
                _unavailable("Installed AMD SMI Python process provider is unavailable")
            _PROVIDER = _AmdSmiProvider(module)
        return _PROVIDER.sample(identities, pid)
    finally:
        _LOCK.release()
