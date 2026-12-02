"""Read-only AMD SMI per-process VRAM observations for exact HIP identities.

Uses the installed vendor Python interface with the HIP UUID or exact PCI
address already selected by topology, never a guessed ordinal or CLI estimate.
Missing APIs/identities/VRAM measurements stay unknown.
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
_PCI_BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]\Z", re.IGNORECASE)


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
        required = ("amdsmi_init", "amdsmi_get_processor_handles", "amdsmi_get_gpu_process_list")
        identity_apis = ("amdsmi_get_gpu_enumeration_info", "amdsmi_get_gpu_device_bdf")
        if (any(not callable(getattr(module, name, None)) for name in required)
                or not any(callable(getattr(module, name, None)) for name in identity_apis)):
            _unavailable("Installed AMD SMI lacks exact HIP identity/process VRAM APIs")
        self.module = module
        module.amdsmi_init()

    def sample(self, identities, pid):
        handles = self.module.amdsmi_get_processor_handles()
        if not isinstance(handles, (list, tuple)) or not 0 < len(handles) <= _MAX_HANDLES:
            _unavailable("AMD SMI device coverage is missing or exceeds its metadata bound")
        wanted = set(identities)
        pci_ids = {identifier for identifier in wanted if identifier.startswith("cuda:") and _PCI_BDF.fullmatch(identifier[5:])}
        wanted_pci = {identifier[5:].lower(): identifier for identifier in pci_ids}
        wanted_uuids = wanted - pci_ids
        pci_query = getattr(self.module, "amdsmi_get_gpu_device_bdf", None)
        uuid_query = getattr(self.module, "amdsmi_get_gpu_enumeration_info", None)
        if (len(wanted_pci) != len(pci_ids) or wanted_pci and not callable(pci_query)
                or wanted_uuids and not callable(uuid_query)):
            _unavailable("AMD SMI cannot resolve the exact Main-selected HIP identities")
        wanted_slots, seen_slots = {bdf[:-2] for bdf in wanted_pci}, set()
        matched = {}
        for handle in handles:
            aliases = []
            if wanted_uuids:
                info = uuid_query(handle)
                if type(info) is not dict:
                    _unavailable("AMD SMI HIP enumeration identity is unavailable")
                identifier = _physical_id(info.get("hip_uuid"))
                if identifier in wanted_uuids:
                    aliases.append(identifier)
            if wanted_pci:
                bdf = pci_query(handle)
                if type(bdf) is not str or _PCI_BDF.fullmatch(bdf) is None:
                    _unavailable("AMD SMI did not report an exact PCI address")
                bdf = bdf.lower()
                slot = bdf[:-2]
                if slot in wanted_slots:
                    # AMD SMI can encode partition indices in the PCI
                    # function field. A BDF alone cannot disambiguate that.
                    if slot in seen_slots:
                        _unavailable("AMD SMI repeated a selected PCI slot across HIP devices or partitions")
                    seen_slots.add(slot)
                    if bdf in wanted_pci:
                        aliases.append(wanted_pci[bdf])
            if len(aliases) > 1 or aliases and aliases[0] in matched:
                _unavailable("AMD SMI could not uniquely bind a Main-selected HIP identity")
            if aliases:
                matched[aliases[0]] = handle
        if set(matched) != wanted:
            _unavailable("AMD SMI did not cover every Main-selected HIP identity")

        found = {}
        for identifier, handle in matched.items():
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
