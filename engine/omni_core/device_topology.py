"""Observed hardware and small, explicitly admitted copy probes; never a model."""

from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import statistics
import time
import uuid
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

from .accelerator_storage import (OPTIONAL_STORAGE_BACKENDS, optional_device_snapshot,
                                  registered_accelerator_devices, synchronize_optional_device)


TOPOLOGY_FORMAT = "omni-device-resource-topology"
PROBE_MAX_BYTES = 4 * 1024 * 1024


def _iso():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _count(call):
    try:
        result = call()
        return int(result) if not isinstance(result, bool) and int(result) >= 0 else None
    except (AttributeError, RuntimeError, ValueError, TypeError, OSError):
        return None


def _truth(call):
    try:
        return bool(call())
    except (AttributeError, RuntimeError, ValueError, TypeError, OSError):
        return False


def _device(identifier, label, kind, backend, group, total, available, allocated, reserved,
            unified, *, execution=None, native=False, reason=None):
    return {"id": identifier, "label": label, "kind": kind, "backend": backend,
            "memoryGroupId": group, "totalBytes": total, "availableBytes": available,
            "allocatedBytes": allocated, "reservedBytes": reserved, "unifiedMemory": unified,
            "nativeComputeSupported": bool(native),
            **({"executionDevice": execution} if execution is not None else {}),
            **({"unavailableReason": reason} if reason else {})}


def _mini_projection_only(entry):
    return (entry.get("miniCudaDirect") is True or entry.get("miniVulkanDirect") is True
        or (bool(entry.get("nativeMiniMetal")) and entry.get("tensorStorageSupported") is False))


def collect_device_topology(*, policy=None, storage_paths=(), measure=False, probe_budget_bytes=PROBE_MAX_BYTES * 4,
                            cancelled=lambda: False, torch_module=None, host_reading=None,
                            native_support=None, clock_ns=time.perf_counter_ns, probe_device_ids=None):
    if type(measure) is not bool or type(probe_budget_bytes) is not int or probe_budget_bytes < 0:
        raise ValueError("hardware profiling requires an explicit nonnegative probe budget")
    if torch_module is None:
        import torch as torch_module
    if host_reading is None:
        if policy is None:
            from .offload import ResourcePolicy
            policy = ResourcePolicy(Path.cwd(), include_accelerator_memory=False)
        host_reading = policy.readings(fresh_memory_sample=True)
    total = host_reading.total_memory_bytes
    available = host_reading.available_memory_bytes
    if native_support is None:
        from .packed_native_kernel import native_packed_kernel_available
        native_support = {"cpu": _truth(native_packed_kernel_available), "cuda": False,
                          "mps": hasattr(getattr(torch_module, "mps", None), "compile_shader")}
    devices = [_device("ram:system", "System RAM", "ram", "cpu", "ram:system", total, available,
                       host_reading.process_memory_bytes, None, False, execution="cpu", native=native_support.get("cpu", False))]
    from accelerator_bootstrap import accelerator_bootstrap_warnings
    warnings = accelerator_bootstrap_warnings()
    cuda = getattr(torch_module, "cuda", None)
    if not getattr(getattr(torch_module, "version", None), "cuda", None) and not getattr(getattr(torch_module, "version", None), "hip", None):
        from .mini_cuda_direct import direct_cuda_topology

        devices.extend(direct_cuda_topology(cancelled, host_total=total, host_available=available))
    if cuda is not None and _truth(cuda.is_available):
        for index in range(_count(cuda.device_count) or 0):
            if cancelled():
                raise InterruptedError("device enumeration cancelled")
            try:
                properties = cuda.get_device_properties(index)
                from .integrated_gpu import hip_device_pci_identity, integrated_gpu_identity
                from .mini_projection_preferences import _ROCM_PROJECTION
                integrated = integrated_gpu_identity(torch_module, index, properties)
                native_id = str(getattr(properties, "uuid", "") or getattr(properties, "pci_bus_id", "") or index)
                if integrated["rocm"] and not _ROCM_PROJECTION.fullmatch("cuda:" + native_id):
                    native_id = hip_device_pci_identity(torch_module, index) or native_id
                if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9:._-]{0,240}", native_id) is None:
                    native_id = hashlib.sha256(native_id.encode()).hexdigest()
                identifier = "cuda:" + native_id
                try:
                    free, capacity = (int(value) for value in cuda.mem_get_info(index))
                except (AttributeError, RuntimeError, ValueError):
                    free, capacity = None, _count(lambda: properties.total_memory)
                supported = bool(native_support.get("cuda", False))
                shared = integrated["integrated"] is True
                unknown_rocm = integrated["rocm"] and integrated["integrated"] is None
                label = str(getattr(properties, "name", "CUDA %d" % index))
                if integrated["rocm"]:
                    label += " · AMD APU / ROCm" if shared else " · AMD ROCm"
                group = "ram:system" if shared else "rocm:physical-unverified" if unknown_rocm else identifier
                entry = _device(identifier, label, "gpu", "cuda", group,
                    capacity, free, _count(lambda: cuda.memory_allocated(index)), _count(lambda: cuda.memory_reserved(index)),
                    None if unknown_rocm else shared, execution="cuda:%d" % index, native=supported,
                    reason=None if supported else "native-packed-compute-kernel-unavailable")
                if unknown_rocm:
                    entry["tensorStorageSupported"] = False
                    entry["storageUnavailableReason"] = "ROCm memory sharing is unverified; no extra physical RAM is assumed."
                if shared:
                    # The runtime's addressable carve-out is a limit within
                    # RAM, never a second physical pool or an enlarged grant.
                    entry["recommendedLimitBytes"] = capacity
                    entry["totalBytes"] = total
                    entry["availableBytes"] = min(free, available) if free is not None and available is not None else free
                # CUDA/ROCm transport is separate from architecture math.
                # Discovery observes only; no Tensor/probe is allocated.
                entry["tensorStorageSupported"] = (not unknown_rocm
                    and type(capacity) is int and capacity > 0 and type(free) is int and 0 <= free <= capacity
                    and type(entry["totalBytes"]) is int and entry["totalBytes"] > 0
                    and type(entry["availableBytes"]) is int
                    and all(type(entry[key]) is int and entry[key] >= 0
                            for key in ("allocatedBytes", "reservedBytes"))
                    and callable(getattr(cuda, "synchronize", None)))
                entry["allocatorLimitSupported"] = callable(getattr(cuda, "set_per_process_memory_fraction", None))
                if integrated["rocm"] and entry["tensorStorageSupported"] and _ROCM_PROJECTION.fullmatch(identifier):
                    entry["miniRocmProjection"] = True
                if shared and not entry["tensorStorageSupported"]:
                    entry["storageUnavailableReason"] = "Shared CUDA tensor transport awaits measured capacity, allocator counters and synchronization."
                devices.append(entry)
            except (AttributeError, RuntimeError, ValueError, OSError) as error:
                warnings.append("CUDA device %d could not be inspected: %s" % (index, error))
    mps = getattr(torch_module, "mps", None)
    mps_backend = getattr(getattr(torch_module, "backends", None), "mps", None)
    mps_entry = None
    if mps is not None and mps_backend is not None and _truth(mps_backend.is_available):
        unified = platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}
        recommended = _count(lambda: mps.recommended_max_memory())
        driver = _count(lambda: mps.driver_allocated_memory())
        free = max(0, recommended - driver) if recommended is not None and driver is not None else None
        if unified and available is not None:
            free = min(free, available) if free is not None else available
        entry = _device("mps:0", "Apple Metal", "gpu", "mps", "ram:system" if unified else "mps:0",
            total if unified else None, free, _count(lambda: mps.current_allocated_memory()), driver,
            unified, execution="mps", native=native_support.get("mps", False),
            reason=None if native_support.get("mps", False) else "native-packed-compute-kernel-unavailable")
        entry["recommendedLimitBytes"] = recommended
        capacity = entry["totalBytes"] if entry["totalBytes"] is not None else recommended
        entry["tensorStorageSupported"] = (type(capacity) is int and capacity > 0
            and all(type(entry[key]) is int and entry[key] >= 0
                    for key in ("availableBytes", "allocatedBytes", "reservedBytes"))
            and callable(getattr(mps, "synchronize", None)))
        entry["allocatorLimitSupported"] = callable(getattr(mps, "set_per_process_memory_fraction", None))
        devices.append(entry)
        mps_entry = entry
    if platform.system() == "Darwin" and platform.machine().lower() in {"x86_64", "amd64"}:
        from .mini_metal_direct import native_intel_metal_observation
        native_metal = native_intel_metal_observation()
        if native_metal is not None:
            if mps_entry is None:
                # Keep the portable allocation preference visible, but do
                # not let generic tensor placement mistake this for Torch.
                unified = native_metal["unifiedMemory"]
                mps_entry = _device("mps:0", "Metal · Mini projections", "gpu", "mps",
                    "ram:system" if unified else "mps:0", total if unified else None,
                    None, None, None, unified, native=False,
                    reason="Only Mini's direct Metal projection transport is available.")
                mps_entry.update(tensorStorageSupported=False, allocatorLimitSupported=False)
                devices.append(mps_entry)
            mps_entry["nativeMiniMetal"] = native_metal
    from .optional_native_execution import attach_native_compute_capability
    devices.extend(attach_native_compute_capability(entry, torch_module=torch_module)
        for entry in registered_accelerator_devices(torch_module, cancelled=cancelled))
    if platform.system() in {"Linux", "Windows"}:
        from .mini_vulkan_direct import direct_vulkan_topology

        # UUIDs from another runtime are not necessarily presented in Vulkan
        # syntax. If we cannot de-alias the physical pool, keep its incumbent
        # usable transport and don't publish a second capacity.
        aliases = set()
        for entry in devices:
            if entry.get("backend") == "xpu":
                aliases.add(0x8086)
            elif entry.get("backend") == "cuda":
                aliases.add(0x1002 if getattr(getattr(torch_module, "version", None), "hip", None) else 0x10de)
        devices.extend(direct_vulkan_topology(cancelled, excluded_vendors=aliases, host_total=total, host_available=available))
    from .graph_npu import discover_graph_npus
    for entry in discover_graph_npus(measure=measure, policy=policy, cancelled=cancelled):
        # Graph-only CPU NPUs borrow the existing RAM pool. They never expose
        # Torch byte storage or authorize a whole-brain device migration.
        devices.append({**entry, "memoryGroupId": "ram:system", "unifiedMemory": True,
            "totalBytes": total, "availableBytes": available, "allocatedBytes": None,
            "reservedBytes": None, "tensorStorageSupported": False, "allocatorLimitSupported": False})
    seen_paths = set()
    for supplied in storage_paths:
        path = Path(supplied)
        if not path.is_absolute() or path.is_symlink() or not path.is_dir():
            raise ValueError("hardware probes require an existing selected pool directory")
        path = path.resolve()
        if str(path) in seen_paths:
            continue
        seen_paths.add(str(path))
        stat = path.stat()
        usage = shutil.disk_usage(path)
        identifier = "storage:" + hashlib.sha256(str(path).encode()).hexdigest()[:24]
        entry = _device(identifier, str(path), "storage", "filesystem", "volume:%d" % stat.st_dev,
                        int(usage.total), int(usage.free), None, None, False)
        entry.update(poolDirectory=str(path), filesystemDeviceId=str(stat.st_dev), readOnly=not os.access(path, os.W_OK))
        devices.append(entry)
    links = []
    memory_devices = [item for item in devices if "executionDevice" in item and not item.get("projectionOnly") and not _mini_projection_only(item)]
    for source in memory_devices:
        for destination in memory_devices:
            if source is destination:
                continue
            peer = None
            if source["backend"] == destination["backend"] == "cuda":
                try:
                    peer = bool(cuda.can_device_access_peer(int(source["executionDevice"].split(":")[-1]), int(destination["executionDevice"].split(":")[-1])))
                except (AttributeError, RuntimeError, ValueError):
                    pass
            links.append({"from": source["id"], "to": destination["id"], "peerAccess": peer})
    result = {"format": TOPOLOGY_FORMAT, "version": 1, "measuredAt": _iso(), "platform": platform.system().lower(),
              "architecture": platform.machine(), "devices": devices, "links": links,
              "measurementRequested": measure, "neuralModelConstructed": False, "warnings": warnings}
    if measure:
        measured = result
        if probe_device_ids is not None:
            if (not isinstance(probe_device_ids, (list, tuple)) or any(not isinstance(item, str) for item in probe_device_ids)
                    or len(set(probe_device_ids)) != len(probe_device_ids)
                    or not set(probe_device_ids).issubset({entry["id"] for entry in devices})):
                raise ValueError("hardware probes require observed selected device identities")
            selected = set(probe_device_ids)
            host_ids = {entry["id"] for entry in devices if entry["kind"] == "ram"}
            measured = {**result, "devices": [entry for entry in devices if entry["id"] in selected],
                        # Automatic page placement currently stages via CPU.
                        # Do not spend startup time probing unused N² peer paths;
                        # explicit Measure still profiles every available link.
                        "links": [link for link in links if link["from"] in selected and link["to"] in selected
                                  and (link["from"] in host_ids or link["to"] in host_ids)]}
        _measure(measured, torch_module, policy, probe_budget_bytes, cancelled, clock_ns)
    return result


def _measurement(samples, byte_count, scope):
    middle = int(statistics.median(samples))
    if middle <= 0:
        raise RuntimeError("hardware probe clock did not advance")
    return {"bytesPerSecond": max(1, byte_count * 1_000_000_000 // middle), "sampleBytes": byte_count,
            "runs": len(samples), "medianNanoseconds": middle, "measuredAt": _iso(), "scope": scope}


def _sync(torch, entry):
    backend = entry["backend"]
    if backend == "cuda":
        torch.cuda.synchronize(entry["executionDevice"])
    elif backend == "mps":
        torch.mps.synchronize()
    elif backend in OPTIONAL_STORAGE_BACKENDS:
        synchronize_optional_device(torch, entry["executionDevice"])


def _measure(topology, torch, policy, budget, cancelled, clock_ns):
    # Small cache-scale copies give placement evidence, not neural throughput.
    count = min(PROBE_MAX_BYTES, budget // 8)
    if count < 4096:
        topology["warnings"].append("Device measurements await at least 32 KiB of admitted probe memory.")
        return
    by_id = {entry["id"]: entry for entry in topology["devices"]}

    def boundary():
        if cancelled():
            raise InterruptedError("hardware measurement cancelled at a copy boundary")

    def check(entries, bytes_each):
        boundary()
        for entry in entries:
            free = entry["availableBytes"]
            capacity = entry["totalBytes"] or entry.get("recommendedLimitBytes")
            # Enumeration describes identity/capacity. Another application can
            # allocate between probes, so each new GPU copy observes allocator
            # headroom again instead of spending the initial snapshot twice.
            if entry["backend"] == "cuda":
                free, capacity = torch.cuda.mem_get_info(entry["executionDevice"])
            elif entry["backend"] == "mps":
                capacity = torch.mps.recommended_max_memory()
                free = max(0, capacity - torch.mps.driver_allocated_memory())
            elif entry["backend"] in OPTIONAL_STORAGE_BACKENDS:
                fresh = optional_device_snapshot(torch, entry["executionDevice"])
                if (fresh["id"] != entry["id"] or fresh["memoryGroupId"] != entry["memoryGroupId"]
                        or fresh["tensorStorageSupported"] is not True):
                    raise RuntimeError("optional device probe lost its registered byte-storage identity")
                free, capacity = fresh["availableBytes"], fresh["totalBytes"]
            if type(free) is not int or type(capacity) is not int or free < 0 or capacity < 1:
                raise RuntimeError("device probe awaits measured free memory")
            reserve = max(1, int(capacity or 0) // 10)
            if free is None or free < bytes_each * 4 + reserve:
                raise RuntimeError("device probe awaits measured free memory")

    def lease():
        return policy.reserve_ram(count * 8, "bounded hardware copy measurement") if policy is not None else nullcontext()

    def copy_probe(source, destination, scope):
        check((source, destination), count)
        with lease() as held:
            left = torch.empty(count, dtype=torch.uint8, device=source["executionDevice"])
            right = torch.empty(count, dtype=torch.uint8, device=destination["executionDevice"])
            if held is not None and hasattr(held, "mark_allocated"):
                held.mark_allocated(count * 2)
            try:
                left.fill_(7)
                _sync(torch, source)
                right.copy_(left)
                _sync(torch, destination)
                samples = []
                for _ in range(3):
                    boundary()
                    start = clock_ns()
                    right.copy_(left)
                    _sync(torch, destination)
                    samples.append(clock_ns() - start)
                return _measurement(samples, count, scope)
            finally:
                del left, right
    for entry in topology["devices"]:
        boundary()
        if _mini_projection_only(entry):
            continue  # No Torch storage or advertised transfer rate for the stand-alone projection ABI.
        try:
            if "executionDevice" in entry and (entry["backend"] in {"cpu", "cuda", "mps"} or entry.get("tensorStorageSupported") is True):
                entry["measurement"] = copy_probe(entry, entry, "memory-copy")
            elif entry["kind"] == "storage" and not entry["readOnly"]:
                if entry["availableBytes"] is None or entry["availableBytes"] < count * 4:
                    raise RuntimeError("storage probe awaits measured free space")
                with lease():
                    payload = bytes([73]) * count
                    path = Path(entry["poolDirectory"]) / (".omni-device-probe-%s.tmp" % uuid.uuid4().hex)
                    handle = None
                    try:
                        usage = shutil.disk_usage(path.parent)
                        reserve = (max(int(policy.configured_disk_reserve), policy._adaptive_disk_reserve(usage.total))
                                   if policy is not None else 0)
                        if usage.free - count < reserve:
                            raise RuntimeError("selected-drive probe would cross its disk reserve")
                        handle = path.open("x+b", buffering=0)
                        os.chmod(path, 0o600)
                        samples = []
                        for _ in range(3):
                            boundary()
                            handle.seek(0)
                            start = clock_ns()
                            written = handle.write(payload)
                            if written != count:
                                raise RuntimeError("storage probe was not fully written")
                            handle.flush(); os.fsync(handle.fileno())
                            samples.append(clock_ns() - start)
                        entry["measurement"] = _measurement(samples, count, "durable-file-write")
                        # Page restoration is read-heavy. Observe the same bounded
                        # file interface without flushing system-wide caches or
                        # claiming this tiny probe measures raw SSD/HDD bandwidth.
                        read_samples = []
                        for _ in range(3):
                            boundary()
                            handle.seek(0)
                            start = clock_ns()
                            restored = handle.read(count)
                            elapsed = clock_ns() - start
                            if restored != payload:
                                raise RuntimeError("storage probe read did not preserve its bytes")
                            read_samples.append(elapsed)
                        entry["readMeasurement"] = _measurement(read_samples, count, "file-read")
                    finally:
                        if handle is not None:
                            handle.close()
                            path.unlink(missing_ok=True)
        except InterruptedError:
            raise
        except (RuntimeError, OSError, ValueError, AttributeError, TypeError) as error:
            topology["warnings"].append("%s measurement unavailable: %s" % (entry["label"], error))
    for link in topology["links"]:
        source, destination = by_id[link["from"]], by_id[link["to"]]
        if (source["backend"] not in {"cpu", "cuda", "mps"} and source.get("tensorStorageSupported") is not True
                or destination["backend"] not in {"cpu", "cuda", "mps"} and destination.get("tensorStorageSupported") is not True):
            link["unavailableReason"] = "transfer-backend-unavailable"
            continue
        try:
            link["measurement"] = copy_probe(source, destination, "device-transfer")
        except InterruptedError:
            raise
        except (RuntimeError, OSError, ValueError, AttributeError, TypeError) as error:
            link["unavailableReason"] = str(error)

from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_register_direct_native_helpers(globals())

