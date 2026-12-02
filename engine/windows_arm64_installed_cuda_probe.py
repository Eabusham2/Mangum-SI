"""Bounded local qualification of an installed native Mini CUDA tile.

This is not a neural request, placement grant, or speed claim for a chat.
Nothing from the standalone scratch owner is written to Studio's allocation.
"""
from contextlib import contextmanager
import ctypes as C
import faulthandler
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import struct
import sys
import sysconfig
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter_ns
from uuid import UUID


class CudaProbeRetirementUnknown(RuntimeError):
    """Publish no evidence; the standalone process must exit with its lease."""


def measure_exact_projection(cpu, cuda, *, cpu_bytes, cuda_bytes, clock=perf_counter_ns, cancelled=lambda: False):
    def run(operation, convert):
        if cancelled():
            raise InterruptedError("Native CUDA fixture stopped.")
        started = clock()
        output = operation()
        elapsed = clock() - started
        if output is None:
            raise ValueError("Packed CUDA qualification declined; fallback is not allowed.")
        raw = convert(output)
        if type(raw) is not bytes or not raw or type(elapsed) is not int or elapsed <= 0:
            raise ValueError("Packed projection did not return exact bytes and a positive timing.")
        return raw, elapsed

    expected, _ = run(cpu, cpu_bytes)
    first_cuda, _ = run(cuda, cuda_bytes)
    if first_cuda != expected:
        raise ValueError("Packed CPU/CUDA results are not bit-exact.")
    rounds = [[], []]
    routes = ((cpu, cpu_bytes), (cuda, cuda_bytes))
    for sample in range(5):
        # Alternate the order instead of charging all thermal drift to one arm.
        for index in ((0, 1) if sample % 2 == 0 else (1, 0)):
            raw, elapsed = run(*routes[index])
            if raw != expected:
                raise ValueError("Measured packed CPU/CUDA results are not bit-exact.")
            rounds[index].append(elapsed)
    cpu_ms, cuda_ms = (median(samples) / 1_000_000 for samples in rounds)
    if cuda_ms >= cpu_ms:
        raise ValueError("The synchronized packed CUDA tile was not faster than packed CPU.")
    return {"cpuOutputSha256": sha256(expected).hexdigest(), "cudaOutputSha256": sha256(first_cuda).hexdigest(),
            "cpuMedianMs": cpu_ms, "cudaMedianMs": cuda_ms, "samples": 5, "fallbackObserved": False}


@contextmanager
def direct_probe_window(api, index, uuid_bytes, capacity):
    handle = C.c_void_p()
    try:
        status = api["open_unified"](index, C.c_char_p(uuid_bytes), capacity, C.byref(handle))
        if status not in (0, 1) or status == 0 and not handle:
            raise CudaProbeRetirementUnknown("The native CUDA open acknowledgment is uncertain.")
        if status:
            raise ValueError("The exact WDDM CUDA arena could not open.")
        yield handle
    finally:
        if handle and api["close"](handle):
            raise CudaProbeRetirementUnknown("The native CUDA arena did not acknowledge retirement.")


def _driver_identity(identifier, direct):
    library = direct._nvml_library()
    bind = direct._bind
    init = bind(library, "nvmlInit_v2", [])
    stop = bind(library, "nvmlShutdown", [])
    lookup = bind(library, "nvmlDeviceGetHandleByUUID", [C.c_char_p, C.POINTER(C.c_void_p)])
    capability = bind(library, "nvmlDeviceGetCudaComputeCapability", [C.c_void_p, C.POINTER(C.c_int), C.POINTER(C.c_int)])
    read_version = bind(library, "nvmlSystemGetDriverVersion", [C.c_void_p, C.c_uint])
    if init():
        raise ValueError("NVIDIA management API could not initialize its driver identity.")
    try:
        device, major, minor = C.c_void_p(), C.c_int(), C.c_int()
        driver = C.create_string_buffer(80)
        if (lookup(identifier.encode("ascii"), C.byref(device)) or not device
                or capability(device, C.byref(major), C.byref(minor)) or (major.value, minor.value) != (12, 1)
                or read_version(C.cast(driver, C.c_void_p), len(driver))):
            raise ValueError("Expected the matching physical SM 12.1 RTX Spark adapter and live driver version.")
        version = driver.value.decode("ascii")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,78}", version):
            raise ValueError("The NVIDIA driver did not report a usable release identifier.")
    finally:
        if stop():
            raise ValueError("NVIDIA management API did not acknowledge qualification cleanup.")
    return version


def _fixture():
    import torch
    from omni_core.mini_littlebit import MiniLayout, MiniPath, pack_payload
    from omni_core.mini_littlebit_ops import PackedMiniProjection

    layout = MiniLayout(512, 768, (40, 40))
    signs = lambda count, offset: tuple(-1 if (index + offset) % 7 < 3 else 1 for index in range(count))
    paths = tuple(MiniPath((.25,) * layout.rows, (.5,) * layout.cols, (1.,) * rank,
                           signs(layout.rows * rank, index), signs(rank * layout.cols, index + 2))
                  for index, rank in enumerate(layout.ranks))
    payload = pack_payload(layout, paths)
    rows = tuple(tuple(((index + 3 * row) % 32 - 16) / 8 for index in range(layout.cols)) for row in range(16))
    return PackedMiniProjection(layout, payload), rows, torch.tensor(rows, dtype=torch.float64, device="cpu")


def _run_installed():
    import torch
    from omni_core import mini_cuda_direct as direct
    from omni_core.mini_native_kernel import installed_mini_cpu_kernel
    from omni_core.offload import ResourcePolicy, _windows_memory
    from omni_core.shared_resource_ledger import SharedResourceLedger
    from windows_arm64_installed_codec_probe import _hash_file

    worker = Path(sys.executable).resolve(strict=True)
    if worker.name != "omni-engine.exe" or worker.parent.name != "engine-runtime":
        raise ValueError("CUDA qualification needs the worker inside the packaged resources.")
    deadline = monotonic() + 30
    cancelled = lambda: monotonic() >= deadline
    with TemporaryDirectory(prefix="omni-arm64-cuda-qualification-") as directory:
        scratch = Path(directory).resolve(strict=True)
        policy = ResourcePolicy(scratch, include_accelerator_memory=False, shared_storage_pool_bytes=8 * 1024 ** 2,
                                shared_ledger=SharedResourceLedger(scratch / "quota.sqlite3"))
        allowance = direct._ARENA + direct._COLD
        lease = policy.reserve_ram(allowance + 32 * 1024 ** 2, "standalone RTX Spark qualification CUDA and CPU windows")
        retired = True
        try:
            worker_sha = _hash_file(worker, 64 * 1024 ** 2, executable=True, cancelled=cancelled)
            direct_candidate = direct.direct_artifact()
            if direct_candidate is None:
                raise ValueError("The installed worker has no usable native direct Mini CUDA sidecar.")
            api, artifact = direct_candidate
            if artifact.manifest["sm"] != "121" or artifact.manifest["architecture"] != "arm64":
                raise ValueError("The installed sidecar is not the native RTX Spark SM121 build.")
            binary_sha = _hash_file(artifact.binary, 64 * 1024 ** 2, executable=True, cancelled=cancelled)
            if binary_sha != artifact.manifest["sha256"]:
                raise ValueError("The installed native CUDA file no longer matches its sidecar seal.")
            candidates = [(index, identifier) for index in range(max(0, api["devices"]()))
                          if (identifier := direct._identifier(api, index, shared=True)) is not None]
            if len(candidates) != 1:
                raise ValueError("RTX Spark qualification requires one unambiguous native WDDM CUDA adapter.")
            index, identifier = candidates[0]
            driver_version = _driver_identity(identifier, direct)
            stable_device = UUID(identifier.removeprefix("GPU-")).bytes

            def budget():
                if cancelled():
                    raise InterruptedError("Local CUDA probe time budget expired.")
                if direct._identifier(api, index, shared=True) != identifier:
                    raise ValueError("Native CUDA adapter changed during proof.")
                capacity = direct._shared_capacity(api, index, identifier, *_windows_memory())
                if capacity is None or capacity[2] < allowance:
                    raise ValueError("The live WDDM adapter cannot admit the native probe envelope.")
                return capacity

            if budget()[0] < allowance:
                raise ValueError("The live WDDM adapter has insufficient room for the probe.")
            source, rows, input_values = _fixture()
            kernel = installed_mini_cpu_kernel()
            if kernel is None:
                raise ValueError("Native CPU packed Mini baseline is unavailable; no slower Python baseline is substituted.")
            pack = lambda values: b"".join(struct.pack("<%dd" % source.layout.rows, *row) for row in values)
            cpu = lambda: kernel.project(source.layout, source.payload, rows)
            check = cpu()
            expected_head = struct.pack("<%dd" % source.layout.rows, *source.forward(rows[0]))
            if check is None or pack(check)[:len(expected_head)] != expected_head:
                raise ValueError("The packed CPU baseline differs from the independent ordered reference.")

            before = budget()
            with direct_probe_window(api, index, stable_device, direct._ARENA) as handle:
                opened = budget()
                if before[0] - opened[0] > allowance or opened[3] - before[3] > allowance:
                    raise ValueError("RTX Spark context exceeded its measured opening budget.")
                next_budget = monotonic() + .1

                def cuda():
                    nonlocal next_budget
                    # Match the hot production window's WDDM polling cadence.
                    if monotonic() >= next_budget:
                        current = budget()
                        if current[3] - before[3] > allowance:
                            raise ValueError("RTX Spark projection exceeded its original WDDM promise.")
                        next_budget = monotonic() + .1
                    artifact.require_current()
                    status, output = direct._project_on_direct_handle(api, handle, source, input_values)
                    if status or not bool(torch.isfinite(output).all()):
                        raise ValueError("The actual native CUDA projection refused; no fallback is allowed.")
                    return output

                measured = measure_exact_projection(cpu, cuda, cpu_bytes=pack,
                    cuda_bytes=lambda output: output.view(torch.uint8).numpy().tobytes(), cancelled=cancelled)
                if budget()[3] - before[3] > allowance:
                    raise ValueError("The native CUDA window exceeded its final WDDM budget.")
        except CudaProbeRetirementUnknown:
            retired = False
            raise
        finally:
            if retired:
                lease.release()
    return {"format": "omni-windows-arm64-installed-cuda-probe", "version": 1, "hostArchitecture": "arm64",
            "workerExecutableSha256": worker_sha, "device": "rtx-spark", "physicalDeviceTested": True,
            "driverVersion": driver_version, "computeCapability": "12.1", "binaryPeMachine": "arm64",
            "binarySha256": binary_sha, "sourceSha256": artifact.manifest["sourceSha256"],
            "operation": "mini-littlebit-ordered-f64", "timingScope": "warmed-tile-with-host-transfers", **measured}


def main(arguments):
    if arguments or sys.platform != "win32" or sysconfig.get_platform() != "win-arm64" or not getattr(sys, "frozen", False):
        raise ValueError("RTX Spark qualification requires the installed native Windows ARM64 worker; no input is accepted.")
    faulthandler.dump_traceback_later(45, exit=True)
    try:
        print(json.dumps(_run_installed()), flush=True)
    finally:
        faulthandler.cancel_dump_traceback_later()
    return 0
