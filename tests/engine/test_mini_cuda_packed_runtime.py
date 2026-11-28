"""Qualification plumbing, not simulated CUDA execution."""
import hashlib
import json
from pathlib import Path

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.mini_littlebit import MiniLayout, MiniPath, pack_payload
from omni_core.mini_littlebit_ops import PackedMiniProjection
from omni_core.native_device_residency import NativeModuleResidencyUnavailable


def _source():
    layout = MiniLayout(3, 7, (1, 1))
    path = MiniPath((1.,) * 3, (.5,) * 7, (1.,), (-1, 1, -1), (1,) * 7)
    return PackedMiniProjection(layout, pack_payload(layout, (path, path)))


def _unqualified_fixture(directory):
    name = "omni_mini_littlebit_cuda_f64.so"
    binary = directory / name
    data = b"temporary fixture only; never mapped as a device library"
    binary.write_bytes(data)
    source = hashlib.sha256()
    kernels = Path(__file__).resolve().parents[2] / "engine/omni_core/kernels"
    for short in ("mini_littlebit_cuda_arithmetic.h", "mini_littlebit_cuda_f64.cu", "mini_littlebit_cuda_windows_budget.h"):
        source.update(short.encode("ascii") + b"\0")
        source.update((kernels / short).read_bytes())
    manifest = directory / "mini-cuda-f64-manifest.json"
    manifest.write_text(json.dumps({"format": "omni-mini-cuda-f64-kernel", "abi": 1, "version": 1,
        "backend": "cuda", "platform": "linux", "architecture": "arm64", "file": name, "sm": "89",
        "operations": ["mini-littlebit-ordered-f64"], "sourceSha256": source.hexdigest(),
        "sha256": hashlib.sha256(data).hexdigest(), "compiler": "isolated non-executable fixture",
        "deviceQualificationPerformed": False, "kernelDynamicDeviceAllocations": False}), encoding="utf8")
    return binary


def test_mini_cuda_charges_real_packed_source_and_each_f64_tensor():
    from omni_core.mini_cuda_packed_runtime import mini_cuda_allocation

    request = mini_cuda_allocation(_source(), 3)
    assert request.packed_bytes == 48
    assert request.input_elements == 21 and request.output_elements == 9 and request.scratch_elements == 48
    assert request.device_tensor_bytes == 676
    assert request.device_window_bytes >= request.device_tensor_bytes
    with pytest.raises(ValueError, match="batch"):
        mini_cuda_allocation(_source(), 33)
    with pytest.raises(TypeError, match="packed"):
        mini_cuda_allocation(_source().layout, 3)


def test_mini_cuda_artifact_stays_unqualified_and_refuses_changed_or_linked_bytes(tmp_path):
    from omni_core.mini_cuda_packed_runtime import inspect_mini_cuda_artifact

    binary = _unqualified_fixture(tmp_path)
    accepted = inspect_mini_cuda_artifact(tmp_path, target_platform="linux", target_architecture="arm64")
    assert accepted.binary == binary and accepted.manifest["deviceQualificationPerformed"] is False
    external = tmp_path / "other.so"
    external.write_bytes(binary.read_bytes())
    binary.unlink()
    binary.symlink_to(external)
    with pytest.raises(ValueError, match="plain|linked"):
        inspect_mini_cuda_artifact(tmp_path, target_platform="linux", target_architecture="arm64")
    binary.unlink()
    binary.write_bytes(b"changed in place")
    with pytest.raises(ValueError, match="digest"):
        inspect_mini_cuda_artifact(tmp_path, target_platform="linux", target_architecture="arm64")


def test_mini_cuda_dispatch_never_loads_or_allocates_without_a_real_scope(tmp_path):
    from omni_core.mini_cuda_packed_runtime import qualify_mini_cuda_window

    x = torch.ones((3, 7), dtype=torch.float64)
    with acceleration_scope(False):
        assert qualify_mini_cuda_window(_source(), x, module_owner=None) is None
    with acceleration_scope(True), pytest.raises(NativeModuleResidencyUnavailable, match="genuine"):
        qualify_mini_cuda_window(_source(), x, module_owner=object())


def test_mini_cuda_build_check_does_not_probe_a_driver_before_allocation(monkeypatch):
    from omni_core import mini_cuda_packed_runtime as runtime

    def driver_probe():
        pytest.fail("unowned build check tried to inspect the CUDA driver")

    monkeypatch.setattr(runtime.sys, "platform", "linux")
    monkeypatch.setattr(torch.version, "cuda", "12.4")
    monkeypatch.setattr(torch.cuda, "is_available", driver_probe)
    assert runtime._cuda_backend_available()
    monkeypatch.setattr(torch.version, "cuda", None)
    assert not runtime._cuda_backend_available()
