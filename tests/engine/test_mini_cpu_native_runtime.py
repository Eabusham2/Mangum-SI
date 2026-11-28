from dataclasses import replace
import json
from pathlib import Path
import struct
import subprocess
import sys
from time import perf_counter_ns

import pytest

from tests.engine.test_mini_linear_acceleration import resources


def test_optional_mini_cpu_artifact_absent_keeps_the_reference(tmp_path):
    from omni_core.mini_native_kernel import load_mini_native_kernel

    assert load_mini_native_kernel(tmp_path) is None


def test_optional_mini_cpu_artifact_needs_the_exact_trusted_manifest(tmp_path):
    from omni_core.mini_native_kernel import load_mini_native_kernel, mini_library_name

    (tmp_path / mini_library_name()).write_bytes(b"not an executable library")
    (tmp_path / "mini-littlebit-manifest.json").write_text(json.dumps({"abi": True}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="manifest identity"):
        load_mini_native_kernel(tmp_path)


def test_production_candidate_keeps_reference_when_native_artifact_is_unavailable(monkeypatch):
    from omni_core import mini_littlebit_batch as batches
    from omni_core.acceleration import acceleration_scope
    from omni_core.mini_littlebit import MiniLayout, MiniPath, pack_payload

    layout = MiniLayout(1, 1, (1,))
    packed = pack_payload(layout, (MiniPath((0.5,), (2.0,), (0.25,), (-1,), (1,)),))
    checked = []

    def missing():
        checked.append(True)
        return None

    monkeypatch.setattr(batches, "installed_mini_cpu_kernel", missing, raising=False)
    with acceleration_scope(False):
        assert batches.batch_forward(layout, packed, ((8.0,),)) == ((-2.0,),)
    assert checked == []
    with acceleration_scope(True):
        assert batches.batch_forward(layout, packed, ((8.0,),)) == ((-2.0,),)
    assert checked == [True]


@pytest.fixture(scope="module")
def compiled_mini(tmp_path_factory):
    from omni_core.mini_native_kernel import load_mini_native_kernel

    home = Path(__file__).resolve().parents[2]
    destination = tmp_path_factory.mktemp("native-mini-cpu")
    subprocess.run([sys.executable, str(home / "scripts" / "build-mini-native-kernels.py"),
                    "--output-directory", str(destination)], check=True, timeout=45, capture_output=True)
    kernel = load_mini_native_kernel(destination)
    assert kernel is not None
    return kernel


def test_production_batch_candidate_uses_compiled_mini_only_with_acceleration(compiled_mini, monkeypatch):
    from omni_core import mini_littlebit_batch as batches
    from omni_core.acceleration import acceleration_scope
    from omni_core.mini_littlebit import MiniLayout, MiniPath, pack_payload
    from omni_core.mini_littlebit_ops import PackedMiniProjection

    layout = MiniLayout(5, 7, (2, 2))
    source = pack_payload(layout, (
        MiniPath((-0.0, 1.0, -2.0, 2.0 ** -24, 0.125), (0.25, -0.5, 1.5, 0.75, -2., -0., 0.),
                 (0.125, 3.), [1, -1] * 5, [1, -1] * 7),
        MiniPath((0.0, -1.0, 2.0, 0.125, -0.5), (0.5, -1.5, 2.0, -0., 3., -0.5, 1.),
                 (1., -0.25), [-1, 1] * 5, [1, 1, -1, -1, 1, 1, -1] * 2),
    ))
    rows = ((-0.0, 0.0, 1.0, -1.0, 2.0 ** -55, 0.25, -3.5), (0., -0., 1.2, 2., -3.7, 1., -2.))
    projection = PackedMiniProjection(layout, source)
    expected = tuple(projection.forward(row) for row in rows)
    calls = []

    def execute(*args):
        status = compiled_mini.forward(*args)
        calls.append(status)
        return status

    kernel = replace(compiled_mini, forward=execute)
    monkeypatch.setattr(batches, "installed_mini_cpu_kernel", lambda: kernel)
    with acceleration_scope(False):
        off = batches.batch_forward(layout, source, rows)
    assert calls == []
    with acceleration_scope(True):
        on = batches.batch_forward(layout, source, rows)
    assert calls == [0], "the native export must succeed, not silently fall back"
    to_bytes = lambda value: b"".join(struct.pack("<d", component) for row in value for component in row)
    assert to_bytes(on) == to_bytes(off) == to_bytes(expected)
    assert compiled_mini.identity


def test_compiled_mini_qualifies_with_the_complete_cpu_decoder(compiled_mini, resources, monkeypatch):
    import torch

    from omni_core import mini_linear_acceleration as speed, mini_littlebit_batch as batches
    from omni_core.acceleration import acceleration_scope
    from omni_core.mini_native_decoder import construct_mini_decoder

    decoder = construct_mini_decoder(*resources)
    ids = torch.tensor([[3, 7, 19]])
    statuses = []

    def execute(*args):
        status = compiled_mini.forward(*args)
        statuses.append(status)
        return status

    counted = replace(compiled_mini, forward=execute)
    signature = speed._decoder_signature
    signature_calls, signature_ns = 0, 0

    def measure_signature(model):
        nonlocal signature_calls, signature_ns
        start = perf_counter_ns()
        try:
            return signature(model)
        finally:
            signature_calls += 1
            signature_ns += perf_counter_ns() - start

    with monkeypatch.context() as observation:
        observation.setattr(batches, "installed_mini_cpu_kernel", lambda: counted)
        observation.setattr(speed, "_decoder_signature", measure_signature)
        with acceleration_scope(True):
            counted_report = speed._qualify_decoder(decoder, ids, use_cache=True)
    assert counted_report.exact and statuses and set(statuses) == {0}

    # Time the real, unwrapped entry point; an observation wrapper would add
    # Python time to each component and could change the live promotion.
    monkeypatch.setattr(batches, "installed_mini_cpu_kernel", lambda: compiled_mini)
    with acceleration_scope(True):
        report = speed._qualify_decoder(decoder, ids, use_cache=True)
    assert report.exact
    assert len(report.candidate_batches) == 2
    assert report.enabled == (all(report.candidate_batches) and not report.candidate_refused and all(
        0 < new < .95 * old for old, new in zip(report.reference_seconds, report.candidate_seconds)))
    print({"scope": "complete Mini CPU micro decoder with a resident cache, two decode tokens",
        "native_calls_in_exact_probe": len(statuses), "reference_seconds": report.reference_seconds,
        "candidate_seconds": report.candidate_seconds, "promoted": report.enabled,
        "signature_calls_in_instrumented_probe": signature_calls, "signature_ms_in_instrumented_probe": signature_ns / 1e6})


@pytest.mark.parametrize("native_refuses", (False, True))
def test_compiled_decoder_candidate_only_rescans_on_native_refusal(compiled_mini, monkeypatch, native_refuses):
    from omni_core import mini_linear_acceleration as speed, mini_littlebit_batch as batches
    from omni_core.acceleration import acceleration_scope
    from omni_core.mini_littlebit import MiniLayout, MiniPath, pack_payload
    from omni_core.mini_littlebit_ops import PackedMiniProjection
    from omni_core.mini_paged_owner import MiniInferenceSnapshot

    layout = MiniLayout(1, 1, (1,))
    payload = pack_payload(layout, (MiniPath((0.5,), (2.0,), (0.25,), (-1,), (1,)),))
    snapshot = MiniInferenceSnapshot(PackedMiniProjection(layout, payload), (1.0,), 0)
    scanned = []
    executed = []
    scan = batches._validated_view

    def counted(*args):
        scanned.append(True)
        return scan(*args)

    def execute(*args):
        # ABI refusal must reenter stock arithmetic, not use the uncommitted
        # native output or retry the same fault for this source.
        executed.append(True)
        return 2 if native_refuses else compiled_mini.forward(*args)

    kernel = replace(compiled_mini, forward=execute)
    monkeypatch.setattr(batches, "_validated_view", counted)
    monkeypatch.setattr(batches, "installed_mini_cpu_kernel", lambda: kernel)
    with acceleration_scope(True):
        # The immutable published snapshot and the actual compiled operator
        # both validate the bytes. A third, Python scan adds decode work.
        assert speed._candidate(snapshot, ((8.0,), (-4.0,))) == ((-1.0,), (2.0,))
    assert executed == [True]
    assert scanned == ([True] if native_refuses else [])
