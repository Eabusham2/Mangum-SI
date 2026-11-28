"""Actual Metal candidate precision tests; not auto-routing or speed qualification."""
from pathlib import Path
import math
import os
import random
import struct
from types import SimpleNamespace

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.cooperative_projection import _GpuRunner
from omni_core.mini_littlebit import MiniLayout, MiniPath, pack_payload
from omni_core.mini_littlebit_ops import PackedMiniProjection
from omni_core.shared_resource_ledger import SharedResourceLedger

SHADER = Path(__file__).resolve().parents[2] / "engine/omni_core/kernels/mini_littlebit_metal_fp64.metal"
PROBE = """
kernel void probe_add(device ulong* dst, const device ulong* a, const device ulong* b,
                      uint tid [[thread_position_in_grid]]) { dst[tid] = mini_add(a[tid], b[tid]); }
kernel void probe_half(device ulong* dst, const device ulong* a, const device int* b,
                      uint tid [[thread_position_in_grid]]) { dst[tid] = mini_mul_half(a[tid], uint(b[tid])); }
"""


@pytest.fixture(scope="module")
def device_shader():
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        pytest.skip("requires a real Metal compute device and the shader compiler")
    return torch.mps.compile_shader(SHADER.read_text(encoding="utf-8") + PROBE)


def _raw(values):
    original = list(values)
    # Direct integer-bit transfer: no device tensor uses a floating dtype.
    return torch.tensor(original, dtype=torch.float64).view(torch.int64).to("mps")


def _expected(values):
    # Candidate must refuse inf/NaN rather than publishing them to callers.
    return b"".join(struct.pack("<d", x) if math.isfinite(x) else bytes.fromhex("000000000000f87f") for x in values)


def test_real_metal_software_f64_rounding_and_signed_zero(device_shader):
    rng = random.Random(781)
    finite = [0., -0., 2.0 ** -1074, -2.0 ** -1074, 2.0 ** -1022, -2.0 ** -1022,
              1., -1., 2. ** 53, -2. ** 53, float.fromhex("0x1.fffffffffffffp+1023"),
              -float.fromhex("0x1.fffffffffffffp+1023"), 1. + 2. ** -52]
    pairs = [(a, b) for a in finite for b in finite]
    for i in range(256):
        exp = rng.randrange(-1070, 1024)
        pairs.append((math.ldexp(rng.uniform(-.9999, .9999), exp),
                      math.ldexp(rng.uniform(-.9999, .9999), max(-1070, exp - i % 61))))
    left, right = zip(*pairs, strict=True)
    dst = torch.empty(len(left), dtype=torch.int64, device="mps")
    device_shader.probe_add(dst, _raw(left), _raw(right), threads=len(left))
    assert dst.cpu().numpy().tobytes() == _expected(a + b for a, b in pairs)
    scales = [0., -0., 2. ** -24, -2. ** -24, 2. ** -14, .99951171875, -.3125, 1., 65504.]
    factors = [scales[i % len(scales)] for i in range(len(left))]
    bits = [struct.unpack("<H", struct.pack("<e", value))[0] for value in factors]
    device_shader.probe_half(dst, _raw(left), torch.tensor(bits, dtype=torch.int32, device="mps"), threads=len(left))
    assert dst.cpu().numpy().tobytes() == _expected(a * h for a, h in zip(left, factors, strict=True))


def _project(shader, layout, packed, rows):
    m, n, rank, parts, batch = layout.rows, layout.cols, layout.ranks[0], len(layout.ranks), len(rows)
    u = 2 * (m + n + rank)
    v = u + (m * rank + 7) // 8
    geom = torch.tensor([m, n, rank, parts, batch, layout.payload_bytes // parts, u, v],
                        dtype=torch.int32, device="mps")
    activity = _raw(x for row in rows for x in row)
    payload = torch.tensor(list(packed), dtype=torch.uint8, device="mps")
    scaled = torch.empty(batch * parts * n, dtype=torch.int64, device="mps")
    latent = torch.empty(batch * parts * rank, dtype=torch.int64, device="mps")
    output = torch.empty(batch * m, dtype=torch.int64, device="mps")
    units = torch.empty(batch * parts, dtype=torch.int32, device="mps")
    shader.mini_scale(scaled, payload, activity, geom, threads=scaled.numel())
    shader.mini_latent_units(units, scaled, geom, threads=units.numel())
    shader.mini_latent(latent, payload, scaled, units, geom, threads=latent.numel())
    shader.mini_project(output, payload, latent, geom, threads=output.numel())
    return output.cpu().numpy().tobytes()


def test_metal_fixed_point_accepts_only_a_proven_common_exact_unit(device_shader):
    geom = torch.tensor([1, 4, 1, 1, 2, 0, 0, 0], dtype=torch.int32, device="mps")
    safe = (1.0, -.5, .25, -0.)
    needs_order = (1.0, 2. ** -70, -1., 0.)
    units = torch.empty(2, dtype=torch.int32, device="mps")
    device_shader.mini_latent_units(units, _raw((*safe, *needs_order)), geom, threads=2)
    assert units.cpu().tolist() == [-2, 0x7FFFFFFF]


@pytest.mark.parametrize(("m", "n", "rank", "parts"), [(3, 7, 1, 2), (9, 8, 4, 2), (8, 21, 3, 1)])
def test_real_metal_packed_projection_matches_ordered_cpu_bits(device_shader, m, n, rank, parts):
    rng = random.Random(52)
    layout = MiniLayout(m, n, (rank,) * parts)
    scales = (0., -0., 2. ** -24, .99951171875, -.3125, 1., 65504.)
    paths = [MiniPath(tuple(rng.choices(scales, k=m)), tuple(rng.choices(scales, k=n)),
                      tuple(rng.choices(scales, k=rank)),
                      tuple(rng.choices((-1, 1), k=m * rank)), tuple(rng.choices((-1, 1), k=n * rank)))
             for _ in range(parts)]
    payload = pack_payload(layout, paths)
    rows = [(-0.,) * n, tuple(((2. ** 53, 1., -2. ** 53)[i % 3]) for i in range(n)),
            tuple(torch.linspace(-1, 1, n, dtype=torch.float32).double().tolist()),
            tuple(rng.uniform(-1., 1.) for _ in range(n)),
            tuple(math.ldexp(rng.uniform(-.9999, .9999), rng.randrange(-1060, 903)) for _ in range(n))]
    exact = PackedMiniProjection(layout, payload)
    assert _project(device_shader, layout, payload, rows) == _expected(y for row in rows for y in exact.forward(row))


@pytest.fixture
def selected_metal(tmp_path):
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        pytest.skip("requires the real Metal allocator and shader compiler")
    # These are isolated Main selection records, not a running Desktop grant.
    # SQLite leasing, all driver counters, allocator limits and fences are real.
    mib = 1 << 20
    owner, session, ceiling = "mini-metal-test", "11111111-1111-4111-8111-111111111111", 256 * mib
    ledger = SharedResourceLedger(tmp_path / "quota.sqlite", session=session)
    ledger.register_owner(owner, 1024 * mib, 1024 * mib)
    with ledger._transaction() as db:
        db.execute("CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER,maximum INTEGER,minimum INTEGER,demand INTEGER,mode TEXT,epoch INTEGER,pid INTEGER,session TEXT)")
        db.execute("CREATE TABLE active_runtime_devices(owner TEXT,device_id TEXT,execution_device TEXT,memory_group_id TEXT,ceiling INTEGER,shared_with_ram INTEGER,epoch INTEGER,pid INTEGER,session TEXT,selection_sha256 TEXT,PRIMARY KEY(owner,device_id))")
        db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)",
                   (owner, 1024 * mib, 1024 * mib, 0, 1, "manual", 1, os.getpid(), session))
        db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)",
                   (owner, "mps:0", "mps", "ram:system", ceiling, 1, 1, os.getpid(), session, "b" * 64))
    row = {"id": "mps:0", "executionDevice": "mps", "memoryGroupId": "ram:system", "backend": "mps",
           "unifiedMemory": True, "recommendedLimitBytes": torch.mps.recommended_max_memory()}
    selected_limit = ceiling

    def select_limit(value):
        nonlocal selected_limit
        with ledger._transaction() as db:
            db.execute("UPDATE active_runtime_devices SET ceiling=?", (value,))
        selected_limit = value

    def budget(*args, **kwargs):
        used = torch.mps.driver_allocated_memory()
        return {"deviceId": row["id"], "executionDevice": "mps", "memoryGroupId": "ram:system", "backend": "mps",
                "allocatedBytes": used, "enabled": True, "sharedWithRam": True, "capacityMeasured": True,
                "tensorStorageSupported": True, "nativeComputeSupported": True,
                "ceilingBytes": selected_limit, "remainingBytes": max(0, selected_limit - used)}

    def entry(*args, **kwargs):
        reading = budget()
        return ({**row, "allocatedBytes": torch.mps.current_allocated_memory(), "reservedBytes": reading["allocatedBytes"],
                 "availableBytes": reading["remainingBytes"]}, reading)

    def reserve(amount, purpose, **kwargs):
        return ledger.reserve(owner, "ram", amount, observed_ram_bytes=0, ram_budget_bytes=1024 * mib, verified=True)

    def restore(*args, **kwargs):
        torch.mps.set_per_process_memory_fraction(budget()["ceilingBytes"] / row["recommendedLimitBytes"])

    policy = SimpleNamespace(shared_ledger=ledger, shared_resource_owner_id=owner, reserve_ram=reserve,
        require_device=lambda *_: budget(), status=lambda **_: {"ramAdmissionVerified": True,
            "ownerRamHeadroomBytes": 512 * mib, "availableSafeRamBytes": 512 * mib},
        device_resources=SimpleNamespace(torch=torch, _entry=entry, device_budget=budget, apply_allocator_limit=restore))
    runner = _GpuRunner(policy, row)
    try:
        yield runner, ledger, select_limit
    finally:
        try:
            runner.close()
        finally:
            torch.mps.set_per_process_memory_fraction(1.0)


def test_real_metal_projection_keeps_exact_lease_through_fence(selected_metal):
    from omni_core.mini_metal_packed_runtime import qualify_mini_metal_projection
    runner, ledger, select_limit = selected_metal
    layout = MiniLayout(3, 2, (1,))
    path = MiniPath((1.0, .5, -1.0), (1.0, 1.0), (1.0,), (1, 1, 1), (1, -1))
    projection = PackedMiniProjection(layout, pack_payload(layout, [path]))
    activity = torch.tensor([[2., 1.], [0., -0.], [1., 2. ** -70]], dtype=torch.float64)
    with acceleration_scope(False):
        assert qualify_mini_metal_projection(runner, projection, activity) is None
    with ledger._transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM native_device_module_tracking").fetchone() == (0,)
    select_limit(32 << 20)
    assert qualify_mini_metal_projection(runner, projection, activity) is None
    with ledger._transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM native_device_module_tracking").fetchone() == (0,)
    select_limit(256 << 20)
    result = qualify_mini_metal_projection(runner, projection, activity)
    assert result.bitwise_equal and result.device_tensor_bytes > len(projection.payload)
    assert not runner.pending and not runner._native_kernel_qualified
    with ledger._transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM ultra_device_leases").fetchone() == (0,)
        assert db.execute("SELECT COUNT(*) FROM native_device_module_tracking").fetchone() == (1,)
        assert db.execute("SELECT bytes FROM ultra_device_samples").fetchone()[0] > 0
    # Existing driver-resident code should be reusable when current room
    # admits the buffers, but no longer admits another 64 MiB cold module.
    select_limit(torch.mps.driver_allocated_memory() + (16 << 20))
    assert qualify_mini_metal_projection(runner, projection, activity) == result
    assert not runner.pending
    baseline = torch.mps.current_allocated_memory()

    def stop_after_buffers_are_staged():
        return torch.mps.current_allocated_memory() > baseline

    with pytest.raises(InterruptedError):
        qualify_mini_metal_projection(runner, projection, activity, cancelled=stop_after_buffers_are_staged)
    assert not runner.pending and torch.mps.current_allocated_memory() == baseline
    with ledger._transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM ultra_device_leases").fetchone() == (0,)


def test_whole_decode_candidate_can_use_raw_metal_bits_without_inline_cpu_projection(selected_metal, monkeypatch):
    from omni_core import mini_metal_packed_runtime as runtime

    project = getattr(runtime, "_project_mini_metal_tile", None)
    assert callable(project), "no owned raw Metal tile for a measured decoder trial"
    runner, ledger, _ = selected_metal
    layout = MiniLayout(3, 2, (1,))
    projection = PackedMiniProjection(layout, pack_payload(layout, [MiniPath(
        (1.0, .5, -1.0), (1.0, 1.0), (1.0,), (1, 1, 1), (1, -1))]))
    activity = torch.tensor([[2., 1.], [1.5, -1.]], dtype=torch.float64)
    expected = struct.pack("<6d", 1., .5, -1., 2.5, 1.25, -2.5)

    def serial_would_hide_gpu_cost(*args):
        pytest.fail("timed candidate ran the serial reference inside its measurement")

    monkeypatch.setattr(PackedMiniProjection, "forward", serial_would_hide_gpu_cost)
    with acceleration_scope(False):
        assert project(runner, projection, activity) is None
    output = project(runner, projection, activity)
    assert output.device.type == "cpu" and output.dtype == torch.float64
    assert output.numpy().tobytes() == expected
    with ledger._transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM ultra_device_leases").fetchone() == (0,)


def test_real_metal_reuses_one_bounded_allocation_for_different_tiles(selected_metal):
    from omni_core import mini_metal_packed_runtime as runtime

    execute = getattr(runtime, "_with_mini_metal_tiles", None)
    assert callable(execute), "the decoder cannot hold one Metal window across multiple tiles"
    runner, ledger, _ = selected_metal
    first, second = MiniLayout(3, 2, (1,)), MiniLayout(2, 3, (1, 1))
    p = PackedMiniProjection(first, pack_payload(first, [MiniPath(
        (1., .5, -1.), (1., 1.), (1.,), (1, 1, 1), (1, -1))]))
    s = PackedMiniProjection(second, pack_payload(second, [
        MiniPath((1., 1.), (1., 1., 1.), (1.,), (1, -1), (1, 1, 1)),
        MiniPath((.5, .5), (1., 1., 1.), (1.,), (1, 1), (1, -1, -1)),
    ]))
    row = torch.tensor([[2., 1.], [1.5, -1.]], dtype=torch.float64)
    other = torch.tensor([[1., 2., 3.]], dtype=torch.float64)
    escaped = []

    def pending():
        with ledger._transaction() as db:
            return db.execute("SELECT token,bytes FROM ultra_device_leases WHERE state='pending'").fetchall()

    def compare(tile):
        token, = pending()
        live = torch.mps.current_allocated_memory()
        assert live > 0
        a = tile.project(p, row)
        b = tile.project(s, other)
        assert pending() == [token] and torch.mps.current_allocated_memory() == live
        escaped.append(tile)
        return a, b

    with acceleration_scope(False):
        assert execute(runner, ((first, 2), (second, 1)), lambda _: pytest.fail("Off opened the Metal arena")) is None
    before = torch.mps.current_allocated_memory()
    a, b = execute(runner, ((first, 2), (second, 1)), compare)
    assert a.numpy().tobytes() == struct.pack("<6d", 1., .5, -1., 2.5, 1.25, -2.5)
    assert b.numpy().tobytes() == struct.pack("<2d", 4., -8.)
    with pytest.raises(runtime.NativeModuleResidencyUnavailable):
        escaped.pop().project(p, row)
    assert pending() == [] and not runner.pending and torch.mps.current_allocated_memory() == before
    stopped = False

    def stop_between_tiles(tile):
        nonlocal stopped
        assert tile.project(p, row).numpy().tobytes() == a.numpy().tobytes()
        stopped = True
        return tile.project(s, other)

    with pytest.raises(InterruptedError):
        execute(runner, ((first, 2), (second, 1)), stop_between_tiles, cancelled=lambda: stopped)
    assert pending() == [] and not runner.pending and torch.mps.current_allocated_memory() == before
