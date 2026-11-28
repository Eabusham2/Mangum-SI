"""A small real Metal bridge check: no decoder, Torch GPU, or saved brain."""
import ctypes as c
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def metal_driver(tmp_path_factory):
    if sys.platform != "darwin" or not shutil.which("clang++"):
        pytest.skip("the direct Metal bridge uses Apple's SDK")
    kernels = Path(__file__).resolve().parents[2] / "engine/omni_core/kernels"
    host = kernels / "mini_littlebit_metal_host.mm"
    assert host.is_file(), "the direct Metal host is missing"
    dylib = tmp_path_factory.mktemp("direct-metal") / "mini-metal.dylib"
    subprocess.run(["clang++", "-std=c++17", "-fobjc-arc", "-dynamiclib", str(host), "-framework", "Foundation",
                    "-framework", "Metal", "-o", str(dylib)], check=True, timeout=15)
    return c.CDLL(str(dylib)), (kernels / "mini_littlebit_metal_fp64.metal").read_bytes()


def test_direct_metal_uses_actual_device_and_returns_cpu_binary64_bits(metal_driver):
    library, shader = metal_driver
    u, p = c.c_uint64, c.c_void_p
    library.omni_mini_metal_abi_v1.argtypes = []
    assert library.omni_mini_metal_abi_v1() == 1
    read = library.omni_mini_metal_observe_v1
    read.argtypes = [u, c.POINTER(u)]
    reading = (u * 4)()
    if read(0, reading) != 0:
        pytest.skip("this host has no live Mac2 Metal GPU")
    registry, recommended, used, _unified = reading
    assert registry and recommended > used
    assert read(registry ^ 1, reading) != 0
    create = library.omni_mini_metal_create_v1
    create.argtypes, create.restype = [u, p, u, u], p
    destroy = library.omni_mini_metal_destroy_v1
    destroy.argtypes, destroy.restype = [p], None
    allocate = library.omni_mini_metal_arena_v1
    allocate.argtypes, allocate.restype = [p, c.POINTER(c.c_uint32), u], p
    free = library.omni_mini_metal_free_arena_v1
    free.argtypes, free.restype = [p], None
    project = library.omni_mini_metal_project_v1
    project.argtypes = [p, c.POINTER(c.c_uint32), p, p, p]
    assert not create(registry, shader, len(shader), used), "JIT cannot use an exhausted envelope"
    program = create(registry, shader, len(shader), recommended)
    assert program, "the driver refused the canonical integer binary64 shader"
    try:
        assert read(registry, reading) == 0
        counts = (c.c_uint32 * 7)(8, 12, 2, 2, 1, 2, 1)
        assert not allocate(program, counts, reading[2])
        arena = allocate(program, counts, recommended)
        assert arena
        try:
            # m=2, n=2, rank=1; [1, -.5] * (3 - 1), in raw binary64.
            geometry = (c.c_uint32 * 5)(2, 2, 1, 1, 1)
            packed = bytes.fromhex("003c00b8003c003c003c0301")
            activity = (u * 2)(0x4008000000000000, 0x3ff0000000000000)
            output = (u * 2)(0, 0)
            assert project(arena, geometry, packed, activity, output) == 0
            assert list(output) == [0x4000000000000000, 0xbff0000000000000]
            geometry[0] = 3
            assert project(arena, geometry, packed, activity, output) != 0
            assert list(output) == [0x4000000000000000, 0xbff0000000000000]
        finally:
            free(arena)
    finally:
        destroy(program)


def test_direct_metal_keeps_the_pending_device_lease_through_private_tiles(metal_driver, tmp_path, monkeypatch):
    import torch

    from omni_core import mini_metal_direct as direct, mini_metal_packed_runtime as runtime
    from omni_core.acceleration import acceleration_scope
    from omni_core.cooperative_projection import _GpuRunner
    from omni_core.mini_littlebit import MiniLayout, MiniPath, pack_payload
    from omni_core.mini_littlebit_ops import PackedMiniProjection
    from omni_core.shared_resource_ledger import SharedResourceLedger

    library, shader = metal_driver
    driver = direct._Driver(library, hashlib.sha256(shader).hexdigest())
    reading = driver.observe()
    if reading is None:
        pytest.skip("this host has no live Mac2 Metal GPU")
    monkeypatch.setattr(direct, "_installed_driver", lambda: driver)
    monkeypatch.setattr(direct, "intel_metal_host", lambda: True)
    monkeypatch.setattr(runtime, "intel_metal_host", lambda: True)
    for name in ("synchronize", "set_per_process_memory_fraction", "empty_cache"):
        monkeypatch.setattr(torch.mps, name, lambda *_: pytest.fail("direct Metal used Torch MPS"))

    mib, session, owner = 1 << 20, "11111111-1111-4111-8111-111111111111", "mini-direct"
    shared = reading["unifiedMemory"]
    group = "ram:system" if shared else "mps:0"
    identifier = reading["id"]
    ledger = SharedResourceLedger(tmp_path / "quota.sqlite", session=session)
    ledger.register_owner(owner, 1024 * mib, 1024 * mib)
    with ledger._transaction() as db:
        db.execute("CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER,maximum INTEGER,minimum INTEGER,demand INTEGER,mode TEXT,epoch INTEGER,pid INTEGER,session TEXT)")
        db.execute("CREATE TABLE active_runtime_devices(owner TEXT,device_id TEXT,execution_device TEXT,memory_group_id TEXT,ceiling INTEGER,shared_with_ram INTEGER,epoch INTEGER,pid INTEGER,session TEXT,selection_sha256 TEXT,PRIMARY KEY(owner,device_id))")
        db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)",
                   (owner, 1024 * mib, 1024 * mib, 0, 1, "manual", 1, os.getpid(), session))
        db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)",
                   (owner, identifier, "mps", group, 256 * mib, int(shared), 1, os.getpid(), session, "b" * 64))
    grant = ledger.device_grant(owner, "mps")
    manager = direct.DirectMiniMetalResources(grant)
    host = {"ramAdmissionVerified": True, "ownerRamHeadroomBytes": 512 * mib, "availableSafeRamBytes": 512 * mib,
            "systemRamBudgetBytes": 1024 * mib, "admissionResidentMemoryBytes": 0}
    policy = SimpleNamespace(shared_ledger=ledger, shared_resource_owner_id=owner, device_resources=manager,
        status=lambda **_: host, require_device=lambda device, *_: manager.device_budget(device, host),
        reserve_ram=lambda amount, *_args, **_kwargs: ledger.reserve(owner, "ram", amount, observed_ram_bytes=0,
            ram_budget_bytes=1024 * mib, verified=True))
    runner = _GpuRunner(policy, {"id": identifier, "memoryGroupId": group, "executionDevice": "mps",
        "backend": "mps", "unifiedMemory": shared}, direct_mini_metal=manager)
    layout = MiniLayout(2, 2, (1,))
    projection = PackedMiniProjection(layout, pack_payload(layout, [MiniPath((1., -.5), (1., 1.), (1.,), (1, 1), (1, -1))]))
    input = torch.tensor([[3., 1.]], dtype=torch.float64)

    def body(arena):
        with ledger._transaction() as db:
            assert db.execute("SELECT state,device_id FROM ultra_device_leases").fetchall() == [("pending", identifier)]
        first = arena.project(projection, input)
        second = arena.project(projection, input * -1)
        return first.tolist(), second.tolist()

    try:
        with acceleration_scope(False):
            assert runtime._with_mini_metal_tiles(runner, ((layout, 1),), body, expected_grant=grant) is None
        assert runtime._with_mini_metal_tiles(runner, ((layout, 1),), body, expected_grant=grant) == ([[2., -1.]], [[-2., 1.]])
        assert not runner.pending
        with ledger._transaction() as db:
            assert db.execute("SELECT COUNT(*) FROM ultra_device_leases").fetchone() == (0,)
            assert db.execute("SELECT memory_group_id FROM native_device_module_tracking").fetchall() == [(group,)]
    finally:
        runner.close()
