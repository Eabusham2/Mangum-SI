from types import SimpleNamespace
import hashlib
import sqlite3

import pytest
import torch

from omni_core.mini_connected_metal_acceleration import _DeviceProjection, _routing_forward
from omni_core.mini_littlebit import MiniLayout, MiniPath, pack_payload
from omni_core.mini_littlebit_ops import PackedMiniProjection


class _Layer:
    training = False

    def __init__(self, layout):
        self._pager = SimpleNamespace(_closed=False)
        self.owner = SimpleNamespace(layout=layout, _publication=SimpleNamespace(revision=3),
                                     _active_update=None, _poisoned=False)


class _FixtureProjection(_DeviceProjection):
    max_tiles = 8
    unrepresentable = OSError


def test_mini_projection_submits_only_the_selected_regions_tiles_and_keeps_exact_cpu_results():
    def projection(width):
        layout = MiniLayout(2, width, (1,))
        path = MiniPath((1., -.5), (.25,) * width, (.5,), (-1, 1), (1,) * width)
        return PackedMiniProjection(layout, pack_payload(layout, (path,)))

    first, second, bridge = (projection(size) for size in (3, 5, 7))
    leaves = tuple(_Layer(item.layout) for item in (first, second, bridge))
    source = SimpleNamespace(layers={layer: (layer.owner, layer.owner.layout, layer.owner._publication, layer._pager)
        for layer in leaves}, device_layer_ids=frozenset({id(leaves[1])}))
    seen_cpu, seen_device, geometries = [], [], []
    accepted = frozenset((id(layer), 2) for layer in leaves)

    def cpu(layout, payload, inputs):
        seen_cpu.append(layout.cols)
        return tuple(PackedMiniProjection(layout, payload).forward(row) for row in inputs)

    def device(packed, rows):
        seen_device.append(packed.layout.cols)
        assert rows.device.type == "cpu"  # No activity ownership transfer.
        return torch.tensor([packed.forward(row.tolist()) for row in rows], dtype=torch.float64)

    def window(geometry, route, cancelled):
        geometries.append(tuple((layout.cols, count) for layout, count in geometry))
        return route(SimpleNamespace(project=device))

    def forward():
        from omni_core.mini_linear_acceleration import _JOINED

        mode = _JOINED.get()
        return tuple(mode.project(layer, SimpleNamespace(revision=3, projection=packed, bias=None),
            torch.ones((2, packed.layout.cols))) for layer, packed in zip(leaves, (first, second, bridge), strict=True))

    result, observed = _routing_forward(source, SimpleNamespace(project=cpu), accepted, window, forward, None,
        projection=_FixtureProjection)
    expected = tuple((packed.forward([1.] * packed.layout.cols),) * 2 for packed in (first, second, bridge))
    assert tuple(tuple(tuple(row) for row in block) for block in result) == expected
    assert observed == (True, frozenset({(id(leaves[1]), 2)}), 1)
    assert geometries == [((5, 2),)]
    assert seen_device == [5] and seen_cpu == [3, 7]


def test_regional_device_grant_must_match_the_current_native_scope_and_selection():
    from omni_core import mini_projection_preferences as preferences

    reader = getattr(preferences, "mini_regional_projection_grant_matches", None)
    assert callable(reader), "the native grant selector does not check the original region scope"
    grant = {"owner": "one", "selection_sha256": "a" * 64, "device_id": "mps:0", "execution_device": "mps"}
    scope = ("mps:0", ("mini-region-1",))
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE mini_regional_projection_grants(owner TEXT,selection_sha256 TEXT,scope_sha256 TEXT)")
        db.execute("INSERT INTO mini_regional_projection_grants VALUES(?,?,?)", ("one", "a" * 64,
            hashlib.sha256(b'{"deviceId":"mps:0","regionIds":["mini-region-1"]}').hexdigest()))
        assert reader(SimpleNamespace(_mini_regional_projection=scope), db, grant)
        assert not reader(SimpleNamespace(_mini_regional_projection=("mps:0", ("mini-region-0",))), db, grant)
        assert not reader(SimpleNamespace(_mini_regional_projection=None), db, grant)
        assert not reader(SimpleNamespace(_mini_regional_projection=scope), db, {**grant, "selection_sha256": "b" * 64})
        assert not reader(SimpleNamespace(_mini_regional_projection=scope), db, {**grant, "device_id": "cuda:other"})
        assert reader(SimpleNamespace(_mini_regional_projection=None), db, {**grant, "selection_sha256": "b" * 64})


def test_regional_scope_cannot_treat_a_shared_decoder_leaf_as_exclusive():
    from omni_core.mini_connected_cpu_acceleration import _regional_projection_layers

    first, second, bridge = (object() for _ in range(3))
    region0 = SimpleNamespace(identity=SimpleNamespace(region_id="mini-region-0"), decoder=SimpleNamespace(modules=lambda: (first,)))
    region1 = SimpleNamespace(identity=SimpleNamespace(region_id="mini-region-1"), decoder=SimpleNamespace(modules=lambda: (second,)))
    decoder = SimpleNamespace(regions=(region0, region1))
    layers = {first: None, second: None, bridge: None}
    scope = ("mps:0", ("mini-region-0",))
    assert _regional_projection_layers(decoder, layers, scope) == {id(first)}
    region1.decoder.modules = lambda: (second, first)
    with pytest.raises(ValueError, match="shared"):
        _regional_projection_layers(decoder, layers, scope)


def test_multi_cuda_lease_authenticates_the_complete_cohort_and_never_downgrades_to_a_single_grant():
    from omni_core import mini_projection_preferences as preferences

    validate = getattr(preferences, "match_mini_regional_cuda_projection_cohort", None)
    assert callable(validate), "the worker cannot check a complete immutable CUDA cohort"
    first = "cuda:GPU-00112233-0123-4567-89ab-fedcba098765"
    second = "cuda:GPU-01234567-0123-4567-89ab-fedcba098765"
    native = ((first, ("mini-region-0",)), (second, ("mini-region-1",)))
    payer = SimpleNamespace(_mini_regional_cuda_projection_cohort=native, shared_resource_owner_id="cohort")
    def grant(device, ordinal, signature):
        return {"owner": "cohort", "device_id": device, "execution_device": f"cuda:{ordinal}", "memory_group_id": device,
                "ceiling": 32 << 20, "shared_with_ram": 0, "epoch": 7, "pid": 1024, "session": "main",
                "selection_sha256": signature * 64}
    a, b = grant(first, 0, "a"), grant(second, 1, "b")
    digest = lambda raw: hashlib.sha256(raw.encode()).hexdigest()
    a_scope = '{"deviceId":"' + first + '","regionIds":["mini-region-0"]}'
    b_scope = '{"deviceId":"' + second + '","regionIds":["mini-region-1"]}'
    whole = digest(f"[{a_scope},{b_scope}]")
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
          CREATE TABLE active_runtime_ram(owner TEXT,epoch INTEGER,pid INTEGER,session TEXT);
          CREATE TABLE active_runtime_devices(owner TEXT,device_id TEXT,execution_device TEXT,memory_group_id TEXT,
              ceiling INTEGER,shared_with_ram INTEGER,epoch INTEGER,pid INTEGER,session TEXT,selection_sha256 TEXT);
        """)
        db.execute("CREATE TABLE mini_regional_cuda_projection_cohorts(owner TEXT,selection_sha256 TEXT,cohort_sha256 TEXT,scope_sha256 TEXT)")
        db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?)", ("cohort", 7, 1024, "main"))
        db.executemany("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)", [tuple(b.values()), tuple(a.values())])
        db.executemany("INSERT INTO mini_regional_cuda_projection_cohorts VALUES(?,?,?,?)", [
            ("cohort", "a" * 64, whole, digest(a_scope)), ("cohort", "b" * 64, whole, digest(b_scope))])
        assert validate(payer, db) == (a, b)
        db.execute("UPDATE active_runtime_devices SET epoch=8 WHERE device_id=?", (first,))
        assert validate(payer, db) is None
        db.execute("UPDATE active_runtime_devices SET epoch=7 WHERE device_id=?", (first,))
        db.execute("UPDATE active_runtime_devices SET execution_device='cuda:0' WHERE device_id=?", (second,))
        assert validate(payer, db) is None
        db.execute("UPDATE active_runtime_devices SET execution_device='cuda:1' WHERE device_id=?", (second,))
        db.commit()
        assert validate(payer, db) is None
        db.execute("BEGIN")
        assert validate(payer, db) == (a, b)
        assert not preferences.mini_regional_projection_grant_matches(SimpleNamespace(), db, a)
        db.execute("DELETE FROM mini_regional_cuda_projection_cohorts WHERE selection_sha256=?", ("b" * 64,))
        assert validate(payer, db) is None
        assert not preferences.mini_regional_projection_grant_matches(SimpleNamespace(), db, b)

        # Deleting both rows for one device still cannot narrow the seal of
        # the remaining grant. Main must explicitly issue the active subset.
        db.execute("INSERT INTO mini_regional_cuda_projection_cohorts VALUES(?,?,?,?)", ("cohort", "b" * 64, whole, digest(b_scope)))
        db.execute("DELETE FROM active_runtime_devices WHERE device_id=?", (first,))
        db.execute("DELETE FROM mini_regional_cuda_projection_cohorts WHERE selection_sha256=?", ("a" * 64,))
        assert validate(payer, db) is None
        singleton = digest(f"[{b_scope}]")
        db.execute("UPDATE mini_regional_cuda_projection_cohorts SET cohort_sha256=?", (singleton,))
        assert validate(payer, db) == (b,)
        assert not preferences.mini_regional_projection_grant_matches(SimpleNamespace(), db, b)
        assert not preferences.mini_regional_projection_grant_matches(payer, db, b)
        db.execute("UPDATE mini_regional_cuda_projection_cohorts SET scope_sha256=?", (digest(a_scope),))
        assert validate(payer, db) is None
        db.execute("UPDATE mini_regional_cuda_projection_cohorts SET scope_sha256=?", (digest(b_scope),))
        db.execute("INSERT INTO mini_regional_cuda_projection_cohorts VALUES(?,?,?,?)", ("cohort", "b" * 64, singleton, digest(b_scope)))
        assert validate(payer, db) is None
        db.execute("DELETE FROM mini_regional_cuda_projection_cohorts")
        db.execute("INSERT INTO mini_regional_cuda_projection_cohorts VALUES(?,?,?,?)", ("cohort", "b" * 64, singleton, digest(b_scope)))
        third = "cuda:GPU-02234567-0123-4567-89ab-fedcba098765"
        db.execute("UPDATE active_runtime_devices SET device_id=?,memory_group_id=?", (third, third))
        assert validate(payer, db) is None
        db.execute("UPDATE active_runtime_devices SET device_id=?,memory_group_id=?", (second, second))
        assert validate(payer, db) == (b,)

        # A larger saved cohort does not reintroduce its unrouted member.
        bigger = SimpleNamespace(_mini_regional_cuda_projection_cohort=(*native, (third, ("mini-region-2",))), shared_resource_owner_id="cohort")
        db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)", tuple(a.values()))
        db.execute("UPDATE mini_regional_cuda_projection_cohorts SET cohort_sha256=?", (whole,))
        db.execute("INSERT INTO mini_regional_cuda_projection_cohorts VALUES(?,?,?,?)", ("cohort", "a" * 64, whole, digest(a_scope)))
        assert validate(bigger, db) == (a, b)
