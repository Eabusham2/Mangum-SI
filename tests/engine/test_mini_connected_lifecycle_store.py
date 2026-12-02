"""F9 live regional settling state in the selected cohort; no brain is built."""
from contextlib import closing
from dataclasses import replace
import json
import struct

import pytest
import torch

from omni_core.memory_lifecycle import OrganicMemoryLifecycle
from omni_core.mini_connected_application_state import (
    _open_application_stores, _open_mini_connected_genesis_stores, save_application_state,
)
from omni_core.mini_connected_merge_working import _working_image
from omni_core.offload import MIB, ResourcePolicy


@pytest.fixture
def codec():
    try:
        from omni_core import mini_connected_lifecycle_store
    except ImportError as error:
        pytest.fail(f"the regional lifecycle codec is not available: {error}")
    return mini_connected_lifecycle_store


@pytest.fixture
def working(tmp_path):
    engine = tmp_path / "regional-lifecycle" / "engine"
    scratch = engine / ".mini-assembly-fixture"
    scratch.mkdir(parents=True)
    policy = ResourcePolicy(tmp_path, shared_resource_owner_id=engine.parent.name, shared_storage_pool_bytes=64 * MIB,
        hardware_tier="micro", execution_device="cpu", include_accelerator_memory=False)
    return engine, scratch, policy


def _life(cycle, floats, *, source="conversation"):
    life = OrganicMemoryLifecycle(cycle=cycle, settled_experiences=cycle - 1, settled_rest_cycles=1,
        expired_afterimages=2, reinforcement_events=3, last_settled_at="2026-11-27T15:00:01Z", last_source=source)
    life._admit_afterimage(torch.tensor(floats, dtype=torch.float32), assembly_id="a" * 24, source=source,
        strength=0.25, salience=0.75, novelty=0.42, prediction_error=0.65, rehearsals=2,
        scores={"retention": 0.25, "activity": 0.3, "plasticity": 0.45, "reinforcement": 0.1, "unfinished": 0.51},
        signals={"activation": 0.15, "decayPressure": 0.4})
    life.afterimage_items[0]["id"] = "b" * 32  # The same local identity is allowed in different leaves.
    life.afterimage_items[0].update(introducedCycle=cycle - 4, lastActiveCycle=cycle - 2, ageCycles=4, inactiveCycles=2)
    life.active_focus = [{"assemblyId": "a" * 24, "activation": 0.7, "currentlyFiring": True},
                        {"assemblyId": "c" * 24, "activation": 0.2, "currentlyFiring": False}]
    return life


def _read(codec, stores, scopes):
    working = stores.paged_working_memory
    with closing(working._connect()) as db:
        return codec.read_regional_lifecycles(db, scopes, policy=working.policy,
            extent=working.path.stat().st_size)


def test_selected_f9_working_cohort_reopens_exact_owner_local_f32_and_stock_state(working, codec):
    engine, scratch, policy = working
    a, b = codec.LifecycleScope("leaf-a", "a" * 64, 2), codec.LifecycleScope("leaf-b", "b" * 64, 3)
    c = codec.LifecycleScope("leaf-c", "c" * 64, 1)
    d = codec.LifecycleScope("leaf-d", "d" * 64, 1)
    original = {a: _life(5, (-0.0, 0.125)), b: _life(13, (0.0, -2.0, 2 ** -149), source="live-observation"),
        c: OrganicMemoryLifecycle(cycle=6, settled_rest_cycles=6)}
    with _open_mini_connected_genesis_stores(engine.parent, scratch / "before", policy) as stores:
        cold_page = stores.paged_working_memory.append(torch.ones(5), {"assemblyId": ""})
        codec.write_regional_lifecycles(stores.paged_working_memory, original)
        selected = save_application_state(engine, stores, policy, None)
    selected_path = engine / selected["working"]["path"]
    source_bytes = selected_path.read_bytes()
    assert b"b" * 32 in source_bytes  # The fixture's original local episode identity.
    with _working_image(engine, engine.parent.name, selected["working"], policy, None) as db:
        restored = codec.read_regional_lifecycles(db, (d, b, c, a), policy=policy, extent=selected["working"]["bytes"])
        assert db.execute("SELECT page_id FROM working_pages").fetchone() == (cold_page,)
    assert set(restored) == {a, b, c}
    assert {scope: life.metadata() for scope, life in restored.items()} == {scope: life.metadata() for scope, life in original.items()}
    assert restored[a].afterimage_vectors[0].numpy().tobytes() == struct.pack("<2f", -0.0, 0.125)
    assert restored[b].afterimage_vectors[0].numpy().tobytes() == struct.pack("<3f", 0.0, -2.0, 2 ** -149)
    assert restored[c].afterimage_vectors == []

    with _open_application_stores(engine, scratch / "retire", policy, selected) as stores:
        codec.write_regional_lifecycles(stores.paged_working_memory, {})
        assert stores.paged_working_memory.count() == 1
        retired = save_application_state(engine, stores, policy, None)
    with _working_image(engine, engine.parent.name, retired["working"], policy, None) as db:
        assert codec.read_regional_lifecycles(db, (a, b, c), policy=policy, extent=retired["working"]["bytes"]) == {}
    assert b"b" * 32 not in (engine / retired["working"]["path"]).read_bytes()
    assert selected_path.read_bytes() == source_bytes


@pytest.mark.parametrize("change", ["payload", "owner", "root", "width", "row-count", "oversized", "unrecognized-schema"])
def test_regional_lifecycle_read_rejects_tampered_rows_or_scope(working, codec, change):
    engine, scratch, policy = working
    a = codec.LifecycleScope("leaf-a", "a" * 64, 2)
    with _open_mini_connected_genesis_stores(engine.parent, scratch / "original", policy) as stores:
        store = stores.paged_working_memory
        codec.write_regional_lifecycles(store, {a: _life(5, (0.0, 0.125))})
        with closing(store._connect()) as db:
            if change == "payload":
                db.execute(f"UPDATE {codec.TABLE} SET payload=? WHERE slot=1", (struct.pack("<2f", -0.0, 0.125),))
            elif change == "owner":
                a = replace(a, source_id="unselected-leaf")
            elif change == "root":
                a = replace(a, root_sha256="f" * 64)
            elif change == "width":
                a = replace(a, width=3)
            elif change == "row-count":
                db.execute(f"DELETE FROM {codec.TABLE} WHERE slot=1")
            elif change == "oversized":
                db.execute(f"UPDATE {codec.TABLE} SET metadata_json=zeroblob(65536) WHERE slot=1")
            else:
                db.execute(f"CREATE INDEX extra_lifecycle_index ON {codec.TABLE}(width)")
        with pytest.raises(ValueError, match="regional lifecycle"):
            _read(codec, stores, (a,))


def test_regional_lifecycle_requires_bounded_blob_storage_for_canonical_metadata(working, codec):
    engine, scratch, policy = working
    a = codec.LifecycleScope("leaf-a", "a" * 64, 2)
    with _open_mini_connected_genesis_stores(engine.parent, scratch / "original", policy) as stores:
        store = stores.paged_working_memory
        codec.write_regional_lifecycles(store, {a: _life(5, (0.0, 0.125))})
        with closing(store._connect()) as db:
            db.execute(f"UPDATE {codec.TABLE} SET metadata_json=CAST(metadata_json AS TEXT) WHERE slot=0")
        with pytest.raises(ValueError, match="bounded selected extent"):
            _read(codec, stores, (a,))


def test_regional_lifecycle_does_not_treat_a_sealed_future_version_as_stock(working, codec):
    engine, scratch, policy = working
    a = codec.LifecycleScope("leaf-a", "a" * 64, 2)
    with _open_mini_connected_genesis_stores(engine.parent, scratch / "original", policy) as stores:
        store = stores.paged_working_memory
        codec.write_regional_lifecycles(store, {a: _life(5, (0.0, 0.125))})
        with closing(store._connect()) as db:
            wire, = db.execute(f"SELECT metadata_json FROM {codec.TABLE} WHERE slot=0").fetchone()
            header = json.loads(wire)
            header["version"] = 2
            future = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("ascii")
            db.execute(f"UPDATE {codec.TABLE} SET metadata_json=?, sha256=? WHERE slot=0",
                (future, codec._seal(a, 0, future, b"")))
        with pytest.raises(ValueError, match="unsupported stock format or version"):
            _read(codec, stores, (a,))


def test_regional_lifecycle_cancels_a_read_without_ending_the_callers_snapshot(working, codec):
    engine, scratch, policy = working
    a = codec.LifecycleScope("leaf-a", "a" * 64, 2)
    with _open_mini_connected_genesis_stores(engine.parent, scratch / "original", policy) as stores:
        store = stores.paged_working_memory
        codec.write_regional_lifecycles(store, {a: _life(5, (0.0, 0.125))})
        with closing(store._connect()) as db:
            db.execute("BEGIN")
            polls = iter([False, False, True])
            with pytest.raises(InterruptedError):
                codec.read_regional_lifecycles(db, (a,), policy=policy, extent=store.path.stat().st_size,
                    cancelled=lambda: next(polls))
            assert db.in_transaction
            assert codec.read_regional_lifecycles(db, (a,), policy=policy, extent=store.path.stat().st_size)[a].cycle == 5
            db.execute("ROLLBACK")


def test_regional_lifecycle_rejects_individually_sealed_row_from_an_older_state(working, codec):
    engine, scratch, policy = working
    a = codec.LifecycleScope("leaf-a", "a" * 64, 2)
    with _open_mini_connected_genesis_stores(engine.parent, scratch / "original", policy) as stores:
        store = stores.paged_working_memory
        codec.write_regional_lifecycles(store, {a: _life(5, (0.0, 0.125))})
        with closing(store._connect()) as db:
            previous = db.execute(f"SELECT * FROM {codec.TABLE} WHERE slot=1").fetchone()
        codec.write_regional_lifecycles(store, {a: _life(5, (-0.0, 0.125))})
        with closing(store._connect()) as db:
            db.execute(f"INSERT OR REPLACE INTO {codec.TABLE} VALUES(?,?,?,?,?,?,?)", previous)
        with pytest.raises(ValueError, match="regional lifecycle.*checksum"):
            _read(codec, stores, (a,))


@pytest.mark.parametrize("failure", ["cancelled", "non-f32", "nan", "raw-metadata", "wrong-local-id"])
def test_regional_lifecycle_replace_rolls_back_without_publishing_partial_state(working, codec, failure):
    engine, scratch, policy = working
    a = codec.LifecycleScope("leaf-a", "a" * 64, 2)
    b = codec.LifecycleScope("leaf-b", "b" * 64, 2)
    prior = _life(5, (0.5, -0.0))
    replacement = _life(9, (1.0, 2.0))
    denied = _life(11, (2.0, -2.0))
    polls = 0

    def cancel():
        nonlocal polls
        polls += 1
        return polls == 12

    if failure == "non-f32":
        denied.afterimage_vectors[0] = denied.afterimage_vectors[0].half()
    elif failure == "nan":
        denied.afterimage_vectors[0][0] = float("nan")
    elif failure == "raw-metadata":
        denied.afterimage_items[0]["signals"]["rawText"] = "this sentence must never reach a lifecycle store"
    elif failure == "wrong-local-id":
        denied.active_focus[0]["assemblyId"] = "mini-region-1/" + "a" * 24
    with _open_mini_connected_genesis_stores(engine.parent, scratch / "original", policy) as stores:
        store = stores.paged_working_memory
        codec.write_regional_lifecycles(store, {a: prior})
        with pytest.raises(InterruptedError if failure == "cancelled" else ValueError):
            codec.write_regional_lifecycles(store, {a: replacement, b: denied},
                cancelled=cancel if failure == "cancelled" else None)
        restored = _read(codec, stores, (a, b))
        assert set(restored) == {a}
        assert restored[a].cycle == 5
        assert restored[a].afterimage_vectors[0].numpy().tobytes() == struct.pack("<2f", 0.5, -0.0)
