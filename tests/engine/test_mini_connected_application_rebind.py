from contextlib import closing
from hashlib import sha256
import json
from shutil import copytree
import sqlite3

import pytest
import torch

from omni_core.mini_connected_application import save_mini_connected_checkpoint
from omni_core.mini_connected_application_rebind import stage_mini_connected_application_rebind
from omni_core.mini_connected_application_state import _open_mini_connected_genesis_stores, save_application_state
from omni_core.mini_connected_links import construct_mini_connected_links
from omni_core.mini_connected_sources import stage_mini_connected_sources
from omni_core.offload import MIB, ResourcePolicy
from omni_core.persistence import atomic_write_json, read_json
from tests.engine.test_mini_connected_application import _pagers
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_unlearning_fence import fence_for


TARGET = "fresh-application-mini"


def _policy(directory):
    return ResourcePolicy(directory, shared_resource_owner_id=directory.name, shared_storage_pool_bytes=128 * MIB,
        hardware_tier="micro", execution_device="cpu", include_accelerator_memory=False)


def _seal(path):
    return sha256(path.read_bytes()).hexdigest()


def _tree(directory):
    return {path.relative_to(directory).as_posix(): _seal(path) for path in directory.rglob("*") if path.is_file()}


@pytest.fixture(scope="module")
def selected_cohort(tmp_path_factory, parents):
    scratch = tmp_path_factory.mktemp("rebind-selected-application")
    source = scratch / "old-application-mini"
    engine = source / "engine"
    engine.mkdir(parents=True)
    policy = _policy(source)
    stage = engine / "mini-connected-sources"
    descriptor = stage_mini_connected_sources(stage, source.name, tuple(row[0] for row in parents), policy=policy)
    weights, working = _pagers(scratch, "sealed-old-cohort", policy)
    assembly = engine / ".mini-assembly-old-app-fixture"
    assembly.mkdir()
    try:
        bank = construct_mini_connected_links(stage, descriptor, weights)
        with _open_mini_connected_genesis_stores(source, assembly / "application", policy) as stores:
            stores.conversation_ledger.append("message", [{"id": "old-source-message", "role": "human", "content": "actual original"}])
            stores.replay.append(torch.tensor([0.25, -1.0, 0.0]))
            stores.paged_working_memory.bind_activity_clock(lambda: 7.0, checkpoint_wall_at=300.0)
            page_id = stores.paged_working_memory.append(torch.tensor([-0.5, 0.0, 1.0]), {
                "assemblyId": "mini-region-0/" + parents[0][4], "source": "retained-local-page", "rehearsals": 3})
            root = save_mini_connected_checkpoint(source, descriptor, bank, application_stores=stores)
    finally:
        working.close()
        weights.close()
        assembly.rmdir()
    return source, root["applicationState"], page_id


def _new_owner_conversation(root):
    storage = root / "rebound-input" / TARGET
    engine = storage / "engine"
    assembly = engine / ".mini-assembly-rebound-app-fixture"
    assembly.mkdir(parents=True)
    payer = _policy(storage)
    with _open_mini_connected_genesis_stores(storage, assembly / "application", payer) as stores:
        stores.conversation_ledger.append("message", [{"id": "old-source-message", "role": "human", "content": "actual original"}])
        return engine / save_application_state(engine, stores, payer, None)["conversation"]["path"]


def _target(root):
    result = root / "fresh-target" / TARGET
    (result / "engine").mkdir(parents=True)
    return result


def _stage(source, destination, conversation, *, root_sha=None, conversation_sha=None, cancelled=None):
    return stage_mini_connected_application_rebind(source, destination, conversation,
        expected_root_sha256=_seal(source / "engine/brain.json") if root_sha is None else root_sha,
        expected_conversation_sha256=_seal(conversation) if conversation_sha is None else conversation_sha,
        policy=_policy(destination), cancelled=cancelled)


def test_stages_byte_exact_independent_replay_and_working_with_a_new_owner_sealed_conversation(selected_cohort, tmp_path):
    source, old, page = selected_cohort
    target = _target(tmp_path)
    new_conversation = _new_owner_conversation(tmp_path)
    prior, new_book_before = _tree(source), new_conversation.read_bytes()
    outcome = _stage(source, target, new_conversation)
    assert (outcome.source_brain_id, outcome.target_brain_id) == (source.name, target.name)
    assert outcome.source_root_sha256 == prior["engine/brain.json"]
    selected = outcome.application_state
    assert set(selected) == {"conversation", "replay", "working"}
    assert len({receipt["path"].split("/")[1] for receipt in selected.values()}) == 1
    for role in ("replay", "working"):
        candidate = target / "engine" / selected[role]["path"]
        original = source / "engine" / old[role]["path"]
        assert candidate.read_bytes() == original.read_bytes() and candidate.stat().st_ino != original.stat().st_ino
        assert selected[role]["sha256"] == old[role]["sha256"] and selected[role]["bytes"] == old[role]["bytes"]
    conv = target / "engine" / selected["conversation"]["path"]
    assert conv.read_bytes() == new_book_before and _seal(conv) == selected["conversation"]["sha256"]
    with closing(sqlite3.connect(conv.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        assert db.execute("SELECT value FROM meta WHERE key='brain_id'").fetchone() == (TARGET,)
    work = target / "engine" / selected["working"]["path"]
    with closing(sqlite3.connect(work.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        assert db.execute("SELECT page_id FROM working_pages").fetchone() == (page,)
        assert db.execute("SELECT activity_at,wall_at FROM working_activity_clock").fetchone() == (7.0, 300.0)
    assert set(_tree(target)) == {"engine/" + record["path"] for record in selected.values()}
    assert _tree(source) == prior and new_conversation.read_bytes() == new_book_before


@pytest.mark.parametrize("variant,match", [("owner-key", "owner-qualified"), ("schema", "schema")])
def test_refuses_owner_qualified_or_unknown_working_images_even_with_new_valid_root_receipts(selected_cohort, tmp_path, variant, match):
    original, old, _ = selected_cohort
    source = tmp_path / original.name
    copytree(original, source)
    root = source / "engine/brain.json"
    working = source / "engine" / old["working"]["path"]
    with closing(sqlite3.connect(working)) as db, db:
        if variant == "owner-key":
            (wire,) = db.execute("SELECT metadata_json FROM working_pages").fetchone()
            db.execute("UPDATE working_pages SET metadata_json=?", (json.dumps({**json.loads(wire), "brainId": source.name}),))
        else:
            db.execute("CREATE TABLE owner_custody(brain_id TEXT NOT NULL)")
    changed = read_json(root)
    changed["applicationState"]["working"].update(bytes=working.stat().st_size, sha256=_seal(working))
    atomic_write_json(root, changed)
    before, target = _tree(source), _target(tmp_path)
    with pytest.raises(ValueError, match=match):
        _stage(source, target, _new_owner_conversation(tmp_path))
    assert _tree(source) == before and not list((target / "engine").iterdir())


def test_refuses_stale_or_wrong_owner_input_and_retires_only_its_cancelled_cohort(selected_cohort, tmp_path):
    source, old, _ = selected_cohort
    target, new = _target(tmp_path), _new_owner_conversation(tmp_path)
    prior = _tree(source)
    with pytest.raises(ValueError, match="Root.*stale"):
        _stage(source, target, new, root_sha="0" * 64)
    with pytest.raises(ValueError, match="another owner"):
        _stage(source, target, source / "engine" / old["conversation"]["path"])
    with pytest.raises(ValueError, match="checksum"):
        _stage(source, target, new, conversation_sha="0" * 64)
    assert not list((target / "engine").iterdir())
    parent = target / "engine/mini-connected-state"
    existing = parent / ("e" * 32)
    existing.mkdir(parents=True)
    before = _tree(target)
    with pytest.raises(InterruptedError):
        _stage(source, target, new, cancelled=lambda: any(parent.glob("*/*.sqlite3")))
    assert set(parent.iterdir()) == {existing}
    assert _tree(target) == before and _tree(source) == prior


@pytest.mark.parametrize("owner_side", ["old", "new"])
def test_refuses_to_clone_under_an_installation_private_source_fence(selected_cohort, tmp_path, monkeypatch, owner_side):
    source, _, _ = selected_cohort
    target, new = _target(tmp_path), _new_owner_conversation(tmp_path)
    before = _tree(source)
    fences = tmp_path / "installation-policy"
    fences.mkdir()
    owner = source.name if owner_side == "old" else target.name
    atomic_write_json(fences / (owner + ".json"), fence_for(owner))
    monkeypatch.setenv("OMNI_UNLEARNING_SOURCE_FENCE_ROOT", str(fences))
    with pytest.raises(ValueError, match="source exclusion"):
        _stage(source, target, new)
    assert not list((target / "engine").iterdir()) and _tree(source) == before
