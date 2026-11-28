from contextlib import closing
from hashlib import sha256
import json
from shutil import copyfile, copytree
import sqlite3

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.conversation_ledger import NeuralConversationLedger
from omni_core.mini_connected_application import open_mini_connected_checkpoint, save_mini_connected_checkpoint
from omni_core.mini_connected_application_rebind import stage_mini_connected_application_rebind
from omni_core.mini_connected_application_state import (
    _completed_turn_trace_id, _open_mini_connected_genesis_stores, mini_connected_completed_turn_trace,
    open_mini_connected_application_stores,
)
from omni_core.mini_connected_conversation import adopt_mini_connected_conversation
from omni_core.mini_connected_identity_rebind import rebind_mini_connected_descriptor_and_bank
from omni_core.mini_connected_replay_rekey import plan_mini_connected_replay_queue_rekey
from omni_core.native_audio_chat import observed_input_sha256
from omni_core.offload import MIB, ResourcePolicy
from omni_core.persistence import atomic_write_json
from tests.engine.test_mini_connected_application import _pagers
from tests.engine.test_mini_connected_completed_turn import _fixture_turn
from tests.engine.test_mini_connected_replay_rekey import FIRST, SECOND, _job, _load, _selected
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import Worker


@pytest.fixture(scope="module")
def conversation_archive(tmp_path_factory, parents):
    directory = tmp_path_factory.mktemp("mini-native-conversation-rekey")
    storage, policy, descriptor, _, _ = selected_minis.__wrapped__(directory, parents)
    engine = storage / "engine"
    weights, working = _pagers(directory, "real-first-selection", policy)
    try:
        with open_mini_connected_checkpoint(storage, weights, working, directory / "first-regions") as opened:
            (engine / "brain.json").rename(directory / "pre-genesis-root.json")
            scratch = engine / ".mini-assembly-first-rekey"
            scratch.mkdir()
            with _open_mini_connected_genesis_stores(storage, scratch / "application", policy) as stores:
                adopt_mini_connected_conversation(stores.conversation_ledger, descriptor, engine / "mini-connected-sources", payer=policy)
                save_mini_connected_checkpoint(storage, descriptor, opened.links, application_stores=stores)
    finally:
        working.close()
        weights.close()
    first = (engine / "brain.json").read_bytes()
    (engine / "mini-connected-origin.json").write_bytes(first)
    worker = Worker()
    try:
        brain = _load(worker, storage, policy, sha256(first).hexdigest())
        brain.config.online_learning = brain.config.best_work_enabled = False
        brain.config.online_steps = 3
        accepted, human, _ = brain._admit_connected_mini_text_input("hi", FIRST, defer_slow_learning=True)
        # Exercise a deterministic persisted reply via stock receipt and save
        # code. No sampled text or training success is inferred from it.
        receipt, _, assistant, trace = _fixture_turn(brain, FIRST, "hi")
        receipt.update(humanMessageId=human["id"], committedAt=human["created_at"])
        assistant["created_at"] = trace["created_at"] = human["created_at"]
        brain.messages.append(assistant)
        brain.traces.extend((trace, mini_connected_completed_turn_trace(storage.name, receipt, attention_epoch=0)))
        brain.counters["inference_count"] = 1
        brain.completed_chat_slow_learning = [accepted["slowJobId"], _job(storage.name, FIRST + ":self", observed_input_sha256(assistant))]
        brain.pending_chat_slow_learning = []
        brain._admit_connected_mini_text_input("there", SECOND, defer_slow_learning=True)
        rpc(worker, storage, "checkpoint", operationId="conversation-rekey-fixture")
        rpc(worker, storage, "unload")
    finally:
        worker.shutdown({}, None)
    return storage, policy, receipt


def _target(tmp_path, source, policy, root_hash):
    target = tmp_path / "new-connected-owner"
    copytree(source / "engine/mini-connected-sources/regions", target / "engine/mini-connected-sources/regions")
    link_plan = rebind_mini_connected_descriptor_and_bank(source, target, expected_root_sha256=root_hash, policy=policy)
    return target, link_plan


def _stock_logits(storage, tmp_path, label, policy):
    weights, working = _pagers(tmp_path, label, policy)
    try:
        with acceleration_scope(False), torch.no_grad(), \
                open_mini_connected_checkpoint(storage, weights, working, tmp_path / f"{label}-regions") as opened:
            return opened.decoder(torch.tensor([[3, 7, 19]]))["logits"].clone()
    finally:
        working.close()
        weights.close()


def test_rekeys_and_reopens_the_exact_native_conversation_checkpoint_without_replaying(conversation_archive, tmp_path):
    from omni_core.mini_connected_conversation_rekey import stage_mini_connected_rekey_conversation

    source, policy, receipt = conversation_archive
    root, original = _selected(source)
    before = (root.read_bytes(), original.read_bytes())
    old_root = json.loads(before[0])
    root_hash = sha256(before[0]).hexdigest()
    target, link_plan = _target(tmp_path, source, policy, root_hash)
    queue = plan_mini_connected_replay_queue_rekey(source, target.name, expected_root_sha256=root_hash, policy=policy)
    result = stage_mini_connected_rekey_conversation(source, target, expected_root_sha256=root_hash, policy=policy)
    assert result.target_brain_id == target.name and result.sha256 == sha256(result.path.read_bytes()).hexdigest()
    assert result.source_root_sha256 == root_hash and not (target / "engine/brain.json").exists()
    with closing(sqlite3.connect(original.as_uri() + "?immutable=1", uri=True)) as previous, \
            closing(sqlite3.connect(result.path.as_uri() + "?immutable=1", uri=True)) as db:
        ledger = NeuralConversationLedger.__new__(NeuralConversationLedger)
        ledger.connection, ledger.brain_id = db, target.name
        assert ledger.integrity()["headSequence"] == previous.execute("SELECT count(*) FROM entries").fetchone()[0]
        assert db.execute("SELECT value FROM meta WHERE key='brain_id'").fetchone() == (target.name,)
        completion = ledger.payload_by_id("trace", _completed_turn_trace_id(target.name, FIRST))
        assert completion["turnCompleted"] == receipt
        assert ledger.payload_by_id("trace", _completed_turn_trace_id(source.name, FIRST)) is None
        accepted_id = sha256((target.name + "\0" + SECOND + "\0accepted-input-v1").encode()).hexdigest()
        accepted = ledger.payload_by_id("trace", accepted_id)["inputAccepted"]
        raw_queue, = db.execute("SELECT payload FROM mini_connected_replay_queue").fetchone()
        assert raw_queue == queue.payload_json and accepted["slowJobId"] == json.loads(raw_queue)["pending"][0]["jobId"]
        controller = "SELECT max_seq_len,inference_count,tokens,activity,current_context FROM mini_connected_controller_state"
        assert db.execute(controller).fetchone() == previous.execute(controller).fetchone()
        assert db.execute("SELECT brain_id FROM mini_connected_controller_state").fetchone() == (target.name,)
        if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='mini_connected_conversation_sources'").fetchone():
            assert not db.execute("SELECT 1 FROM mini_connected_conversation_sources WHERE architecture_sha256<>?", (link_plan.architecture["sha256"],)).fetchone()
        assert db.execute("SELECT * FROM events ORDER BY sequence").fetchall() == previous.execute("SELECT * FROM events ORDER BY sequence").fetchall()
    application = stage_mini_connected_application_rebind(source, target, result.path,
        expected_root_sha256=root_hash, expected_conversation_sha256=result.sha256, policy=policy)
    for overlay in old_root.get("selectedRegions", []):
        for role in ("core", "activity"):
            name = overlay[role]["path"]
            output = target / "engine" / name
            output.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source / "engine" / name, output)
    # The test assembles a private Root to exercise the stock read path. The
    # component helpers do not publish it or grant a live Worker lease.
    rebound_root = {**old_root, "brain_id": target.name, "architectureSha256": link_plan.architecture["sha256"],
        "selectedLinkBank": link_plan.selected_link_bank, "applicationState": application.application_state}
    atomic_write_json(target / "engine/brain.json", rebound_root)
    target_policy = ResourcePolicy(target / "engine", hardware_tier="micro", shared_resource_owner_id=target.name,
        shared_storage_pool_bytes=64 * MIB, include_accelerator_memory=False, execution_device="cpu")
    source_pagers = _pagers(tmp_path, "original-rekey-check", policy)
    target_pagers = _pagers(tmp_path, "fresh-rekey-check", target_policy)
    try:
        tokens = torch.tensor([[3, 7, 19]])
        with acceleration_scope(False), torch.no_grad():
            with open_mini_connected_checkpoint(source, *source_pagers, tmp_path / "regional-original") as opened:
                expected = opened.decoder(tokens)["logits"].clone()
            with open_mini_connected_checkpoint(target, *target_pagers, tmp_path / "regional-rebound") as opened:
                assert torch.equal(opened.decoder(tokens)["logits"], expected)
        with open_mini_connected_application_stores(target, rebound_root, target / "engine/.private-application-read", target_policy) as stores:
            assert stores.selected_controller_state.row[0] == target.name
            assert stores.conversation_ledger.payload_by_id("trace", _completed_turn_trace_id(target.name, FIRST))["turnCompleted"] == receipt
    finally:
        for weights, working in (source_pagers, target_pagers):
            working.close()
            weights.close()
    assert (root.read_bytes(), original.read_bytes()) == before


def test_native_conversation_rekey_refuses_a_stale_root(conversation_archive, tmp_path):
    from omni_core.mini_connected_conversation_rekey import stage_mini_connected_rekey_conversation

    source, policy, _ = conversation_archive
    stamp = sha256((source / "engine/brain.json").read_bytes()).hexdigest()
    target, _ = _target(tmp_path, source, policy, stamp)
    before = set((target / "engine").iterdir())
    with pytest.raises(ValueError, match="stale"):
        stage_mini_connected_rekey_conversation(source, target, expected_root_sha256="f" * 64, policy=policy)
    assert set((target / "engine").iterdir()) == before
    already_published = target / "engine/brain.json"
    already_published.write_bytes(b"existing target selection")
    with pytest.raises(ValueError, match="private fresh owner"):
        stage_mini_connected_rekey_conversation(source, target, expected_root_sha256=stamp, policy=policy)
    assert set((target / "engine").iterdir()) == before | {already_published}
    assert already_published.read_bytes() == b"existing target selection"


def test_rebinds_a_complete_current_and_birth_pair_in_one_private_operation(conversation_archive, tmp_path):
    from omni_core.mini_connected_pair_rebind import stage_mini_connected_pair_rebind

    source, policy, receipt = conversation_archive
    origin = tmp_path / "original-scope" / source.name
    copytree(source, origin)
    old_current, old_origin = (source / "engine/brain.json").read_bytes(), (source / "engine/mini-connected-origin.json").read_bytes()
    (origin / "engine/brain.json").write_bytes(old_origin)
    target = tmp_path / "transferred-connected-mini"
    plan = stage_mini_connected_pair_rebind(source, origin, target, expected_current_root_sha256=sha256(old_current).hexdigest(),
        expected_origin_root_sha256=sha256(old_origin).hexdigest(), policy=policy)
    assert plan.target_brain_id == target.name and plan.source_brain_id == source.name
    current_raw, birth_raw = (target / "engine/brain.json").read_bytes(), (target / "engine/mini-connected-origin.json").read_bytes()
    assert sha256(current_raw).hexdigest() == plan.current_root_sha256
    assert sha256(birth_raw).hexdigest() == plan.origin_root_sha256
    current, birth = json.loads(current_raw), json.loads(birth_raw)
    assert current["brain_id"] == birth["brain_id"] == target.name
    assert current["architectureSha256"] == birth["architectureSha256"] == plan.architecture_sha256
    assert current["selectedRegions"] == json.loads(old_current)["selectedRegions"] and not birth["selectedRegions"]
    for selected in (current, birth):
        for role in selected["applicationState"].values():
            assert sha256((target / "engine" / role["path"]).read_bytes()).hexdigest() == role["sha256"]
    selected = current["applicationState"]["conversation"]
    with closing(sqlite3.connect((target / "engine" / selected["path"]).as_uri() + "?immutable=1", uri=True)) as db:
        ledger = NeuralConversationLedger.__new__(NeuralConversationLedger)
        ledger.connection, ledger.brain_id = db, target.name
        ledger.integrity()
        assert ledger.payload_by_id("trace", _completed_turn_trace_id(target.name, FIRST))["turnCompleted"] == receipt
    reopened_birth = tmp_path / "reopened-birth" / target.name
    copytree(target, reopened_birth)
    (reopened_birth / "engine/brain.json").write_bytes(birth_raw)
    for label, old_scope, new_scope in [("current", source, target), ("birth", origin, reopened_birth)]:
        new_policy = ResourcePolicy(new_scope / "engine", hardware_tier="micro", shared_resource_owner_id=new_scope.name,
            shared_storage_pool_bytes=64 * MIB, include_accelerator_memory=False, execution_device="cpu")
        assert torch.equal(_stock_logits(old_scope, tmp_path, f"old-{label}", policy),
           _stock_logits(new_scope, tmp_path, f"new-{label}", new_policy))
    assert (source / "engine/brain.json").read_bytes() == old_current
    assert (origin / "engine/brain.json").read_bytes() == old_origin
    with pytest.raises((ValueError, FileExistsError), match="existing|exists|absent"):
        stage_mini_connected_pair_rebind(source, origin, target, expected_current_root_sha256=sha256(old_current).hexdigest(),
            expected_origin_root_sha256=sha256(old_origin).hexdigest(), policy=policy)
    assert (target / "engine/brain.json").read_bytes() == current_raw
