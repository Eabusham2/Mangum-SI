from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import json
from shutil import copytree
import sqlite3

import pytest

from omni_core.conversation_ledger import NeuralConversationLedger, ZERO_HASH
from omni_core.mini_connected_replay_rekey import plan_mini_connected_replay_queue_rekey
from omni_core.persistence import atomic_write_json, read_json
from tests.engine.test_mini_connected_chat_input import _load
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import Worker


TARGET = "fresh-rekeyed-mini"
FIRST = "original-finished-turn"
SECOND = "original-pending-turn"


def _text_sha(value):
    return sha256(value.encode("utf-8")).hexdigest()


def _job(owner, turn, digest):
    return _text_sha("\0".join((owner, turn, digest, "chat-slow-learning-v1")))


def _selected(storage):
    root = storage / "engine/brain.json"
    record = read_json(root)["applicationState"]["conversation"]
    return root, storage / "engine" / record["path"]


@pytest.fixture(scope="module")
def queue_archive(tmp_path_factory, parents):
    storage, policy, _, _, roots = selected_minis.__wrapped__(tmp_path_factory.mktemp("mini-replay-rekey"), parents)
    worker = Worker()
    try:
        brain = _load(worker, storage, policy, roots[storage / "engine/brain.json"])
        brain.config.online_learning = brain.config.best_work_enabled = False
        brain.config.online_steps = 3
        reply = brain.chat("hi", turn_id=FIRST, seed=7, max_new_tokens=1, defer_slow_learning=True)
        assert reply["turnCommitted"] and reply["message"]["content"]
        done = {job["evidenceRole"]: job for job in brain.pending_chat_slow_learning}
        assert set(done) == {"human", "brain"}
        # The fixture tests durable source evidence, not learning. Select the
        # stock queue's completed wire shape without replaying any training.
        brain.completed_chat_slow_learning = [done["brain"]["jobId"], done["human"]["jobId"]]
        brain.pending_chat_slow_learning = []
        receipt, _, _ = brain._admit_connected_mini_text_input("there", SECOND, defer_slow_learning=True)
        (pending,) = brain.pending_chat_slow_learning
        assert pending["jobId"] == receipt["slowJobId"]
        pending["replayCursor"] = {"phase": "text", "character": 1, "byte": 0}
        pending["completedReplayPasses"] = 1
        pending["lastProgressAt"] = "2026-01-02T01:02:03Z"
        brain.counters["training_steps"] = 19
        rpc(worker, storage, "checkpoint", operationId="selected-original-replay-queue")
        rpc(worker, storage, "unload")
    finally:
        worker.shutdown({}, None)
    return storage, policy, done, reply


def _rehash_selection(storage):
    root, conversation = _selected(storage)
    value = read_json(root)
    value["applicationState"]["conversation"].update(bytes=conversation.stat().st_size,
        sha256=sha256(conversation.read_bytes()).hexdigest())
    atomic_write_json(root, value)
    return sha256(root.read_bytes()).hexdigest()


def _plan(storage, policy, expected=None):
    root, _ = _selected(storage)
    return plan_mini_connected_replay_queue_rekey(storage, TARGET,
        expected_root_sha256=sha256(root.read_bytes()).hexdigest() if expected is None else expected, policy=policy)


def test_rekeys_real_selected_pending_and_both_tombstones_without_touching_archive(queue_archive):
    storage, policy, done, _ = queue_archive
    root, conversation = _selected(storage)
    before_root, before_sql = root.read_bytes(), conversation.read_bytes()
    with closing(sqlite3.connect(conversation.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        old = json.loads(db.execute("SELECT payload FROM mini_connected_replay_queue").fetchone()[0])
    (old_pending,) = old["pending"]
    expected = deepcopy(old)
    rebound_pending = _job(TARGET, SECOND, _text_sha("there"))
    expected["brainId"] = TARGET
    expected["pending"][0]["jobId"] = rebound_pending
    expected["completed"] = [_job(TARGET, FIRST + ":self", done["brain"]["inputSha256"]), _job(TARGET, FIRST, _text_sha("hi"))]
    plan = _plan(storage, policy)
    assert plan.source_brain_id == storage.name and plan.target_brain_id == TARGET
    assert plan.source_root_sha256 == sha256(before_root).hexdigest()
    assert plan.source_conversation_sha256 == sha256(before_sql).hexdigest()
    assert json.loads(plan.payload_json) == expected
    assert plan.job_ids == ((old_pending["jobId"], rebound_pending), *zip(old["completed"], expected["completed"], strict=True))
    assert root.read_bytes() == before_root and conversation.read_bytes() == before_sql
    assert not any(conversation.with_name(conversation.name + suffix).exists() for suffix in ("-wal", "-shm", "-journal"))


def _rechain(db):
    previous = ZERO_HASH
    for sequence, entry, kind, created, epoch, checksum in db.execute(
        "SELECT sequence,entry_key,kind,created_at,attention_epoch,payload_sha256 FROM entries ORDER BY sequence").fetchall():
        digest = NeuralConversationLedger._row_sha({"sequence": sequence, "entry_key": entry, "kind": kind,
            "created_at": created, "attention_epoch": epoch, "payload_sha256": checksum, "previous_sha256": previous})
        db.execute("UPDATE entries SET previous_sha256=?,row_sha256=? WHERE sequence=?", (previous, digest, sequence))
        previous = digest


def _mark_passive(db, message_id):
    key = "message:" + message_id
    (raw,) = db.execute("SELECT payload_json FROM entries WHERE entry_key=?", (key,)).fetchone()
    payload = json.loads(raw)
    payload["mergeOriginal"] = {"id": "original-parent-record", "payloadSha256": _text_sha(raw)}
    modified = NeuralConversationLedger._canonical(payload)
    db.execute("UPDATE entries SET payload_json=?, payload_sha256=? WHERE entry_key=?", (modified, _text_sha(modified), key))
    _rechain(db)


def _add_ambiguous_human(conversation, storage, done, reply):
    ledger = NeuralConversationLedger(conversation, storage.name)
    try:
        old_key = _text_sha(storage.name + "\0" + FIRST + "\0accepted-input-v1")
        trace = deepcopy(ledger.payload_by_id("trace", old_key))
        message = deepcopy(ledger.payload_by_id("message", done["human"]["humanMessageId"]))
        turn = FIRST + ":self"
        digest = done["brain"]["inputSha256"]
        message.update(id="another-real-local-proof-fixture", content=reply["message"]["content"], turn_id=turn)
        trace["id"] = _text_sha(storage.name + "\0" + turn + "\0accepted-input-v1")
        trace["inputAccepted"].update(turnId=turn, inputSha256=digest, humanMessageId=message["id"], slowJobId=done["brain"]["jobId"])
        ledger.append("message", [message])
        ledger.append("trace", [trace])
        ledger.integrity()
    finally:
        ledger.close()


@pytest.mark.parametrize("variant, message", [
    ("missing", "missing"), ("inherited", "missing"), ("ambiguous", "ambiguous"), ("epoch", "payload disagrees.*header"),
])
def test_rekey_fails_closed_even_on_resealed_missing_or_conflicting_evidence(queue_archive, tmp_path, variant, message):
    original, policy, done, reply = queue_archive
    copy = tmp_path / original.name
    copytree(original, copy)
    root, conversation = _selected(copy)
    if variant == "ambiguous":
        _add_ambiguous_human(conversation, copy, done, reply)
    else:
        with closing(sqlite3.connect(conversation)) as db, db:
            if variant == "missing":
                value = json.loads(db.execute("SELECT payload FROM mini_connected_replay_queue").fetchone()[0])
                value["completed"][0] = "c" * 64
                db.execute("UPDATE mini_connected_replay_queue SET payload=?", (NeuralConversationLedger._canonical(value),))
            elif variant == "inherited":
                _mark_passive(db, done["brain"]["humanMessageId"])
            else:
                db.execute("UPDATE entries SET attention_epoch=attention_epoch+1 WHERE entry_key=?", ("message:" + done["brain"]["humanMessageId"],))
                _rechain(db)
    expected = _rehash_selection(copy)
    before = root.read_bytes(), conversation.read_bytes()
    with pytest.raises(ValueError, match=message):
        _plan(copy, policy, expected)
    assert before == (root.read_bytes(), conversation.read_bytes())


def test_never_uses_a_stale_root_or_synthesizes_an_absent_queue(queue_archive, tmp_path):
    storage, policy, _, _ = queue_archive
    with pytest.raises(ValueError, match="Root.*stale"):
        _plan(storage, policy, "0" * 64)
    copy = tmp_path / storage.name
    copytree(storage, copy)
    _, conversation = _selected(copy)
    with closing(sqlite3.connect(conversation)) as db, db:
        db.execute("DROP TABLE mini_connected_replay_queue")
    assert _plan(copy, policy, _rehash_selection(copy)) is None
