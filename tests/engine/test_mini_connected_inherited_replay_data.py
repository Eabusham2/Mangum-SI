"""Data-only inherited replay contracts; no model is constructed or trained."""
from hashlib import sha256
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from omni_core.mini_connected_merge_sources import plan_mini_connected_flatten
from tests.engine.test_mini_connected_merge_banks import _approved_parent, _fixture


def _sha(value):
    return sha256(value.encode("utf-8")).hexdigest()


def _descriptor(tmp_path):
    _, _, _, parents, _ = _fixture(tmp_path)
    return plan_mini_connected_flatten("target-graph", tuple(_approved_parent(arch, bank, str(i + 1))
        for i, (_, arch, bank) in enumerate(parents))).architecture


def test_inherited_replay_keeps_native_range_relative_seed_and_original_rate(tmp_path, monkeypatch):
    from omni_core import mini_connected_learning as learn
    from omni_core.mini_connected_inherited_replay import inherited_scope_settings

    descriptor = _descriptor(tmp_path)
    right = descriptor["inheritedModalitySelectors"][1]
    configs = [SimpleNamespace(learning_rate=.003 + i * .007, growth_patience=2 + i,
        growth_novelty_threshold=.25 + i * .1, max_seq_len=128 - i * 12, seed=100 + i) for i in range(4)]
    scope = inherited_scope_settings(descriptor, right["sourceGraphId"], configs)
    assert scope.indices == (2, 3) and scope.seed_index_offset == 2
    assert scope.learning_rate == configs[2].learning_rate and scope.growth_patience == configs[2].growth_patience
    assert scope.growth_threshold == configs[2].growth_novelty_threshold and scope.context_tokens == 92
    regions = [SimpleNamespace(config=config, liquid_state=i,
        decoder=SimpleNamespace(language_head=SimpleNamespace(owner=SimpleNamespace(revision=i + 3))))
        for i, config in enumerate(configs)]
    brain = SimpleNamespace(decoder=SimpleNamespace(regions=regions), _mini_connected_cortex=SimpleNamespace(vsa_widths=(1,) * 4))
    cue = SimpleNamespace(split=lambda widths: tuple(f"vector-{i}" for i in range(len(widths))))
    observed = []
    monkeypatch.setattr(learn, "train_mini_text_window", lambda host, _ids, vector, **opts:
        observed.append((host, vector, opts)) or dict.fromkeys(learn._TEXT_METRICS, 1.0))
    _, count = learn._text_objective(brain, tuple(range(4)), None, cue, 8, 1, lambda: False, lambda _label: None,
        b"fixture", replay_ids=SimpleNamespace(shape=(1, 4)), learning_rate=scope.learning_rate, replay_scope=scope)
    assert count == 1
    assert [(host, vec) for host, vec, _ in observed] == [(2, "vector-2"), (3, "vector-3")]
    assert all(opts["learning_rate"] == configs[2].learning_rate for _, _, opts in observed)
    for relative, (index, _, opts) in enumerate(observed):
        tag = f"{configs[index].seed}:{relative}:0:0:{index + 3}:".encode()
        assert opts["seed"] == int.from_bytes(sha256(b"mini-connected-text-v1\0" + tag + b"fixture").digest()[:8], "little")


def test_inherited_replay_novelty_step_does_not_change_another_scope(tmp_path):
    from omni_core.mini_connected_inherited_replay import inherited_novelty_progress, inherited_scope_settings

    descriptor = _descriptor(tmp_path)
    configs = [SimpleNamespace(learning_rate=.04, growth_patience=3, growth_novelty_threshold=.5, max_seq_len=64)] * 4
    scope = inherited_scope_settings(descriptor, "right-graph", configs)
    current = {"left-graph": 1, "right-graph": 2}
    assert inherited_novelty_progress(current, scope, .6, grew=None) == (current, True)
    assert inherited_novelty_progress(current, scope, .6, grew=True) == ({"left-graph": 1, "right-graph": 0}, False)
    assert inherited_novelty_progress(current, scope, .2, grew=None) == ({"left-graph": 1, "right-graph": 1}, False)
    with pytest.raises(ValueError, match="scope|streak"):
        inherited_novelty_progress({"left-graph": 1, "right-graph": 3}, scope, .6, grew=None)


def test_selected_pause_cannot_start_even_a_known_native_replay_job():
    from omni_core.mini_connected_replay_queue import consolidate_mini_connected_replay

    # No ledger or decoder is available: an effect-free pause has to block
    # before opening any queue or visiting a learning target.
    mount = SimpleNamespace(request=SimpleNamespace(worker=object()), checkpoint=SimpleNamespace(selected_root={"connectedExecution": {}}))
    brain = SimpleNamespace(_mini_connected_mount=mount)
    with pytest.raises(ValueError, match="selected turn is suspended"):
        consolidate_mini_connected_replay(brain, "a" * 64, None)


def _selected_pending_parents(tmp_path, *, tampered=False):
    from omni_core.conversation_ledger import NeuralConversationLedger
    from omni_core.mini_connected_replay_queue import _DDL, _NUMBERS
    from omni_core.mini_connected_replay_rekey import _canonical, _job_id

    target, _, _, parents, policy = _fixture(tmp_path)
    approved, paths = [], {}
    original_jobs = []
    for i, (engine, arch, bank) in enumerate(parents):
        owner = arch["graphId"]
        state = json.loads(_approved_parent(arch, bank, str(i+1))[1])["applicationState"]
        manifest = engine / "mini-connected-sources" / "mini-connected-sources.json"
        manifest.parent.mkdir()
        manifest.write_text(_canonical(arch))
        file = engine / state["conversation"]["path"]
        file.parent.mkdir(parents=True)
        ledger = NeuralConversationLedger(file, owner)
        text, now, turn, msg = "same original selected message", "2026-11-26T15:12:01Z", "same-turn-id", f"human-{i}"
        sha = _sha(text)
        job = {**dict.fromkeys(_NUMBERS, .4), "format": "omni-chat-slow-learning-job", "formatVersion": 1,
            "jobId": _job_id(owner, turn, sha), "turnId": turn, "inputSha256": sha, "humanMessageId": msg,
            "evidenceRole": "human", "afterimageId": "", "replayCursor": {"phase": "text", "character": 3, "byte": 0},
            "completedReplayPasses": 1, "queuedAt": now, "onlineSteps": 3, "retentionEvidence": {}, "retentionReasons": [],
            "fastEpisodePolicy": "observed", "candidateCheckpoint": "last-atomic-neural-generation"}
        try:
            ledger.append("message", [{"id": msg, "role": "human", "turn_id": turn, "content": text,
                "attention_epoch": 0, "created_at": now, "input_accepted_before_reply": True}])
            if not (tampered and i == 1):
                ledger.append("trace", [{"id": _sha(owner + "\0" + turn + "\0accepted-input-v1"), "kind": "chat-input-accepted",
                    "created_at": now, "attention_epoch": 0, "inputAccepted": {"turnId": turn, "inputSha256": sha,
                    "humanMessageId": msg, "createdAt": now, "attentionEpoch": 0, "afterimageId": "", "committed": True,
                    "slowJobId": job["jobId"], "miniRegionalAdmissions": [{"regionId": f"mini-region-{k}",
                        "assemblyId": f"mini-region-{k}/" + str(k + 1) * 24} for k in range(2)]}}])
            with ledger.connection as db:
                db.execute(_DDL)
                db.execute("INSERT INTO mini_connected_replay_queue VALUES (1,?)", (_canonical({"version": 1, "brainId": owner,
                    "pending": [job], "completed": [], "trainingSteps": 7 + i}),))
        finally:
            ledger.close()
        observed = file.read_bytes()
        state["conversation"].update(bytes=len(observed), sha256=sha256(observed).hexdigest())
        part = _approved_parent(arch, bank, str(i + 1), extra={"applicationState": state})
        (engine / "brain.json").write_bytes(part[1]); paths[owner] = engine
        approved.append(part)
        original_jobs.append(job)
    return target, policy, plan_mini_connected_flatten("target-graph", tuple(approved)), paths, original_jobs


@pytest.mark.parametrize("tampered", [False, True])
def test_joined_pending_jobs_keep_exact_message_and_cursor_through_new_identity(tmp_path, tampered):
    from omni_core.conversation_ledger import NeuralConversationLedger
    from omni_core.mini_connected_conversation import adopt_nested_mini_connected_conversation
    from omni_core.mini_connected_inherited_replay import FIELD, inherited_job_id, require_inherited_replay_message
    from omni_core.mini_connected_merge_replay import stage_nested_mini_replay_queue, verify_nested_mini_replay_queue
    from omni_core.mini_connected_replay_queue import _validate as validate_live_queue
    from omni_core.mini_connected_replay_rekey import _Book, _rekey

    target, policy, plan, paths, original = _selected_pending_parents(tmp_path, tampered=tampered)
    path = target / "mini-connected-state" / ("a" * 32) / "conversation.sqlite3"
    destination = NeuralConversationLedger(path, "target-graph")
    try:
        adopt_nested_mini_connected_conversation(destination, plan, paths, payer=policy)
        if tampered:
            with pytest.raises(ValueError, match="exact.*accepted|exact.*observed"):
                stage_nested_mini_replay_queue(destination, plan, paths, 15, policy=policy)
            assert destination.connection.execute("SELECT 1 FROM sqlite_schema WHERE name='mini_connected_replay_queue'").fetchone() is None
            return
        proof = stage_nested_mini_replay_queue(destination, plan, paths, 15, policy=policy)
        raw, = destination.connection.execute("SELECT payload FROM mini_connected_replay_queue").fetchone()
        value = json.loads(raw)
        assert value["version"] == 2 and value[FIELD] == {"streaks": {"left-graph": 0, "right-graph": 0}, "completed": {}}
        assert value["trainingSteps"] == 15 and value["completed"] == []
        assert len({job["jobId"] for job in value["pending"]}) == 2
        for old, job in zip(original, value["pending"], strict=True):
            assert {key: new for key, new in job.items() if key not in (FIELD, "humanMessageId", "jobId")} == {
                key: new for key, new in old.items() if key not in ("humanMessageId", "jobId")}
            assert job[FIELD]["sourceJobId"] == old["jobId"]
            assert job["jobId"] == inherited_job_id("target-graph", job[FIELD])
            assert require_inherited_replay_message(destination, plan.architecture, job, job[FIELD], policy=policy)["mergeOriginal"]["id"] == old["humanMessageId"]
        brain = SimpleNamespace(brain_id="target-graph", resource_policy=policy, conversation=destination,
            _mini_connected_cortex=SimpleNamespace(_descriptor=plan.architecture), decoder=SimpleNamespace(regions=[SimpleNamespace(
                config=SimpleNamespace(learning_rate=.02, growth_patience=3, growth_novelty_threshold=.5, max_seq_len=64))] * 4))
        assert validate_live_queue(brain, value) == value
        changed = deepcopy(value)
        changed["pending"][0]["replayCursor"] = {"phase": "done", "character": 3, "byte": 0}
        with pytest.raises(ValueError, match="cursor"):
            validate_live_queue(brain, changed)
        rebound, ids = _rekey(_Book(destination, 1024 * 1024, policy, None, 4), value, "fresh-graph", plan.architecture)
        swapped = json.loads(rebound)
        assert swapped["brainId"] == "fresh-graph" and swapped[FIELD] == value[FIELD]
        assert [job[FIELD] for job in swapped["pending"]] == [job[FIELD] for job in value["pending"]]
        assert ids == tuple((job["jobId"], inherited_job_id("fresh-graph", job[FIELD])) for job in value["pending"])
        completed = deepcopy(value)
        finished = completed["pending"].pop()
        completed["completed"] = [finished["jobId"]]
        completed[FIELD]["streaks"]["right-graph"] = 2
        completed[FIELD]["completed"][finished["jobId"]] = {key: finished[FIELD][key] for key in ("sourceGraphId", "sourceRootSha256", "sourceJobId")}
        second, _ = _rekey(_Book(destination, 1024 * 1024, policy, None, 4), completed, "fresh-graph", plan.architecture)
        rebound_finished = json.loads(second)
        assert rebound_finished["completed"] == [inherited_job_id("fresh-graph", finished[FIELD])]
        assert rebound_finished[FIELD]["streaks"]["right-graph"] == 2
    finally:
        destination.close()
    data = path.read_bytes()
    verify_nested_mini_replay_queue(target, plan.architecture,
        {"path": path.relative_to(target).as_posix(), "bytes": len(data), "sha256": sha256(data).hexdigest()}, proof, policy=policy)


def test_merging_again_keeps_innermost_pending_scope_and_new_checked_message_link(tmp_path):
    from omni_core.conversation_ledger import NeuralConversationLedger
    from omni_core.mini_connected_conversation import adopt_nested_mini_connected_conversation
    from omni_core.mini_connected_inherited_replay import FIELD, inherited_scope_settings
    from omni_core.mini_connected_merge_replay import stage_nested_mini_replay_queue
    from omni_core.mini_connected_replay_rekey import _canonical
    from tests.engine.test_mini_connected_merge_banks import _layout, _bank

    middle, policy, prior, paths, _ = _selected_pending_parents(tmp_path)
    outer = tmp_path / "outer-graph" / "engine"
    outer.mkdir(parents=True)
    extra = tmp_path / "extra-graph" / "engine"
    extra_layout = _layout("extra-graph", [("leaf-e", 16), ("leaf-f", 20)])
    new_bank = _bank(extra, extra_layout, 4, 0)
    middle_bank = _bank(tmp_path / "bank-only" / "engine", prior.architecture, 5, 0)
    parents = []
    before_scopes = None
    for i, (engine, layout, bank) in enumerate(((extra, extra_layout, new_bank), (middle, prior.architecture, middle_bank)), 6):
        state = json.loads(_approved_parent(layout, bank, str(i))[1])["applicationState"]
        manifest = engine / "mini-connected-sources" / "mini-connected-sources.json"
        manifest.parent.mkdir()
        manifest.write_text(_canonical(layout))
        selected = engine / state["conversation"]["path"]
        book = NeuralConversationLedger(selected, layout["graphId"])
        try:
            if engine == middle:
                adopt_nested_mini_connected_conversation(book, prior, paths, payer=policy)
                stage_nested_mini_replay_queue(book, prior, paths, 15, policy=policy)
                raw, = book.connection.execute("SELECT payload FROM mini_connected_replay_queue").fetchone()
                queue = json.loads(raw)
                queue[FIELD]["streaks"]["right-graph"] = 1
                with book.connection as db:
                    db.execute("UPDATE mini_connected_replay_queue SET payload=?", (_canonical(queue),))
                before_scopes = {job[FIELD]["sourceGraphId"]: job[FIELD] for job in queue["pending"]}
        finally:
            book.close()
        data = selected.read_bytes()
        state["conversation"].update(bytes=len(data), sha256=sha256(data).hexdigest())
        part = _approved_parent(layout, bank, str(i), extra={"applicationState": state})
        (engine / "brain.json").write_bytes(part[1]); parents.append(part)
    plan = plan_mini_connected_flatten("outer-graph", tuple(parents))
    inputs = {"extra-graph": extra, "target-graph": middle}
    combined = NeuralConversationLedger(outer / "joined.sqlite3", "outer-graph")
    try:
        adopt_nested_mini_connected_conversation(combined, plan, inputs, payer=policy)
        stage_nested_mini_replay_queue(combined, plan, inputs, 15, policy=policy)
        raw, = combined.connection.execute("SELECT payload FROM mini_connected_replay_queue").fetchone()
        value = json.loads(raw)
        assert value[FIELD]["streaks"] == {"left-graph": 0, "right-graph": 1}
        for job in value["pending"]:
            origin = job[FIELD]
            old = before_scopes[origin["sourceGraphId"]]
            assert {key: origin[key] for key in ("sourceJobId", "sourceRootSha256")} == {key: old[key] for key in ("sourceJobId", "sourceRootSha256")}
            assert origin["evidenceParentId"] == "target-graph" and origin["sourcePayloadSha256"] != old["sourcePayloadSha256"]
        configs = [SimpleNamespace(learning_rate=.02, growth_patience=3, growth_novelty_threshold=.5, max_seq_len=64)] * 6
        assert inherited_scope_settings(plan.architecture, "right-graph", configs).indices == (4, 5)
    finally:
        combined.close()
