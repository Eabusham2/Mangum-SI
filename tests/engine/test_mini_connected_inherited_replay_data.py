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


def _selected_pending_parents(tmp_path, *, tampered=False, exclusion=None, app_input=None):
    from omni_core.conversation_ledger import NeuralConversationLedger
    from omni_core.mini_connected_replay_queue import _DDL, _NUMBERS
    from omni_core.mini_connected_replay_rekey import _canonical, _job_id
    from omni_core.unlearning_ledger import record_learning_exclusions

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
        provenance = None
        if app_input and i == 1:
            from tests.engine.test_app_chat_input import chat_proof, with_capture
            from tests.engine.test_app_observation import observation

            wire, capture = with_capture(observation(brain_id=owner))
            # The accepted receipt survives a later App frontier advance.
            provenance = chat_proof(wire, capture, {"frontierSha256": _sha("original App head")})["provenance"]
            text, turn = "copper leaves drift", "app-observation-1"
        sha = _sha(text)
        job = {**dict.fromkeys(_NUMBERS, .4), "format": "omni-chat-slow-learning-job", "formatVersion": 1,
            "jobId": _job_id(owner, turn, sha), "turnId": turn, "inputSha256": sha, "humanMessageId": msg,
            "evidenceRole": "mcp-app" if provenance else "human", "afterimageId": "", "replayCursor": {"phase": "text", "character": 3, "byte": 0},
            "completedReplayPasses": 1, "queuedAt": now, "onlineSteps": 3, "retentionEvidence": {}, "retentionReasons": [],
            "fastEpisodePolicy": "observed", "candidateCheckpoint": "last-atomic-neural-generation"}
        if provenance:
            job["inputProvenance"] = provenance
        try:
            ledger.append("message", [{"id": msg, "role": "human", "turn_id": turn, "content": text,
                "attention_epoch": 0, "created_at": now, "input_accepted_before_reply": True,
                **({"input_provenance": provenance} if provenance else {})}])
            receipt_id = _sha(owner + "\0" + turn + "\0accepted-input-v1")
            if not (tampered and i == 1):
                attributed = {"inputProvenance": provenance} if provenance else {}
                if provenance and app_input == "wrong-receipt":
                    attributed["inputProvenance"] = {**provenance, "recordSha256": _sha("another App source")}
                ledger.append("trace", [{"id": receipt_id, "kind": "chat-input-accepted",
                    "created_at": now, "attention_epoch": 0, "inputAccepted": {"turnId": turn, "inputSha256": sha,
                    "humanMessageId": msg, "createdAt": now, "attentionEpoch": 0, "afterimageId": "", "committed": True,
                    **attributed, "slowJobId": job["jobId"], "miniRegionalAdmissions": [{"regionId": f"mini-region-{k}",
                        "assemblyId": f"mini-region-{k}/" + str(k + 1) * 24} for k in range(2)]}}])
            if exclusion and i == 1:
                kind, identifier = ("trace", receipt_id) if exclusion == "receipt" else ("message", "excluded")
                if kind == "message":
                    ledger.append("message", [{"id": identifier, "role": "human", "created_at": now,
                        "attention_epoch": 0, "content": text if exclusion == "same-text" else "another unrelated selected source"}])
                key = f"{kind}:{identifier}"
                record_learning_exclusions(ledger, [{"store": f"native-{kind}", "id": key, "logicalId": key,
                    "sha256": ledger._payload_sha(ledger.payload_by_id(kind, identifier)),
                    "eligibilityOnly": True, "suppress": True}], revision=1, retained=True)
            queue = {"version": 1, "brainId": owner, "pending": [job], "completed": [], "trainingSteps": 7 + i}
            if provenance:
                from omni_core.mini_connected_replay_queue import _validate

                original_owner = SimpleNamespace(brain_id=owner, conversation=ledger, resource_policy=policy)
                assert _validate(original_owner, queue) == queue
            with ledger.connection as db:
                db.execute(_DDL)
                db.execute("INSERT INTO mini_connected_replay_queue VALUES (1,?)", (_canonical(queue),))
        finally:
            ledger.close()
        observed = file.read_bytes()
        state["conversation"].update(bytes=len(observed), sha256=sha256(observed).hexdigest())
        part = _approved_parent(arch, bank, str(i + 1), extra={"applicationState": state})
        (engine / "brain.json").write_bytes(part[1]); paths[owner] = engine
        approved.append(part)
        original_jobs.append(job)
    return target, policy, plan_mini_connected_flatten("target-graph", tuple(approved)), paths, original_jobs


@pytest.mark.parametrize("case", ["human", "app", "missing-receipt", "wrong-app-receipt"])
def test_joined_pending_jobs_keep_exact_message_and_cursor_through_new_identity(tmp_path, case):
    from omni_core.conversation_ledger import NeuralConversationLedger
    from omni_core.mini_connected_conversation import adopt_nested_mini_connected_conversation
    from omni_core.mini_connected_inherited_replay import FIELD, inherited_job_id, require_inherited_replay_message
    from omni_core.mini_connected_merge_replay import stage_nested_mini_replay_queue, verify_nested_mini_replay_queue
    from omni_core.mini_connected_replay_queue import _validate as validate_live_queue
    from omni_core.mini_connected_replay_rekey import _Book, _rekey

    app_input = {"app": "exact", "wrong-app-receipt": "wrong-receipt"}.get(case)
    target, policy, plan, paths, original = _selected_pending_parents(tmp_path, tampered=case == "missing-receipt", app_input=app_input)
    path = target / "mini-connected-state" / ("a" * 32) / "conversation.sqlite3"
    destination = NeuralConversationLedger(path, "target-graph")
    try:
        adopt_nested_mini_connected_conversation(destination, plan, paths, payer=policy)
        if case in ("missing-receipt", "wrong-app-receipt"):
            with pytest.raises(ValueError, match="exact.*accepted" if not app_input else "accepted input lost its exact local human message"):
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
        if app_input:
            from omni_core.mini_connected_app_observation import require_mini_app_source

            job = value["pending"][1]
            message = require_inherited_replay_message(destination, plan.architecture, job, job[FIELD], policy=policy)
            assert message["role"] == "human" and message["input_provenance"] == original[1]["inputProvenance"]
            with pytest.raises(ValueError, match="belongs to another brain"):
                require_mini_app_source(brain, job["turnId"], job["inputSha256"], job["inputProvenance"])
            changed_source = deepcopy(value)
            changed_source["pending"][1]["inputProvenance"]["recordSha256"] = _sha("other App input")
            with pytest.raises(ValueError, match="exact observed"):
                validate_live_queue(brain, changed_source)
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

@pytest.mark.parametrize("exclusion", ["unrelated", "same-text", "receipt"])
@pytest.mark.parametrize("app_input", [None, "exact"])
def test_selected_pending_replay_uses_exact_adoption_after_local_exclusions(tmp_path, monkeypatch, exclusion, app_input):
    from omni_core.conversation_ledger import NeuralConversationLedger
    from omni_core.mini_connected_conversation import adopt_nested_mini_connected_conversation
    from omni_core.mini_connected_inherited_replay import FIELD, require_inherited_replay_message
    from omni_core.mini_connected_merge_replay import stage_nested_mini_replay_queue

    monkeypatch.setenv("OMNI_UNLEARNING_SOURCE_FENCE_ROOT", str(tmp_path / "installation-policy"))
    target, policy, plan, paths, original = _selected_pending_parents(tmp_path, exclusion=exclusion, app_input=app_input)
    destination = NeuralConversationLedger(target / "merged-conversation.sqlite3", "target-graph")
    try:
        adopt_nested_mini_connected_conversation(destination, plan, paths, payer=policy)
        assert destination.connection.execute("SELECT 1 FROM mini_connected_conversation_sources WHERE original_id='excluded'").fetchone() is None
        if exclusion != "unrelated":
            message = {"same-text": "source was excluded or not adopted", "receipt": "lost its exact accepted"}[exclusion]
            with pytest.raises(ValueError, match=message):
                stage_nested_mini_replay_queue(destination, plan, paths, 15, policy=policy)
            assert destination.connection.execute("SELECT 1 FROM sqlite_schema WHERE name='mini_connected_replay_queue'").fetchone() is None
            return
        assert stage_nested_mini_replay_queue(destination, plan, paths, 15, policy=policy)["pending"] == 2
        value = json.loads(destination.connection.execute("SELECT payload FROM mini_connected_replay_queue").fetchone()[0])
        for old, job in zip(original, value["pending"], strict=True):
            assert job["replayCursor"] == old["replayCursor"]
            assert job[FIELD]["sourceJobId"] == old["jobId"]
            mapped = require_inherited_replay_message(destination, plan.architecture, job, job[FIELD], policy=policy)
            assert mapped["mergeOriginal"]["id"] == old["humanMessageId"]
    finally:
        destination.close()


@pytest.mark.parametrize("app_input", [None, "exact"])
def test_merging_again_keeps_innermost_pending_scope_and_new_checked_message_link(tmp_path, app_input):
    from omni_core.conversation_ledger import NeuralConversationLedger
    from omni_core.mini_connected_conversation import adopt_nested_mini_connected_conversation
    from omni_core.mini_connected_inherited_replay import FIELD, inherited_scope_settings
    from omni_core.mini_connected_merge_replay import stage_nested_mini_replay_queue
    from omni_core.mini_connected_replay_rekey import _canonical
    from tests.engine.test_mini_connected_merge_banks import _layout, _bank

    middle, policy, prior, paths, initial = _selected_pending_parents(tmp_path, app_input=app_input)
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
        if app_input:
            assert value["pending"][1]["inputProvenance"] == initial[1]["inputProvenance"]
        configs = [SimpleNamespace(learning_rate=.02, growth_patience=3, growth_novelty_threshold=.5, max_seq_len=64)] * 6
        assert inherited_scope_settings(plan.architecture, "right-graph", configs).indices == (4, 5)
    finally:
        combined.close()


def test_nested_merge_preserves_each_original_completed_history(tmp_path):
    from omni_core.conversation_ledger import NeuralConversationLedger
    from omni_core.mini_connected_inherited_replay import FIELD, inherited_job_id
    from omni_core.mini_connected_layout import make_mini_connected_architecture
    from omni_core.mini_connected_merge_replay import stage_nested_mini_replay_queue
    from omni_core.mini_connected_replay_queue import _DDL, _validate
    from omni_core.mini_connected_replay_rekey import _canonical
    from tests.engine.test_mini_connected_merge_banks import _bank, _region

    _, _, _, _, policy = _fixture(tmp_path / "policy")
    parents, paths, expected_origins, original_images = [], {}, [], {}
    for index, (owner, count) in enumerate((("left-parent", 129), ("right-parent", 128)), 1):
        origin_owner = owner + "-source"
        origin_root = _sha(origin_owner + "-root")
        layout = make_mini_connected_architecture(owner,
            [_region(i, owner + str(i), 16) for i in range(3)], inherited_selector_sources=(
                {"sourceGraphId": origin_owner, "sourceRootSha256": origin_root,
                 "sourceArchitectureSha256": _sha(origin_owner + "-arch"), "firstRegion": 0, "regionCount": 2,
                 "zeroInitialization": False},))
        engine = tmp_path / owner / "engine"
        bank = _bank(engine, layout, index, 0)
        state = json.loads(_approved_parent(layout, bank, str(index))[1])["applicationState"]
        manifest = engine / "mini-connected-sources" / "mini-connected-sources.json"
        manifest.parent.mkdir()
        manifest.write_text(_canonical(layout))
        path = engine / state["conversation"]["path"]
        path.parent.mkdir(parents=True)
        completed = {}
        for i in range(count):
            origin = {"sourceGraphId": origin_owner, "sourceRootSha256": origin_root,
                      "sourceJobId": _sha(origin_owner + str(i))}
            expected_origins.append(origin)
            completed[inherited_job_id(owner, origin)] = origin
        value = {"version": 2, "brainId": owner, "pending": [], "completed": list(completed), "trainingSteps": count,
                 FIELD: {"streaks": {origin_owner: 0}, "completed": completed}}
        book = NeuralConversationLedger(path, owner)
        try:
            with book.connection as db:
                db.execute(_DDL)
                db.execute("INSERT INTO mini_connected_replay_queue VALUES (1,?)", (_canonical(value),))
        finally:
            book.close()
        image = original_images[path] = path.read_bytes()
        state["conversation"].update(bytes=len(image), sha256=sha256(image).hexdigest())
        parent = _approved_parent(layout, bank, str(index), extra={"applicationState": state})
        (engine / "brain.json").write_bytes(parent[1])
        parents.append(parent)
        paths[owner] = engine
    target = "combined-history"
    plan = plan_mini_connected_flatten(target, tuple(parents))
    joined = NeuralConversationLedger(tmp_path / "joined.sqlite3", target)
    try:
        stage_nested_mini_replay_queue(joined, plan, paths, 257, policy=policy)
        raw, = joined.connection.execute("SELECT payload FROM mini_connected_replay_queue").fetchone()
        value = json.loads(raw)
        expected = {inherited_job_id(target, origin): origin for origin in expected_origins}
        assert value["completed"] == list(expected)
        assert value[FIELD]["completed"] == expected
        assert value["pending"] == []
        assert value["trainingSteps"] == 257
        config = SimpleNamespace(learning_rate=.02, growth_patience=3, growth_novelty_threshold=.5, max_seq_len=64)
        mounted = SimpleNamespace(brain_id=target, _mini_connected_cortex=SimpleNamespace(_descriptor=plan.architecture),
            decoder=SimpleNamespace(regions=[SimpleNamespace(config=config) for _ in range(6)]), conversation=joined)
        assert _validate(mounted, value) == value
    finally:
        joined.close()
    assert all(path.read_bytes() == image for path, image in original_images.items())


def test_completed_replay_rejects_overflow_in_one_original_scope(tmp_path):
    from omni_core.mini_connected_inherited_replay import FIELD, inherited_job_id
    from omni_core.mini_connected_replay_rekey import _request_jobs

    descriptor = _descriptor(tmp_path)
    owner = descriptor["graphId"]
    source = descriptor["inheritedModalitySelectors"][0]
    group = source["sourceGraphId"]
    def job(i):
        return {"sourceGraphId": group, "sourceRootSha256": source["sourceRootSha256"], "sourceJobId": _sha(str(i))}
    origins = {inherited_job_id(owner, origin): origin for origin in map(job, range(257))}
    inherited = {"version": 2, "brainId": owner, "pending": [], "completed": list(origins),
                 FIELD: {"streaks": {group: 0}, "completed": origins}}
    local = {"version": 1, "brainId": owner, "pending": [], "completed": [_sha(str(i)) for i in range(257)]}
    for value in (local, {**inherited, "completed": local["completed"],
            FIELD: {"streaks": {group: 0}, "completed": {}}}, inherited):
        with pytest.raises(ValueError, match="completed"):
            _request_jobs(owner, value, descriptor)


def test_completed_replay_append_evicts_only_from_the_same_scope():
    from omni_core.mini_connected_inherited_replay import append_mini_replay_completion

    left = {"sourceGraphId": "left-graph"}
    right = {"sourceGraphId": "right-graph"}
    history = ["left-1", "right-1", "local-1", "left-2", "local-2", "right-2"]
    origins = {"left-1": left, "left-2": left, "right-1": right, "right-2": right}
    new_history, new_origins = append_mini_replay_completion(history, origins, "left-3", left, per_scope=2)
    assert new_history == ["right-1", "local-1", "left-2", "local-2", "right-2", "left-3"]
    assert new_origins == {"left-2": left, "left-3": left, "right-1": right, "right-2": right}
    newest, unchanged_origins = append_mini_replay_completion(new_history, new_origins, "local-3", None, per_scope=2)
    assert newest == ["right-1", "left-2", "local-2", "right-2", "left-3", "local-3"]
    assert unchanged_origins == new_origins
    assert origins["left-1"] == left and len(history) == 6
