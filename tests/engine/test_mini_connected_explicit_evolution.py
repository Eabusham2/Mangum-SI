from contextlib import closing, nullcontext
from hashlib import sha256
import sqlite3
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from worker import RpcFault, Worker


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def test_connected_explicit_evolution_never_enters_generic_job_or_nap(tmp_path, monkeypatch):
    route = getattr(Worker, "connected_mini_evolution", None)
    assert callable(route), "Connected Mini still has no isolated explicit Evolution worker route"
    from omni_core import mini_connected_evolution as native

    calls = []
    brain = SimpleNamespace(brain_id="joined", _mini_connected_mount=object())
    owner = SimpleNamespace(_get=lambda params, **flags: (calls.append(flags), brain)[1],
                            _request_cancel_check=lambda _: lambda: False, cancelled_jobs=set(),
                            _require_connected_mini_nap_quiet=lambda _: None, notify=lambda *_, **__: None)
    def proposal(b, operation, kind, texts, epochs, **kwargs):
        assert b is brain and operation == "data-job"
        assert (kind, texts, epochs, kwargs["learning_rate"]) == ("data", ["first"], 2, .1)
        return {"status": "holdouts-rejected"}
    monkeypatch.setattr(native, "propose_mini_connected_explicit_evolution", proposal)
    wire = {"brainId": "joined", "storagePath": str(tmp_path.resolve()), "jobId": "data-job", "candidateKind": "data",
            "texts": ["first"], "epochs": 2, "learningRate": .1}
    assert route(owner, wire, None) == {"status": "holdouts-rejected"}
    assert calls == [{"allow_load": False, "allow_mini_connected": True}]
    with pytest.raises(RpcFault, match="exact.*source|explicit text"):
        route(owner, {**wire, "latentReplay": True}, None)


def test_connected_latent_candidate_selects_replay_only_not_explicit_chat_text(tmp_path, monkeypatch):
    from omni_core import mini_connected_evolution as native
    brain = SimpleNamespace(brain_id="joined", _mini_connected_mount=object())
    owner = SimpleNamespace(_get=lambda *_args, **_options: brain,
                            _request_cancel_check=lambda _: lambda: False, cancelled_jobs=set(),
                            _require_connected_mini_nap_quiet=lambda _: None, notify=lambda *_, **__: None)
    def proposal(value, operation, kind, texts, epochs, **options):
        assert value is brain and (operation, kind, texts, epochs) == ("replay-job", "substrate", [], 3)
        assert options["latent_replay"] is True and options["learning_rate"] is None
        return {"status": "holdouts-rejected"}
    monkeypatch.setattr(native, "propose_mini_connected_explicit_evolution", proposal)
    wire = {"brainId": "joined", "storagePath": str(tmp_path.resolve()), "jobId": "replay-job", "candidateKind": "substrate",
            "texts": [], "epochs": 3, "latentReplay": True}
    assert Worker.connected_mini_evolution(owner, wire, None) == {"status": "holdouts-rejected"}
    with pytest.raises(RpcFault, match="exact.*source|explicit text"):
        Worker.connected_mini_evolution(owner, {**wire, "learningRate": .01}, None)


def test_explicit_private_training_counts_all_ordered_text_windows_without_nap(monkeypatch):
    from omni_core import mini_connected_evolution as native

    regional = tuple(SimpleNamespace(identity=f"region-{index}", decoder=SimpleNamespace(maximum_forward_tokens=lambda _: 9))
                    for index in range(2))
    hosts = (object(), object())
    binder = SimpleNamespace(_hosts=hosts)
    readout = SimpleNamespace(decoder=SimpleNamespace(regions=regional), memory=SimpleNamespace(
        vector_for_text=lambda _: torch.zeros(8, dtype=torch.float32)), config=SimpleNamespace(max_seq_len=9, learning_rate=.01))
    payer = SimpleNamespace(reserve_ram=lambda *_: nullcontext())
    arm = SimpleNamespace(readout=readout, cortex=binder, training_window=9, require_parent=lambda **_: None)
    rows_list = []
    texts = ("one", "eight---")
    hashes = tuple(digest(text) for text in texts)
    def learn(read, selected, text, cue, limit, steps, stopped, boundary, sha, *, learning_rate):
        assert read is readout and selected is hosts and read._mini_connected_cortex is binder
        assert limit == 9 and steps == 1 and learning_rate == .03 and sha.hex() == digest(text)
        assert tuple(cue.shape) == (8,) and not stopped()
        boundary("configured training")
        rows_list.append(text)
        return {"loss": .5}, 1 + len(text.encode("utf-8")) // 8
    monkeypatch.setattr(native, "_text_objective", learn)
    assert native._train_explicit_texts(arm, payer, texts, hashes, 2, .03, Event().is_set, lambda *_: None) == 6
    assert rows_list == [*texts, *texts]


def test_cold_latent_candidate_must_preserve_the_original_selected_replay_and_validation():
    from omni_core.mini_connected_evolution import latent_evolution_source_sha256
    from omni_core.mini_connected_nap_candidate import _verify_explicit_learner

    stamp, kind, steps, floor, count = digest("selected replay sqlite"), "substrate", 3, 1, 2
    source = latent_evolution_source_sha256(kind, steps, stamp, floor, count)
    original = {"applicationState": {"replay": {"sha256": stamp}}}
    manifest = {"brainId": "joined", "operationId": "replay-job", "originalRootSha256": digest("original root"),
                "architectureSha256": digest("original regions"), "originalParameterSha256": digest("original weights"),
                "candidateParameterSha256": digest("reconstructed adapter"), "captureSha256": source,
                "benchmarkSha256": digest("protected holdouts"), "developmentSha256": digest("independent split")}
    learner = {"format": "omni-mini-connected-latent-learner", "version": 1, "candidate_kind": kind, "brain_id": "joined",
               "operation_id": "replay-job", "root_sha256": manifest["originalRootSha256"],
               "architecture_sha256": manifest["architectureSha256"], "original_parameter_sha256": manifest["originalParameterSha256"],
               "candidate_parameter_sha256": manifest["candidateParameterSha256"], "source_sha256": source,
               "benchmark_sha256": manifest["benchmarkSha256"], "development_sha256": manifest["developmentSha256"],
               "epochs": steps, "optimizer_steps": steps, "replay_state_sha256": stamp, "replay_floor": floor, "replay_records": count,
               "retention_before": .5, "retention_after": .4, "promotion_authorized": False}
    _verify_explicit_learner(learner, manifest, original)
    with pytest.raises(ValueError, match="exact retained latent"):
        _verify_explicit_learner({**learner, "retention_after": .7}, manifest, original)
    with pytest.raises(ValueError, match="exact retained latent"):
        _verify_explicit_learner(learner, manifest, {"applicationState": {"replay": {"sha256": digest("different replay")}}})


def test_latent_source_reads_only_the_root_selected_replay_and_honors_an_exact_cutoff(tmp_path, monkeypatch):
    from omni_core.mini_connected_evolution import _selected_latent_replay
    from omni_core.offload import _tensor_bytes, _tensor_sha256
    from omni_core import unlearning_fence

    root = tmp_path.resolve()
    stage = "mini-connected-state/" + "a" * 32
    engine = root / "engine"
    path = engine / stage / "replay.sqlite3"
    path.parent.mkdir(parents=True)
    old, kept = torch.tensor([3., 4.]), torch.tensor([6., 8.])
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE replay(sequence INTEGER PRIMARY KEY, created_at REAL, sha256 TEXT, dtype TEXT, shape_json TEXT, payload BLOB)")
        db.executemany("INSERT INTO replay VALUES (?, ?, ?, ?, ?, ?)",
                       [(index, 0., _tensor_sha256(row), str(row.dtype), "[2]", _tensor_bytes(row))
                        for index, row in enumerate((old, kept), 1)])
        db.commit()
    stamp = sha256(path.read_bytes()).hexdigest()
    entries = {role: {"path": f"{stage}/{role}.sqlite3", "bytes": path.stat().st_size, "sha256": stamp}
               for role in ("conversation", "replay", "working")}
    mount = SimpleNamespace(request=SimpleNamespace(storage=root), checkpoint=SimpleNamespace(selected_root={"applicationState": entries}))
    brain = SimpleNamespace(config=SimpleNamespace(consolidation_enabled=True))
    policy = SimpleNamespace(reserve_ram=lambda *_: nullcontext())
    cutoff = {"maxSequence": 1, "count": 1, "checkpointSha256": digest("1\0" + _tensor_sha256(old) + "\n")}
    monkeypatch.setattr(unlearning_fence, "require_brain_source_fence", lambda _: {"cutoffs": {"nativeReplay": cutoff}})
    with _selected_latent_replay(brain, mount, policy, lambda: False) as (selected, witness):
        assert len(selected) == 1 and torch.equal(selected[0], kept)
        assert witness == {"replay_state_sha256": stamp, "replay_floor": 1, "replay_records": 1}
    assert sha256(path.read_bytes()).hexdigest() == stamp


def test_retained_source_proof_must_name_one_of_the_exact_trained_texts():
    from omni_core.mini_connected_evolution import checked_retained_evolution_sources, explicit_evolution_source_sha256

    text = digest("owned retained text")
    source = {"id": "original-source", "contentSha256": digest("original imported bytes"), "textSha256": text}
    reviewed = checked_retained_evolution_sources([source], [text])
    expected = digest("\0".join(("omni-mini-connected-evolution-text-v1", "data", "2", text,
                                 "retained-sources", source["id"], source["contentSha256"], text)))
    assert explicit_evolution_source_sha256("data", 2, [text], reviewed) == expected
    with pytest.raises(ValueError, match="exact reviewed text"):
        checked_retained_evolution_sources([source], [digest("changed text")])
    with pytest.raises(ValueError, match="exact reviewed text"):
        checked_retained_evolution_sources([source, source], [text])


def test_architecture_candidate_accepts_only_explicit_positive_depth_append(tmp_path, monkeypatch):
    from omni_core import mini_connected_evolution as native

    brain = SimpleNamespace(brain_id="joined", _mini_connected_mount=object())
    owner = SimpleNamespace(_get=lambda *_args, **_options: brain,
                            _request_cancel_check=lambda _: lambda: False, cancelled_jobs=set(),
                            _require_connected_mini_nap_quiet=lambda _: None, notify=lambda *_, **__: None)
    def proposal(value, operation, kind, texts, epochs, **options):
        assert value is brain and (operation, kind, texts, epochs) == ("depth-job", "architecture", ["original facts"], 1)
        assert options["depth_layers"] == 2 and not options["latent_replay"]
        return {"status": "holdouts-rejected"}
    monkeypatch.setattr(native, "propose_mini_connected_explicit_evolution", proposal)
    wire = {"brainId": "joined", "storagePath": str(tmp_path.resolve()), "jobId": "depth-job", "candidateKind": "architecture",
            "texts": ["original facts"], "epochs": 1, "depthLayers": 2}
    assert Worker.connected_mini_evolution(owner, wire, None) == {"status": "holdouts-rejected"}
    for change in ({"depthLayers": 0}, {"depthLayers": True}, {"candidateKind": "neural"}, {"architectureChange": {"mutation": "resize-width"}}):
        with pytest.raises(RpcFault, match="exact.*source"):
            Worker.connected_mini_evolution(owner, {**wire, **change}, None)


@pytest.mark.parametrize("latent", [False, True])
def test_worker_keeps_router_append_on_its_exact_owned_evolution_source(tmp_path, monkeypatch, latent):
    from omni_core import mini_connected_evolution as native

    brain = SimpleNamespace(brain_id="joined", _mini_connected_mount=object())
    owner = SimpleNamespace(_get=lambda *_args, **kwargs: brain if kwargs == {"allow_load": False, "allow_mini_connected": True} else None,
                            _request_cancel_check=lambda _: lambda: False, cancelled_jobs=set(),
                            _require_connected_mini_nap_quiet=lambda _: None, notify=lambda *_, **__: None)
    texts = [] if latent else ["original facts"]
    def proposal(value, operation, kind, selected, epochs, **options):
        assert (value, operation, kind, selected, epochs) == (brain, "router-job", "architecture", texts, 1)
        assert options["router_neurons"] == 3 and options["latent_replay"] is latent
        return {"status": "holdouts-rejected"}
    monkeypatch.setattr(native, "propose_mini_connected_explicit_evolution", proposal)
    wire = {"brainId": "joined", "storagePath": str(tmp_path.resolve()), "jobId": "router-job", "candidateKind": "architecture",
            "texts": texts, "epochs": 1, "routerNeurons": 3, **({"latentReplay": True} if latent else {})}
    assert Worker.connected_mini_evolution(owner, wire, None) == {"status": "holdouts-rejected"}
    for change in ({"routerNeurons": 0}, {"routerNeurons": True}, {"depthLayers": 2}, {"expertCount": 1}):
        with pytest.raises(RpcFault, match="exact.*source"):
            Worker.connected_mini_evolution(owner, {**wire, **change}, None)


def test_cold_depth_evaluation_cannot_select_a_different_original_region(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from omni_core import mini_connected_sources, mini_application_checkpoint, mini_adaptive_application
    from omni_core.mini_connected_nap_candidate import _checked_candidate_depth
    from omni_core.mini_connected_depth_growth_state import advance_mini_connected_depth_growth

    parents = (digest("one layer"), digest("deep original"))
    retained = (1, 3)
    descriptor = {"regions": [{"rootSha256": generation, "sourceId": str(index), "path": str(index)}
                            for index, generation in enumerate(parents)]}
    @contextmanager
    def record(folder, *_args):
        index = int(folder.name)
        yield {"brain_id": str(index)}, parents[index]
    monkeypatch.setattr(mini_connected_sources, "_record", record)
    monkeypatch.setattr(mini_application_checkpoint, "_read_mini_application_selection", lambda folder, _: (
        SimpleNamespace(n_layers=retained[int(folder.name)], native_architecture={"runtimeProfile": "original"}), None, None, None))
    monkeypatch.setattr(mini_adaptive_application, "mini_born_plan", lambda config: config.n_layers)
    selected = advance_mini_connected_depth_growth(None, parents, retained, 2)
    assert _checked_candidate_depth(tmp_path, {}, {"depthGrowth": selected}, descriptor, 2, None, None) == (1, (3, "original", 5))
    with pytest.raises(ValueError, match="exactly.*depth append"):
        _checked_candidate_depth(tmp_path, {}, {"depthGrowth": {**selected, "regionIndex": 0}}, descriptor, 2, None, None)


def test_evolution_expert_births_use_real_regional_frontiers_and_not_forged_replay():
    from omni_core import mini_connected_evolution as native
    from omni_core.mini_connected_expert_growth_state import empty_mini_connected_expert_growth, advance_mini_connected_expert_growth

    retained = (2, 1)
    old = advance_mini_connected_expert_growth(empty_mini_connected_expert_growth((digest("a"), digest("b")), retained), novelty_streak=2)
    helper = getattr(native, "planned_evolution_expert_growth", None)
    assert callable(helper), "No detached native Evolution expert frontier is available"
    original, source = digest("selected original"), digest("eligible training source")
    result = helper(old, "expert-evolution", original, source, 3)
    assert result.retained_counts == retained and result.current_counts == (3, 3) and result.novelty_streak == 2
    assert [(index, ordinal) for index, ordinal, _ in result.births] == [(1, 1), (0, 2), (1, 2)]
    assert result.births[0][2] == digest("\0".join(("omni-mini-connected-evolution-expert-v1", "expert-evolution",
                                                    original, source, "0", "1", "1")))


def test_cold_expert_candidate_rejects_unrelated_or_reordered_birth_evidence(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from omni_core import mini_connected_sources, mini_application_checkpoint, mini_adaptive_application
    from omni_core.mini_connected_nap_candidate import _checked_candidate_experts
    from omni_core.mini_connected_evolution import planned_evolution_expert_growth
    from omni_core.mini_connected_expert_growth_state import empty_mini_connected_expert_growth

    counts = (2, 1)
    parents = (digest("two experts"), digest("one expert"))
    descriptor = {"regions": [{"rootSha256": generation, "sourceId": str(index), "path": str(index)}
                            for index, generation in enumerate(parents)]}
    @contextmanager
    def record(folder, *_args):
        index = int(folder.name)
        yield {"brain_id": str(index), "experts": counts[index]}, parents[index]
    monkeypatch.setattr(mini_connected_sources, "_record", record)
    monkeypatch.setattr(mini_connected_sources, "_retained_expert_count", lambda value: value["experts"])
    monkeypatch.setattr(mini_application_checkpoint, "_read_mini_application_selection", lambda folder, _: (
        SimpleNamespace(n_layers=4 + int(folder.name), native_architecture={"runtimeProfile": "retained"}), None, None, None))
    monkeypatch.setattr(mini_adaptive_application, "mini_born_plan", lambda config: config.n_layers)
    learner = {"operation_id": "expert-job", "root_sha256": digest("root"), "source_sha256": digest("texts"), "expert_additions": 2}
    selected = planned_evolution_expert_growth(empty_mini_connected_expert_growth(parents, counts), learner["operation_id"],
                                               learner["root_sha256"], learner["source_sha256"], 2).to_wire()
    policy = SimpleNamespace(reserve_ram=lambda *_: nullcontext())
    assert _checked_candidate_experts(tmp_path, {}, {"expertGrowth": selected}, descriptor, learner, policy, None) == {
        0: (1, (4, "retained", 3)), 1: (1, (5, "retained", 2))}
    altered = {**selected, "births": list(reversed(selected["births"]))}
    with pytest.raises(ValueError, match="precisely.*ordered"):
        _checked_candidate_experts(tmp_path, {}, {"expertGrowth": altered}, descriptor, learner, policy, None)
