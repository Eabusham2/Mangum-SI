"""Selected Mini idle source and measured-rest boundary, without a model."""
from contextlib import nullcontext
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch

from omni_core.conversation_ledger import NeuralConversationLedger
from omni_core.offload import MIB, ResourcePolicy
from omni_core.vsa import HypervectorSpace


_OWNER = "joined-mini"
_TURN = "selected-human-turn"
_HUMAN = "saved-human-message"
_STAMP = "2026-11-27T19:20:00Z"
_TEXT = "A sealed native episode."
_INPUT = sha256(_TEXT.encode()).hexdigest()
_TRACE = sha256((_OWNER + "\0" + _TURN + "\0accepted-input-v1").encode()).hexdigest()
_REGIONS = ("mini-region-0", "mini-region-1")
_SOURCES = ("original-left", "original-right")
_ASSEMBLIES = ("1" * 24, "2" * 24)


@pytest.fixture
def tape(tmp_path):
    policy = ResourcePolicy(tmp_path, shared_resource_owner_id=_OWNER, shared_storage_pool_bytes=64 * MIB,
        hardware_tier="micro", execution_device="cpu", include_accelerator_memory=False)
    ledger = NeuralConversationLedger(tmp_path / "conversation.sqlite3", _OWNER)
    try:
        yield ledger, policy
    finally:
        ledger.close()


def _message():
    return {"id": _HUMAN, "role": "human", "turn_id": _TURN, "created_at": _STAMP,
        "attention_epoch": 7, "content": _TEXT, "input_accepted_before_reply": True}


def _acceptance():
    return {"id": _TRACE, "kind": "chat-input-accepted", "created_at": _STAMP, "attention_epoch": 7,
        "inputAccepted": {"turnId": _TURN, "inputSha256": _INPUT, "humanMessageId": _HUMAN,
            "afterimageId": "", "createdAt": _STAMP, "attentionEpoch": 7, "committed": True,
            "miniRegionalAdmissions": [{"regionId": region, "assemblyId": f"{region}/{key}"}
                for region, key in zip(_REGIONS, _ASSEMBLIES, strict=True)]}}


@pytest.mark.parametrize("case", ["native", "missing", "passive", "different-message", "excluded", "wrong-region"])
def test_idle_rest_only_borrows_the_exact_selected_native_admission(tape, monkeypatch, case):
    from omni_core import mini_connected_idle_rehearsal as idle

    ledger, policy = tape
    brain = SimpleNamespace(brain_id=_OWNER, resource_policy=policy, decoder=SimpleNamespace(regions=(object(), object())))
    monkeypatch.setattr(idle, "source_blocked", lambda _, **refs: case == "excluded" and ("trace:" + _TRACE) in refs["logical_ids"])
    message, trace = _message(), _acceptance()
    ledger.append("message", [message])
    if case == "passive":
        trace["historicalOnly"] = True
    if case == "different-message":
        trace["inputAccepted"]["humanMessageId"] = "someone-else"
    if case == "wrong-region":
        trace["inputAccepted"]["miniRegionalAdmissions"][1]["regionId"] = _REGIONS[0]
    if case != "missing":
        ledger.append("trace", [trace])
    if case == "wrong-region":
        with pytest.raises(ValueError, match="regional"):
            idle._sealed_idle_rest_source(brain, ledger, 1 << 20, message, _TURN, _INPUT, lambda: False)
    else:
        exact = idle._sealed_idle_rest_source(brain, ledger, 1 << 20, message, _TURN, _INPUT, lambda: False)
        if case == "native":
            assert exact.trace_key == "trace:" + _TRACE
            assert exact.trace_digest == ledger.entry_reference("trace", _TRACE)["sourceDigest"]
            assert exact.admissions == tuple(zip(_REGIONS, (f"{r}/{a}" for r, a in zip(_REGIONS, _ASSEMBLIES)), strict=True))
        else:
            assert exact is None


def test_idle_rest_measures_native_owner_evidence_and_passes_it_to_the_same_effect_boundary(tape, monkeypatch):
    from omni_core import mini_connected_idle_rehearsal as idle, mini_connected_lifecycle_runtime as lifecycle

    _, policy = tape
    parts = (torch.tensor([1., 0.]), torch.tensor([0., 1.]))
    regions = tuple(SimpleNamespace(identity=SimpleNamespace(region_id=region, parent_id=owner),
        config=SimpleNamespace(vsa_dim=2)) for region, owner in zip(_REGIONS, _SOURCES, strict=True))
    memories = tuple(SimpleNamespace(_operation=nullcontext(), _pending=None, assembly_by_id={local: {"id": local}},
        space=SimpleNamespace(similarity=HypervectorSpace.similarity),
        _iter_assembly_activities=lambda: iter((("alternative", torch.tensor([1., 0.])),))) for local in _ASSEMBLIES)
    routed = torch.tensor([[.2, .3, .4, .5]])
    spiking = {"regions": ({"regionId": _REGIONS[0], "spike_rate": .25}, {"regionId": _REGIONS[1], "spike_rate": .5})}
    events = []

    def route(idea, **options):
        assert torch.equal(idea, torch.tensor([[.1, .2, .3, .4]]))
        assert options == {"steps": 4, "learn": False, "threshold_offset": (.125, .375)}
        return routed, spiking

    def settle(owner, admitted, experience, **options):
        assert owner is brain
        events.append((admitted, experience, options))
        return ({"regionId": _REGIONS[0], "cycle": 12},)

    brain = SimpleNamespace(resource_policy=policy, config=SimpleNamespace(spiking_dynamics=True),
        decoder=SimpleNamespace(regions=regions), memory=SimpleNamespace(iter_memories=lambda: zip(_REGIONS, memories)),
        _mini_connected_cortex=SimpleNamespace(widths=(2, 2), vsa_widths=(2, 2), route=route))
    monkeypatch.setattr(lifecycle, "settle_regional_admissions", settle, raising=False)
    source = idle._IdleRestSource("trace:" + _TRACE, "7" * 64,
        tuple((region, f"{region}/{local}") for region, local in zip(_REGIONS, _ASSEMBLIES, strict=True)))
    admitted = idle._idle_rest_admissions(brain, source, torch.cat(parts), lambda: False)
    measured = ((torch.tensor([[.1, .2]]), .125), (torch.tensor([[.3, .4]]), .375))
    boundary = lambda: None
    assert idle._settle_idle_rehearsal_rest(brain, admitted, measured, .25, boundary, lambda: False) == (
        {"regionId": _REGIONS[0], "cycle": 12},)
    assert len(events) == 1
    observed, experience, options = events[0]
    assert observed == tuple({"regionId": region, "sourceParentId": owner, "assembly_id": f"{region}/{assembly}", "novelty": novelty}
        for region, owner, assembly, novelty in zip(_REGIONS, _SOURCES, _ASSEMBLIES, (0., 1.), strict=True))
    assert experience["idea"] is routed and experience["spiking"] is spiking and experience["training"] == {"loss": .25}
    assert options["resting"] is True and options["source"] == "rest" and options["importance"] == .7


def test_measured_idle_rest_is_selected_once_with_the_rehearsal_root(tmp_path, monkeypatch):
    from contextlib import closing
    import json

    from omni_core import mini_connected_idle_rehearsal as idle, mini_connected_lifecycle_runtime as lifecycle
    from omni_core.memory_lifecycle import OrganicMemoryLifecycle
    from omni_core.mini_connected_application_state import (_open_application_stores, _open_mini_connected_genesis_stores,
        _open_completed_turn_image, save_application_state)
    from omni_core.mini_connected_lifecycle_store import LifecycleScope, read_regional_lifecycles, write_regional_lifecycles
    from tests.engine.test_mini_connected_merge_banks import _layout
    from tests.engine.test_mini_connected_merge_resident import _select

    engine = tmp_path / _OWNER / "engine"
    scratch = engine / ".mini-assembly-fixture"
    scratch.mkdir(parents=True)
    policy = ResourcePolicy(tmp_path, shared_resource_owner_id=_OWNER, shared_storage_pool_bytes=64 * MIB,
        hardware_tier="micro", execution_device="cpu", include_accelerator_memory=False)
    descriptor = _layout(_OWNER, list(zip(_SOURCES, (2, 2))))
    scopes = tuple(LifecycleScope(region["sourceId"], region["rootSha256"], region["dModel"]) for region in descriptor["regions"])
    with _open_mini_connected_genesis_stores(engine.parent, scratch / "initial", policy) as stores:
        stores.conversation_ledger.append("message", [_message()])
        stores.conversation_ledger.append("trace", [_acceptance()])
        write_regional_lifecycles(stores.paged_working_memory, {scopes[0]: OrganicMemoryLifecycle(cycle=9, settled_rest_cycles=9)})
        first = save_application_state(engine, stores, policy, None)
    _, original, original_sha = _select(engine, descriptor, first)
    signs = SimpleNamespace(_name="memory_bridge", _publication=SimpleNamespace(digests=("before",)))
    hosts = [SimpleNamespace(forest=SimpleNamespace(owners=lambda: (signs,))) for _ in scopes]
    regions = tuple(SimpleNamespace(identity=SimpleNamespace(region_id=key, parent_id=scope.source_id),
        config=SimpleNamespace(idea_dim=2, vsa_dim=2, seed=0)) for key, scope in zip(_REGIONS, scopes, strict=True))
    memories = tuple(SimpleNamespace(_operation=nullcontext(), _pending=None, assembly_by_id={local: {"id": local}},
        space=SimpleNamespace(similarity=HypervectorSpace.similarity), _iter_assembly_activities=lambda: iter(())) for local in _ASSEMBLIES)
    events = []

    def rehearse(_host, _region, piece, _owners, _seed, boundary, *, retain_rest):
        boundary()
        assert retain_rest is True
        return {"loss": .25, "reconstructionLoss": .2, "temporalLoss": .1}, (piece.reshape(1, -1), .25)

    def read_route(cue, **kwargs):
        events.append("private-route")
        assert kwargs["learn"] is False and torch.equal(cue, torch.tensor([[1., 0., 0., 1.]]))
        return cue, {"regions": tuple({"regionId": key, "spike_rate": .5} for key in _REGIONS)}

    def settle(brain, admitted, experience, **options):
        assert options["resting"] is True and len(admitted) == 2 and len(experience["spiking"]["regions"]) == 2
        events.append("settled")
        state = brain._mini_connected_regional_lifecycles[scopes[0]]
        state.cycle += 1
        state.settled_rest_cycles += 1
        return ({"regionId": _REGIONS[0], "cycle": state.cycle},)

    with _open_application_stores(engine, scratch / "working", policy, first) as stores:
        def commit(_worker, brain, operation, **_):
            assert brain.conversation.entry_reference("trace", operation) is not None
            write_regional_lifecycles(stores.paged_working_memory, brain._mini_connected_regional_lifecycles)
            selected = save_application_state(engine, stores, policy, None)
            _, raw, mount.root_sha256 = _select(engine, descriptor, selected)
            mount.checkpoint.selected_root = json.loads(raw)
            events.append("selected")

        mount = SimpleNamespace(root_sha256=original_sha, retiring=False, request=SimpleNamespace(worker=object()),
            checkpoint=SimpleNamespace(selected_root=json.loads(original)), require_checkpoint_authority=lambda *_: None,
            commit_checkpoint=commit)
        brain = SimpleNamespace(brain_id=_OWNER, resource_policy=policy, engine_path=engine,
            decoder=SimpleNamespace(regions=regions), config=SimpleNamespace(spiking_dynamics=True),
            conversation=stores.conversation_ledger, counters={"training_steps": 0}, _attention_epoch=lambda: 7,
            memory=SimpleNamespace(dimensions=4, iter_memories=lambda: zip(_REGIONS, memories),
                vector_for_text=lambda text: torch.tensor([1., 0., 0., 1.]) if text == _TEXT else pytest.fail("invented text")),
            _mini_connected_cortex=SimpleNamespace(widths=(2, 2), vsa_widths=(2, 2), route=read_route),
            _mini_connected_regional_lifecycles={scopes[0]: OrganicMemoryLifecycle(cycle=9, settled_rest_cycles=9)},
            _check_neural_learning_boundary=lambda *_: None)
        monkeypatch.setattr(idle, "_mounted_graph", lambda _: (mount, hosts))
        monkeypatch.setattr(idle, "_open_selected_completed_turn_ledger", lambda _: _open_completed_turn_image(
            engine, _OWNER, mount.checkpoint.selected_root, policy, None))
        monkeypatch.setattr(idle, "_rehearse_region", rehearse)
        monkeypatch.setattr(lifecycle, "settle_regional_admissions", settle)
        out = idle.rehearse_connected_mini_idle(brain, lambda: False)
        assert out["regionalLifecycles"] == [{"regionId": _REGIONS[0], "cycle": 10}]
        assert out["beforeRootSha256"] == original_sha and out["afterRootSha256"] != original_sha
        assert idle.rehearse_connected_mini_idle(brain, lambda: False) is None

    selected = mount.checkpoint.selected_root["applicationState"]["working"]
    from omni_core.mini_connected_merge_working import _working_image

    with _working_image(engine, _OWNER, selected, policy, None) as database:
        assert read_regional_lifecycles(database, scopes, policy=policy, extent=selected["bytes"])[scopes[0]].cycle == 10
    assert events == ["private-route", "settled", "selected"]
