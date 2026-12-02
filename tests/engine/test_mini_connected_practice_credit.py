"""Real tiny LittleBit owners and stock joined heads; no brain/model construction."""
import math
from types import MethodType, SimpleNamespace

import pytest
import torch
from torch import nn

from omni_core import autonomous_practice_policy as practice
from omni_core import autonomous_practice_tasks as tasks
from omni_core.basic_table_layout import BasicTableDeclaration
from omni_core.connected_regions import ConnectedArgumentHead, ConnectedToolRouteHead
from omni_core.mini_connected_cortex import MiniConnectedCortex
from omni_core.mini_connected_decoder import MiniConnectedDecoder, _REGIONAL_HOSTS
from omni_core.mini_connected_links import MiniConnectedLinks, _BANKS, _ISSUER, _LinkBinding
from omni_core.mini_connected_nap_teacher import _Readout, _TeacherLifetime
from omni_core.mini_littlebit import MiniLayout
from omni_core.mini_littlebit_learning import MiniQATLinear, MiniQATPath
from omni_core.mini_littlebit_state import freeze_mini_training_state
from omni_core.mini_native_linear import MiniNativeLinear, _KEY
from omni_core.mini_native_tables import MiniNativeEmbedding
from omni_core.mini_paged_owner import MiniPagedProjection
from omni_core.model import ActionArgumentHead, ToolRouteHead
from omni_core.nap_sampling import _private_read
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import GIB, MIB, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionPager


@pytest.fixture
def issued_graph(tmp_path, monkeypatch):
    monkeypatch.setattr(ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _: GIB))
    policy = ResourcePolicy(tmp_path, ram_reserve_bytes=MIB, disk_reserve_bytes=GIB,
        shared_storage_pool_bytes=16 * MIB, shared_ledger=SharedResourceLedger(tmp_path / "quota.sqlite3"),
        execution_device="cpu")
    pagers = tuple(NativeCorePager(tmp_path / str(index), cpu_hot_bytes=2 * MIB, resource_policy=policy)
        for index in range(3))
    working = WorkingAttentionPager(tmp_path / "context", resident_budget_bytes=MIB,
        scratch_budget_bytes=MIB, device_tile_budget_bytes=MIB, page_tokens=8, resource_policy=policy)
    generator = torch.Generator().manual_seed(31)

    def linear(pager, name, cols, rows, bias=False, bias_values=None):
        layout = MiniLayout(rows, cols, (2,))
        path = MiniQATPath(torch.full((rows,), .25), torch.full((cols,), .25), torch.full((2,), .25),
            torch.randn((rows, 2), generator=generator) * .25, torch.randn((2, cols), generator=generator) * .25)
        state = MiniQATLinear(path, bias=(torch.zeros(rows) if bias_values is None else bias_values) if bias else None)
        owner = MiniPagedProjection(pager, name=name, layout=layout, has_bias=bias,
            streams=freeze_mini_training_state(layout, state))
        return MiniNativeLinear(_KEY, owner, pager, (cols, rows, bias))

    def region(index, pager, width):
        model, region = nn.Module(), nn.Module()
        region.decoder = model
        for field in ("memory_bridge", "idea_adapter", "router", "liquid", "modalities"):
            setattr(region, field, nn.Module())
        route = ToolRouteHead.__new__(ToolRouteHead)
        nn.Module.__init__(route)
        route.internal_query = linear(pager, "decoder.tool_route_head.internal_query", width, width, True)
        route.candidate = linear(pager, "decoder.tool_route_head.candidate", 1024, width)
        route.register_buffer("null_features", ToolRouteHead.encode("<no-action>"))
        route.register_buffer("route_keys", torch.empty(0, 32, dtype=torch.uint8))
        route.register_buffer("route_features", torch.empty(0, 1024))
        for field in ("training_steps", "internal_training_steps", "experience_updates"):
            route.register_buffer(field, torch.tensor(0))
        model.tool_route_head = route
        model.action_argument_head = argument = ActionArgumentHead.__new__(ActionArgumentHead)
        nn.Module.__init__(argument)
        argument.dimensions = width
        for field in ("training_steps", "grounded_steps"):
            argument.register_buffer(field, torch.tensor(0))
        argument.register_buffer("route_keys", torch.empty(0, 32, dtype=torch.uint8))
        argument.register_buffer("grounded_route_updates", torch.empty(0, dtype=torch.long))
        argument.condition = linear(pager, "decoder.action_argument_head.condition", 1024 + width, width, True)
        argument.transition = linear(pager, "decoder.action_argument_head.transition", 2 * width, width, True)
        # Distinct frozen regional logits meaningfully change the joined loss.
        biases = torch.linspace(-1., 1., 257) * index
        argument.output = linear(pager, "decoder.action_argument_head.output", width, 257, True, biases)
        embedding = "decoder.action_argument_head.token_embedding"
        argument.token_embedding = MiniNativeEmbedding(linear(pager, embedding + ".owner", width, 258).owner,
            BasicTableDeclaration(embedding, "embedding", 258, width, .025))
        owners = tuple(item for item in model.modules() if type(item) is MiniPagedProjection)
        return region, SimpleNamespace(forest=region, memory=SimpleNamespace(pager=pager), owners=lambda: owners)

    try:
        widths = (2, 3)
        paired = tuple(region(index, pagers[index], width) for index, width in enumerate(widths))
        regions, hosts = tuple(zip(*paired, strict=True))
        descriptor = {"sha256": "a" * 64, "regions": [{"dModel": width} for width in widths]}
        root = {"architectureSha256": descriptor["sha256"]}
        links_pager = pagers[-1]
        bridge = {}
        for source, target in ((0, 1), (1, 0)):
            name = f"r{source}_to_r{target}"
            bridge[name] = linear(links_pager, "decoder.action_argument_head.transition.exchange.bridges." + name,
                widths[source], widths[target])
        selector = linear(links_pager, "modalities.encoder_selector", 5, 2)
        links = MiniConnectedLinks(_ISSUER, descriptor, {"regional-recall": {}, "action-argument": bridge,
            "workspace": {}, "cortical": {}, "modality-selector": {"modality_selector": selector}})
        link_views = {**{"argument_exchange.bridges." + name: view for name, view in bridge.items()},
            "modality_selector": selector}
        _BANKS[links] = _LinkBinding(links_pager, tmp_path, descriptor["sha256"], widths,
            tuple((path, view, view.owner, view.owner._name, view.owner.layout, view.has_bias)
                for path, view in link_views.items()), selector)

        decoder = MiniConnectedDecoder.__new__(MiniConnectedDecoder)
        nn.Module.__init__(decoder)
        decoder.config = SimpleNamespace(max_seq_len=32, vocab_size=259)
        decoder.regions, decoder.widths = nn.ModuleList(regions), widths
        decoder.tool_route_head = ConnectedToolRouteHead(regions, widths)
        decoder.action_argument_head = ConnectedArgumentHead(regions, widths, exchange=links.argument_exchange)
        decoder.working_attention_pager = working
        decoder.eval()
        _REGIONAL_HOSTS[decoder] = (descriptor["sha256"], links, hosts)

        # The sole substituted compute operation is the feature backbone. All
        # joined decisions, links, packed reads and native publication are real.
        def features(_self, ids):
            value = ids.float() / 259.
            return {"hidden": torch.stack((value, 1. - value, value + .2, value - .3, .5 - value), -1)}
        decoder.forward = MethodType(features, decoder)
        decoder._generation_signature = lambda _cue, learned_only=False: ("tiny-feature-fixture",)

        cortex = MiniConnectedCortex.__new__(MiniConnectedCortex)
        cortex._hosts, cortex._descriptor = hosts, descriptor
        cortex._decoder, cortex._links = lambda: decoder, lambda: links
        cortex.learned_checksum = lambda: "b" * 64
        readout = _Readout(decoder, policy, 32)
        readout.working_attention_pager = working
        scratch = tmp_path / ".mini-connected-nap-evolution-candidate-fixture"
        scratch.mkdir()
        base = SimpleNamespace(decoder=nn.Module(), working_attention_pager=object(), config=decoder.config,
            brain_id="tiny-joined-brain", conversation=object(), resource_policy=policy)
        base.decoder.native_core_pager = object()
        mount = SimpleNamespace(checkpoint=SimpleNamespace(decoder=base.decoder, links=object(), selected_root=root))
        lifetime = _TeacherLifetime(base, mount,
            tuple(SimpleNamespace(memory=SimpleNamespace(pager=object())) for _ in hosts), "test-operation",
            SimpleNamespace(root_sha256="c" * 64, parameter_sha256="b" * 64,
                architecture_sha256=descriptor["sha256"]), lambda: False)
        stat = scratch.stat()
        lifetime.readout, lifetime.checkpoint, lifetime.cortex = readout, SimpleNamespace(
            decoder=decoder, links=links, selected_root=root, suspended_clock=None), cortex
        lifetime.work_directory, lifetime.work_identity = scratch, (stat.st_dev, stat.st_ino)
        lifetime.require_parent = lambda **_kwargs: descriptor
        yield lifetime, (*hosts[0].owners(), *hosts[1].owners(), *(view.owner for view in link_views.values()))
    finally:
        working.close()
        for pager in reversed(pagers):
            pager.close()


def _reference_transition_bias(decoder, conditioning, schema, record, region_index):
    """Independent tiny dense derivative; never used by the native learner."""
    widths, joined = decoder.widths, decoder.action_argument_head
    arguments = tuple(region.decoder.action_argument_head for region in decoder.regions)
    local = tuple((head.transition, head.output) for head in arguments)
    links = joined.transition.exchange.bridges
    layers = {view for roles in local for view in roles} | set(links.values())
    packed = {}
    with torch.no_grad():
        for view in layers:
            with view.owner.inference(pager=view._pager) as snapshot:
                # Only the test's tiny independent linear map is materialized.
                matrix = torch.tensor([snapshot.projection.forward(row.tolist())
                    for row in torch.eye(view.in_features)]).T
                packed[view] = (matrix, None if snapshot.bias is None else torch.tensor(snapshot.bias))
        tokens = tuple(joined.token_embedding(torch.tensor([previous])).split(widths, -1)
            for previous in (joined.start_id, *record["argumentTokens"][:-1]))
        initial = torch.tanh(joined.condition(torch.cat((conditioning, schema), -1))).split(widths, -1)

    def linear(view, value, bias=None):
        matrix, native_bias = packed[view]
        return torch.nn.functional.linear(value, matrix, native_bias if bias is None else bias)

    def differentiate(freeze_cross_region_input):
        bias = torch.zeros(widths[region_index], requires_grad=True)
        states = initial
        losses = []
        for index, embedded in enumerate(tokens):
            next_states = tuple(linear(roles[0], torch.cat((part, token), -1), bias if region == region_index else None)
                for region, (roles, part, token) in enumerate(zip(local, states, embedded, strict=True)))
            states = tuple(torch.tanh(value + sum(linear(links[f"r{source}_to_r{target}"],
                other.detach() if freeze_cross_region_input else other)
                for source, other in enumerate(next_states) if source != target))
                for target, value in enumerate(next_states))
            logits = sum(linear(roles[1], value) for roles, value in zip(local, states, strict=True)) / math.sqrt(len(local))
            losses.append(-practice._log_probability(logits[0], record["argumentTokens"][index],
                tuple(record["argumentMasks"][index]), record["temperature"]))
        return torch.autograd.grad(sum(losses), bias)[0]

    return differentiate(False), differentiate(True)


def test_connected_credit_uses_joined_decisions_and_only_the_issued_region(issued_graph, tmp_path, monkeypatch):
    from omni_core import mini_connected_practice_credit as credit

    lifetime, owners = issued_graph
    before = {owner: owner._publication for owner in owners}
    contract = tasks.create_owner_practice_contract(22, "owner-joined-copy", {
        "instruction": "Write ABC in o.txt.", "inputs": {}, "expectedOutputs": {"o.txt": "ABC"}})
    observed_joined_logits = []
    with torch.inference_mode(), credit.connected_mini_practice_scope(lifetime, 0, can_learn=True) as readout:
        with practice.PracticePolicySession(readout, tasks.practice_routes(contract), seed=14, max_argument_bytes=64) as session:
            with tasks.PracticeAttempt(tmp_path / "success", contract, readout.resource_policy,
                    policy_identity=session.policy_sha256, decision_validator=session.validate_decision) as attempt:
                write_route = 1 + next(index for index, item in enumerate(session.routes) if item["action"] == "write")
                for turn, draws in enumerate(((write_route, *b'{"content":"ABC","path":"o.txt"}', 256), (0,))):
                    draws = iter(draws)
                    def choose(logits, mask, temperature, _generator):
                        token = next(draws)
                        observed_joined_logits.append(logits.detach().clone())
                        return token, float(practice._log_probability(logits, token, mask, temperature).detach())
                    with monkeypatch.context() as control:
                        control.setattr(practice, "_sample", choose)
                        decision = session.sample((1, 65), turn_id=str(turn), guide_tokens=(140,))
                    attempt.execute(decision.action, decision=decision)
                outcome = attempt.verification()
                assert outcome.evidence()["strictSuccess"]
                first = session.decisions[0]
                record = first.evidence()
                _session, _record, state, public_state, schema = practice._DECISIONS[first]
                assert record["featureSha256"] != record["publicFeatureSha256"]
                with torch.inference_mode(False):
                    with _private_read(readout):
                        head = readout.decoder.action_argument_head
                        prefixes = torch.tensor([[head.start_id, *record["argumentTokens"][:-1]]])
                        expected_logits = head(state, schema, prefixes)[0]
                        public_logits = head(public_state, schema, prefixes)[0]
                        public_route_logits = readout.decoder.tool_route_head.forward_internal(public_state, session.features)[0]
                    assert torch.equal(expected_logits, torch.stack(observed_joined_logits[1:-1]))
                    expected_loss = -sum(float(practice._log_probability(public_logits[i], token,
                        tuple(record["argumentMasks"][i]), session.temperature))
                        for i, token in enumerate(record["argumentTokens"]))
                    expected_loss -= sum(float(practice._log_probability(public_route_logits, selected,
                        tuple(record["routeMask"]), session.temperature)) for selected in (write_route, 0))
                    expected_bias_grad, truncated_bias_grad = _reference_transition_bias(readout.decoder, public_state, schema, record, 0)
                    assert not torch.allclose(expected_bias_grad, truncated_bias_grad, atol=1.e-6, rtol=1.e-5)
                with pytest.raises(ValueError, match="cannot reinforce private guidance"):
                    practice.learn_practice_episodes(((session, outcome, "reinforce"),), learning_rate=.05)
                assert all(owner._publication is before[owner] for owner in owners)
                result = practice.learn_practice_episodes(((session, outcome, "verified-replay"),), learning_rate=.05)
    assert result["nativeUpdate"]["applied"]
    records = result["episodes"][0]["decisionEvidence"]
    assert all(len(item["connectedActivitySha256"]) == 64 for item in records)
    # Guided execution receives credit only on the full joined public replay.
    assert result["nativeUpdate"]["loss"] == pytest.approx(expected_loss, abs=1e-5)
    assert observed_joined_logits[1].numel() == 257
    changed = {owner for owner in owners if owner._publication is not before[owner]}
    assert changed
    assert all(owner in lifetime.cortex._hosts[0].owners() for owner in changed)
    assert all(owner._publication.revision == before[owner].revision + 1 for owner in changed)
    assert any(owner._name == "decoder.action_argument_head.output" for owner in changed)
    transition = lifetime.checkpoint.decoder.regions[0].decoder.action_argument_head.transition
    with torch.enable_grad(), transition.owner.update(pager=transition._pager,
            expected_revision=transition.owner.revision) as readback:
        assert torch.allclose(readback.training_state.bias, -.05 * expected_bias_grad, atol=1.e-6, rtol=1.e-5)


def test_unissued_format9_decoder_cannot_open_practice(issued_graph):
    lifetime, _ = issued_graph
    routes = ({"toolId": "fixture", "action": "write", "inputSchema": {
        "type": "object", "properties": {}, "additionalProperties": False, "required": []}},)
    with pytest.raises(ValueError, match="issued.*(private|readout)"):
        practice.PracticePolicySession(lifetime.readout, routes, seed=1)


def test_connected_credit_cancellation_before_group_exit_preserves_every_seal(issued_graph, tmp_path, monkeypatch):
    from omni_core import mini_connected_practice_credit as credit, mini_curriculum_heads

    lifetime, owners = issued_graph
    before = {owner: owner._publication for owner in owners}
    contract = tasks.create_owner_practice_contract(22, "owner-cancelled-write", {
        "instruction": "Write A in o.txt.", "inputs": {}, "expectedOutputs": {"o.txt": "A"}})
    stopped = False
    publish = mini_curriculum_heads._publish

    def cancel_after_stage(updates, changed):
        nonlocal stopped
        assert changed
        publish(updates, changed)
        stopped = True

    lifetime.stopped = lambda: stopped
    with credit.connected_mini_practice_scope(lifetime, 0, can_learn=True) as readout:
        with practice.PracticePolicySession(readout, tasks.practice_routes(contract), seed=14, max_argument_bytes=48) as session:
            with tasks.PracticeAttempt(tmp_path / "stop", contract, readout.resource_policy,
                    policy_identity=session.policy_sha256, decision_validator=session.validate_decision) as attempt:
                route = 1 + next(index for index, item in enumerate(session.routes) if item["action"] == "write")
                for turn, draws in enumerate(((route, *b'{"content":"A","path":"o.txt"}', 256), (0,))):
                    draws = iter(draws)
                    def choose(logits, mask, temperature, _generator):
                        token = next(draws)
                        return token, float(practice._log_probability(logits, token, mask, temperature).detach())
                    with monkeypatch.context() as control:
                        control.setattr(practice, "_sample", choose)
                        decision = session.sample((1, 65), turn_id=str(turn))
                    attempt.execute(decision.action, decision=decision)
                outcome = attempt.verification()
                assert outcome.evidence()["strictSuccess"]
                monkeypatch.setattr(mini_curriculum_heads, "_publish", cancel_after_stage)
                with pytest.raises(InterruptedError, match="stopped before native publication"):
                    practice.learn_practice_episodes(((session, outcome, "reinforce"),), learning_rate=.05)
    assert stopped
    assert all(owner._publication is before[owner] for owner in owners)


def test_changed_frozen_region_rejects_a_stale_joined_policy_session(issued_graph):
    from omni_core import mini_connected_practice_credit as credit

    lifetime, _owners = issued_graph
    routes = ({"toolId": "fixture", "action": "write", "inputSchema": {
        "type": "object", "properties": {}, "additionalProperties": False, "required": []}},)
    with credit.connected_mini_practice_scope(lifetime, 0) as readout:
        with practice.PracticePolicySession(readout, routes, seed=1, max_argument_bytes=16) as session:
            frozen = readout.decoder.regions[1].decoder.action_argument_head.output
            with torch.enable_grad(), frozen.owner.update(pager=frozen._pager,
                    expected_revision=frozen.owner.revision) as fixture_source_change:
                with torch.no_grad():
                    fixture_source_change.training_state.bias.add_(.01)
                fixture_source_change.publish()
            with pytest.raises(ValueError, match="unchanged sampled policy"):
                session.sample((1, 65), turn_id="stale")
