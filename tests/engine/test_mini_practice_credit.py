"""Practice on real tiny Mini owners, without constructing/loading a brain."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from omni_core import autonomous_practice_policy as practice
from omni_core import autonomous_practice_tasks as tasks
from omni_core import mini_curriculum_heads
from omni_core import mini_factor_candidate
from omni_core.basic_table_layout import BasicTableDeclaration
from omni_core.generation_invocation import GenerationMetadataOwner
from omni_core.mini_littlebit import MiniLayout
from omni_core.mini_littlebit_learning import MiniQATLinear, MiniQATPath
from omni_core.mini_littlebit_state import freeze_mini_training_state
from omni_core.mini_native_linear import MiniNativeLinear, _KEY
from omni_core.mini_native_tables import MiniNativeEmbedding
from omni_core.mini_paged_owner import MiniPagedProjection
from omni_core.model import ActionArgumentHead, ToolRouteHead
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import GIB, MIB, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionPager


class FeatureFixture(GenerationMetadataOwner, nn.Module):
    def _generation_signature(self, _bias, *, learned_only=False):
        return tuple((name, module.revision) for name, module in self.named_modules()
                     if type(module) is MiniPagedProjection)

    def forward(self, ids):
        x = ids.float() / 259.
        return {"hidden": self.core(torch.stack((x, 1. - x), -1))}


@pytest.fixture
def mini(tmp_path, monkeypatch):
    monkeypatch.setattr(ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _: GIB))
    policy = ResourcePolicy(tmp_path, ram_reserve_bytes=MIB, disk_reserve_bytes=GIB,
        shared_storage_pool_bytes=16 * MIB, shared_ledger=SharedResourceLedger(tmp_path / "quota.sqlite3"),
        execution_device="cpu")
    pager = NativeCorePager(tmp_path / "pages", cpu_hot_bytes=2 * MIB, resource_policy=policy)
    working = WorkingAttentionPager(tmp_path / "context", resident_budget_bytes=MIB,
        scratch_budget_bytes=MIB, device_tile_budget_bytes=MIB, page_tokens=8, resource_policy=policy)
    generator = torch.Generator().manual_seed(31)

    def projection(name, cols, rows, bias=False):
        layout = MiniLayout(rows, cols, (2,))
        path = MiniQATPath(torch.full((rows,), .25), torch.full((cols,), .25), torch.full((2,), .25),
            torch.randn((rows, 2), generator=generator) * .25, torch.randn((2, cols), generator=generator) * .25)
        streams = freeze_mini_training_state(layout, MiniQATLinear(path, bias=torch.zeros(rows) if bias else None))
        return MiniPagedProjection(pager, name="decoder." + name, layout=layout, has_bias=bias, streams=streams)

    def linear(name, cols, rows, bias=False):
        return MiniNativeLinear(_KEY, projection(name, cols, rows, bias), pager, (cols, rows, bias))

    try:
        decoder = FeatureFixture()
        decoder.core = linear("core", 2, 2)
        route = ToolRouteHead.__new__(ToolRouteHead)
        nn.Module.__init__(route)
        route.internal_query = linear("tool_route_head.internal_query", 2, 2, True)
        route.candidate = linear("tool_route_head.candidate", 1024, 2)
        route.query = linear("tool_route_head.query", 1024, 2, True)
        route.register_buffer("null_features", ToolRouteHead.encode("<no-action>"))
        decoder.tool_route_head = route
        argument = ActionArgumentHead.__new__(ActionArgumentHead)
        nn.Module.__init__(argument)
        argument.dimensions = 2
        argument.condition = linear("action_argument_head.condition", 1026, 2, True)
        argument.transition = linear("action_argument_head.transition", 4, 2, True)
        argument.output = linear("action_argument_head.output", 2, 257, True)
        embedding = "action_argument_head.token_embedding"
        argument.token_embedding = MiniNativeEmbedding(projection(embedding + ".owner", 2, 258),
            BasicTableDeclaration("decoder." + embedding, "embedding", 258, 2, .025))
        decoder.action_argument_head = argument
        decoder.eval()
        owners = tuple(module for module in decoder.modules() if type(module) is MiniPagedProjection)
        host = SimpleNamespace(owners=lambda: owners)
        brain = SimpleNamespace(decoder=decoder, device=torch.device("cpu"), core_pager=pager,
            resource_policy=policy, working_attention_pager=working, _mini_native_host=host,
            config=SimpleNamespace(max_seq_len=32, vocab_size=259), _trainable_modules=lambda: (decoder,))
        # Only the outer application attachment/source-fence hooks are omitted;
        # production Mini projections, QAT, paging, dispatch and verifier are real.
        monkeypatch.setattr(mini_curriculum_heads, "_host", lambda value: value._mini_native_host)
        monkeypatch.setattr(mini_factor_candidate, "_solo", lambda value: value._mini_native_host)
        monkeypatch.setattr(mini_curriculum_heads, "_boundary", lambda *_: None)
        yield brain
    finally:
        working.close()
        pager.close()


def _contract():
    return tasks.create_owner_practice_contract(22, "owner-uppercase", {
        "instruction": "Read i.txt and write its uppercase content to o.txt.",
        "inputs": {"i.txt": "abc"}, "expectedOutputs": {"o.txt": "ABC"}})


@contextmanager
def _episode(session, contract, directory, monkeypatch, *, guide=(), complete=True):
    with tasks.PracticeAttempt(directory, contract, session.brain.resource_policy,
            policy_identity=session.policy_sha256, decision_validator=session.validate_decision) as attempt:
        choices = {row["action"]: index + 1 for index, row in enumerate(session.routes)}

        def execute(name, arguments=None):
            draw = iter([0] if name == "finish" else [choices[name], *practice._json(arguments).encode(), 256])
            def choose(logits, mask, temperature, _generator):
                token = next(draw)
                return token, float(practice._log_probability(logits, token, mask, temperature).detach())
            with monkeypatch.context() as control:
                control.setattr(practice, "_sample", choose)
                decision = session.sample((1, 65), turn_id=str(len(session.decisions)), guide_tokens=guide)
            return attempt.execute(decision.action, decision=decision)

        if complete:
            source = execute("read", {"path": "i.txt"})["content"]
            execute("write", {"path": "o.txt", "content": source.upper()})
        execute("finish")
        result = attempt.verification()
        assert result.evidence()["strictSuccess"] is complete
        yield result


def test_verified_mini_practice_credits_only_existing_decision_owner_bytes(mini, tmp_path, monkeypatch):
    monkeypatch.setattr(practice, "nap_gradient_step", lambda *_args, **_kwargs: pytest.fail("foreign learner"))
    contract = _contract()
    owners = mini._mini_native_host.owners()
    before = {owner._name: owner._publication for owner in owners}
    with torch.inference_mode(), practice.PracticePolicySession(mini, tasks.practice_routes(contract), seed=14) as session:
        with _episode(session, contract, tmp_path / "success", monkeypatch) as outcome:
            def cancel_publication(_brain, purpose):
                if purpose == "Mini whole-task practice publication":
                    raise InterruptedError("stop before group exit")
            with monkeypatch.context() as control:
                control.setattr(mini_curriculum_heads, "_boundary", cancel_publication)
                with pytest.raises(InterruptedError, match="before group exit"):
                    practice.learn_practice_episodes(((session, outcome, "reinforce"),), learning_rate=.001)
            assert all(owner._publication is before[owner._name] for owner in owners)

            # Keep the real RAM grants, count simultaneously retained factor
            # graphs. Argument length must not multiply factor scratch leases.
            peak = held = 0
            reserve = ResourcePolicy.reserve_ram
            @contextmanager
            def count_grants(self, count, purpose, *args, **kwargs):
                nonlocal held, peak
                tracked = self is mini.resource_policy and purpose == "Mini QAT graph admission"
                with reserve(self, count, purpose, *args, **kwargs) as grant:
                    held += tracked
                    peak = max(held, peak)
                    try:
                        yield grant
                    finally:
                        held -= tracked
            with monkeypatch.context() as control:
                control.setattr(ResourcePolicy, "reserve_ram", count_grants)
                result = practice.learn_practice_episodes(((session, outcome, "reinforce"),), learning_rate=.001, gamma_turn=.5)
            assert 0 < peak <= 2
    update = result["nativeUpdate"]
    assert update["applied"] and update["changed"]
    assert update["terms"] == 5
    assert result["episodes"][0]["turnReturns"] == [.25, .5, 1.]
    assert result["geometryBefore"] == result["geometryAfter"]
    assert {row["family"] for row in update["selectedOwners"]} == {"mini"}
    changed = {owner._name for owner in owners if owner._publication != before[owner._name]}
    assert changed <= set(result["targetPaths"])
    assert any(name.startswith("decoder.tool_route_head.") for name in changed)
    assert "decoder.action_argument_head.output" in changed
    expected_loss = -sum(weight * (row["routeLogProbability"] + sum(row["argumentLogProbabilities"]))
        for weight, row in zip(result["episodes"][0]["turnReturns"], result["episodes"][0]["decisionEvidence"], strict=True))
    assert update["loss"] == pytest.approx(expected_loss, abs=1e-5)


def test_failed_verified_mini_episode_is_not_a_demonstration(mini, tmp_path, monkeypatch):
    from omni_core import mini_practice_credit

    contract = _contract()
    monkeypatch.setattr(mini_practice_credit, "_apply_mini_practice_credit",
        lambda *_args, **_kwargs: pytest.fail("zero reward opened native writer"))
    before = tuple(owner._publication for owner in mini._mini_native_host.owners())
    with practice.PracticePolicySession(mini, tasks.practice_routes(contract), seed=14) as session:
        with _episode(session, contract, tmp_path / "failure", monkeypatch, complete=False) as outcome:
            with pytest.raises(ValueError, match="successful public replay"):
                practice.learn_practice_episodes(((session, outcome, "verified-replay"),), learning_rate=.001)
            result = practice.learn_practice_episodes(((session, outcome, "reinforce"),), learning_rate=.001)
    assert not result["nativeUpdate"]["applied"]
    assert result["nativeUpdate"]["terms"] == 0
    assert tuple(owner._publication for owner in mini._mini_native_host.owners()) == before
