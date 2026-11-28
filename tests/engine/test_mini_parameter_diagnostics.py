import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.mini_connected_link_checkpoint import load_mini_connected_links, save_mini_connected_links
from omni_core.mini_connected_links import construct_mini_connected_links
from omni_core.mini_connected_sources import stage_mini_connected_sources
from omni_core.mini_native_linear import mini_linear_learning
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import MIB
from omni_core.parameter_diagnostics import ParameterDeltaJournal
from omni_core.working_attention_paging import WorkingAttentionPager
from tests.engine.test_mini_connected_sources import parents, policy


def _pager(path, policy):
    return NativeCorePager(path, cpu_hot_bytes=MIB, accelerator_hot_bytes=0,
                           resource_policy=policy, reserve_disk=policy.require_disk)


def _journal_inputs(tmp_path, policy):
    def preflight_ram(byte_count):
        with policy.reserve_ram(byte_count, "fixture parameter diagnostic budget"):
            pass

    return dict(directory=tmp_path / "working-diagnostics", reserve_ram=preflight_ram,
                reserve_disk=policy.require_disk, resource_policy=policy)


def _observe_link(link, example):
    with torch.no_grad(), acceleration_scope(False):
        return link(example).clone()


def _train_link(link, example):
    with mini_linear_learning(((link, 0),)) as (update,):
        (-link(example)[0, 0]).backward()
        with torch.no_grad():
            scale = update.training_state.primary.l
            assert scale[0].item() == 0.0 and abs(scale.grad[0].item()) == 1.0
            scale[0].sub_(0.25 * scale.grad[0])
        update.publish()


def test_mini_delta_is_exact_sparse_durable_and_reversible_for_a_trained_link(tmp_path, parents, policy):
    stage = tmp_path / "sources"
    selected = stage_mini_connected_sources(stage, "mini-delta", tuple(row[0] for row in parents), policy=policy)
    pager = _pager(tmp_path / "before", policy)
    baseline = None
    diagnostics = tmp_path / "sealed-diagnostics"
    artifact = tmp_path / "trained-links.safetensors"
    binding_id = "7" * 64
    example = torch.eye(48)[:1]
    options = _journal_inputs(tmp_path, policy)
    try:
        bank = construct_mini_connected_links(stage, selected, pager)
        link = bank.workspace_exchange.bridges["r1_to_r0"]
        initial = _observe_link(link, example)
        baseline = ParameterDeltaJournal((("decoder", bank),), **options)
        assert type(baseline) is ParameterDeltaJournal and baseline.delta_norm() == 0.0
        assert baseline.scope["floatingUnit"] == "native-fp32-factor-and-vector-master-value"
        assert baseline.database is None  # No original stream copy for an untouched graph.
        _train_link(link, example)
        trained = _observe_link(link, example)
        assert not torch.equal(trained, initial)
        assert baseline.delta_norm() == 0.25
        assert baseline.database.execute("SELECT SUM(length(codes)) FROM original").fetchone() == (2,)
        proof = baseline.export_resume_state(diagnostics, binding_id=binding_id)
        replay = save_mini_connected_links(bank, artifact)
    finally:
        if baseline is not None:
            baseline.close()
        pager.close()

    newer = _pager(tmp_path / "after", policy)
    baseline = None
    try:
        bank = load_mini_connected_links(stage, selected, newer, artifact, expected_sha256=replay["sha256"])
        link = bank.workspace_exchange.bridges["r1_to_r0"]
        assert torch.equal(_observe_link(link, example), trained)
        baseline = ParameterDeltaJournal.from_resume_state((("decoder", bank),), diagnostics, binding_id=binding_id,
            expected_manifest_sha256=proof["manifestSha256"], **options)
        assert type(baseline) is ParameterDeltaJournal and baseline.delta_norm() == 0.25
        with link.owner.update(pager=newer, expected_revision=1) as update:
            with torch.no_grad():
                update.training_state.primary.l[0].zero_()
            update.publish()
        assert link.owner.revision == 2 and torch.equal(_observe_link(link, example), initial)
        assert baseline.delta_norm() == 0.0  # Not cumulative movement or revisions changed.
    finally:
        if baseline is not None:
            baseline.close()
        newer.close()


def test_mini_diagnostic_refusal_happens_before_native_link_publication(tmp_path, parents, policy):
    stage = tmp_path / "sources"
    selected = stage_mini_connected_sources(stage, "mini-delta-refusal", tuple(row[0] for row in parents), policy=policy)
    pager = _pager(tmp_path / "live", policy)
    baseline = None
    try:
        bank = construct_mini_connected_links(stage, selected, pager)
        link = bank.workspace_exchange.bridges["r1_to_r0"]
        example = torch.eye(48)[:1]
        before = _observe_link(link, example)
        options = _journal_inputs(tmp_path, policy)

        def no_diagnostic_disk(_count, _label):
            raise RuntimeError("fixture refuses Mini diagnostic spill")

        baseline = ParameterDeltaJournal((("decoder", bank),), **{**options, "reserve_disk": no_diagnostic_disk})
        with pytest.raises(RuntimeError, match="refuses Mini diagnostic spill"):
            _train_link(link, example)
        assert link.owner.revision == 0 and torch.equal(_observe_link(link, example), before)
        assert baseline.delta_norm() == 0.0
    finally:
        if baseline is not None:
            baseline.close()
        pager.close()


def test_connected_controller_facade_roots_use_their_original_registered_regional_owners(tmp_path, parents, policy):
    from omni_core.mini_connected_cortex import bind_mini_connected_cortex
    from omni_core.mini_connected_decoder import load_mini_connected_decoder

    stage = tmp_path / "sources"
    selected = stage_mini_connected_sources(stage, "mini-delta-controller", tuple(row[0] for row in parents), policy=policy)
    pager = _pager(tmp_path / "links", policy)
    working = WorkingAttentionPager(tmp_path / "activity", resident_budget_bytes=MIB, scratch_budget_bytes=MIB,
                                    device_tile_budget_bytes=MIB, page_tokens=2, resource_policy=policy)
    decoder = baseline = None
    try:
        links = construct_mini_connected_links(stage, selected, pager)
        decoder = load_mini_connected_decoder(stage, selected, links, working, tmp_path / "live-regions")
        cortex = bind_mini_connected_cortex(decoder, links, selected)
        roots = (("decoder", decoder), ("memory_bridge", cortex.memory_bridge),
                 ("idea_adapter", cortex.idea_adapter), ("liquid", cortex.liquid))
        baseline = ParameterDeltaJournal(roots, **_journal_inputs(tmp_path, policy))
        assert baseline.roots == (("decoder", decoder),)
        assert baseline.delta_norm() == 0.0 and baseline.database is None
        for i in range(2):
            for field in ("memory_bridge", "idea_adapter", "liquid"):
                assert any(key.startswith(f"decoder.regions.{i}.{field}.") for key in baseline.original)
        assert all(".router." not in key for key in baseline.original)
    finally:
        if baseline is not None:
            baseline.close()
        if decoder is not None:
            decoder.close()
        working.close()
        pager.close()
