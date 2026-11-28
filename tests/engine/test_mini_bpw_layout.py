"""Constructor-free checks: selected topology data and tiny factor streams only."""
import struct
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch

from omni_core import mini_littlebit as packed
from omni_core import mini_native_architecture as native
from omni_core.bounded_tensor_io import atomic_save_tensors_bounded
from omni_core.mini_littlebit_ops import PackedMiniProjection
from omni_core.mini_littlebit_learning import MiniQATLinear, MiniQATPath, littlebit_linear
from omni_core.mini_littlebit_state import freeze_mini_training_state, restore_mini_training_state
from omni_core.mini_paged_owner import (_FORMAT, _MASTERS, _WEIGHTS, _checkpoint_layout_metadata,
    _read_publication, _stream_sizes, _verify_pair)


LOW = "native-mini-littlebit-f16-transformer-010-v1"
HIGH = "native-mini-littlebit-f16-transformer-055-v1"


def test_group_four_payload_elides_repeated_scales_and_keeps_sign_bytes():
    layout = packed.MiniLayout(5, 6, (1,), scale_group=4)
    legacy = packed.MiniLayout(5, 6, (1,))
    u, v = (1, -1, 1, -1, 1), (-1, 1, -1, 1, -1, 1)
    path = packed.MiniPath((2., 3.), (4., 5.), (0.5,), u, v)
    full = packed.MiniPath((2., 2., 2., 2., 3.), (4., 4., 4., 4., 5., 5.), (0.5,), u, v)
    actual = packed.pack_payload(layout, (path,))
    old = packed.pack_payload(legacy, (full,))
    assert old == struct.pack("<12eBB", *full.h, *full.g, 0.5, 0x15, 0x2A)
    assert actual == struct.pack("<5eBB", 2., 3., 4., 5., 0.5, 0x15, 0x2A)
    assert layout.payload_bytes == 12
    assert packed.unpack_payload(layout, actual) == (path,)
    assert packed.expand_payload(layout, actual) == old
    activity = (1., 2., 3., 4., 5., 6.)
    assert packed.reference_forward(layout, actual, activity) == (13., -13., 13., -13., 19.5)
    assert PackedMiniProjection(layout, actual).forward(activity) == PackedMiniProjection(legacy, old).forward(activity)
    with pytest.raises(ValueError, match="padding"):
        packed.expand_payload(layout, actual[:-1] + b"\xff")


def test_profiles_change_only_decoder_block_factors_and_keep_distinct_budget_and_master_counts():
    block, outside, dense = "decoder.blocks.0.linear.owner", "decoder.head.owner", "decoder.blocks.0.norm.scale_delta.owner"
    plan = {"owners": [
        {"qualifiedName": block, "rows": 513, "columns": 513, "bias": True},
        {"qualifiedName": outside, "rows": 300, "columns": 300, "bias": False},
        {"qualifiedName": dense, "rows": 1, "columns": 513, "bias": False}],
        "views": [{"kind": "rms", "modulePath": "decoder.blocks.0.norm"}]}
    baseline = native.mini_factor_layouts(plan, native.POOLED_RUNTIME_PROFILE)
    assert list(native.mini_factor_layouts(plan, LOW)) == [block, outside]
    for profile, rank, group, denominator, numerator, budget, payload_bytes, masters in (
            (LOW, (21,), 4, 10, 1, 3289, 3252, 90372),
            (HIGH, (54, 54), 1, 20, 11, 18092, 18172, 451872)):
        layouts = native.mini_factor_layouts(plan, profile)
        inventory = native.mini_inventory(plan, profile)
        assert layouts[block].ranks == rank
        assert layouts[block].scale_group == group
        assert layouts[outside] == baseline[outside]
        assert inventory["referenceBitsPerWeightNumerator"] == numerator
        assert inventory["referenceBitsPerWeightDenominator"] == denominator
        assert inventory["referenceBudgetBytes"] == budget
        assert inventory["transformerLogicalWeightCount"] == 263169
        assert inventory["transformerPackedBytes"] == payload_bytes
        assert inventory["logicalWeightCount"] == 354195
        assert inventory["artifactPayloadBytes"] == payload_bytes + layouts[outside].payload_bytes + 2052
        external = 4 * sum(601 * r + 600 for r in layouts[outside].ranks)
        assert inventory["trainingMasterBytes"] == masters + external + 4104


def test_appendix_d_rounds_an_exact_half_rank_up():
    # (0.55 * 100 * 210 - 32 * 310) / (2 * 310 + 32) = exactly 2.5.
    block = "decoder.blocks.0.tie"
    plan = {"views": [], "owners": [
        {"qualifiedName": block, "rows": 100, "columns": 210, "bias": False},
        {"qualifiedName": "decoder.head", "rows": 300, "columns": 300, "bias": False}]}
    assert native.mini_factor_layouts(plan, HIGH)[block].ranks == (3, 3)


def _grouped_qat():
    def f(values):
        return torch.tensor(values, dtype=torch.float32, requires_grad=True)
    return MiniQATLinear(MiniQATPath(f([2, 9, 8, 7, 3]), f([4, 9, 8, 7, 5, 6]), f([0.5]),
                         f([[1], [-1], [1], [-1], [1]]), f([[-1, 1, -1, 1, -1, 1]])), scale_group=4)


def test_grouped_qat_forward_and_master_publication_share_the_same_scales():
    layout = packed.MiniLayout(5, 6, (1,), scale_group=4)
    state = _grouped_qat()
    activity = torch.tensor([1., 2., 3., 4., 5., 6.])
    out = littlebit_linear(activity, state)
    assert out.tolist() == [13., -13., 13., -13., 19.5]
    out.square().sum().backward()
    assert state.primary.h.grad.tolist() == [676., 0., 0., 0., 253.5]
    streams = freeze_mini_training_state(layout, state)
    assert len(streams.masters) == 92
    assert struct.unpack_from("<11f", streams.masters) == (2., 2., 2., 2., 3., 4., 4., 4., 4., 5., 5.)
    assert packed.reference_forward(layout, streams.packed_weights, activity.tolist()) == tuple(out.tolist())
    assert restore_mini_training_state(streams).scale_group == 4
    _verify_pair(layout, {_WEIGHTS: streams.packed_weights, _MASTERS: streams.masters})

    # Reject a rehashed stream with a noncanonical follower even when the
    # packed seal is unchanged.
    altered = bytearray(streams.masters)
    struct.pack_into("<f", altered, 4, 17.)
    raw = bytes(altered)
    with pytest.raises(ValueError, match="shared"):
        _verify_pair(layout, {_WEIGHTS: streams.packed_weights, _MASTERS: raw})
    with pytest.raises(ValueError, match="shared"):
        restore_mini_training_state(replace(streams, masters=raw, master_sha256=sha256(raw).hexdigest()))


def test_factor_edits_update_all_group_followers_without_touching_signs_or_other_groups():
    from omni_core.mini_factor_candidate import _rewrite_exact_factor_streams

    layout = packed.MiniLayout(5, 6, (1,), scale_group=4)
    before = freeze_mini_training_state(layout, _grouped_qat())
    streams = {_WEIGHTS: bytearray(before.packed_weights), _MASTERS: bytearray(before.masters)}
    owner = SimpleNamespace(layout=layout, _has_bias=False)
    _rewrite_exact_factor_streams(owner, [
        {"factorPath": 0, "factor": "rowScale", "factorIndex": 0, "expectedValue": 2., "value": 1.},
        {"factorPath": 0, "factor": "columnScale", "factorIndex": 1, "expectedValue": 5., "value": 6.},
    ], streams)
    _verify_pair(layout, streams)
    assert streams[_WEIGHTS] == struct.pack("<5eBB", 1., 3., 4., 6., 0.5, 0x15, 0x2A)
    assert struct.unpack_from("<11f", streams[_MASTERS]) == (1., 1., 1., 1., 3., 4., 4., 4., 4., 6., 6.)
    assert streams[_MASTERS][44:] == before.masters[44:]


def test_group_marker_is_present_only_in_the_compact_checkpoint_layout():
    compact = packed.MiniLayout(5, 6, (1,), scale_group=4)
    legacy = packed.MiniLayout(5, 6, (1,))
    assert _checkpoint_layout_metadata(legacy) == {"layout": "5:6:1"}
    assert _checkpoint_layout_metadata(compact) == {"layout": "5:6:1", "scaleGroup": "4"}
    assert packed.mini_layout_record(legacy) == {"rows": 5, "columns": 6, "ranks": [1]}
    record = {"rows": 5, "columns": 6, "ranks": [1], "scaleGroup": 4}
    assert packed.parse_mini_layout_record(record) == compact
    for rejected in (1, True, 4.0, "4"):
        with pytest.raises(ValueError, match="layout"):
            packed.parse_mini_layout_record(dict(record, scaleGroup=rejected))


def test_checkpoint_requires_group_marker_even_when_raw_tensor_lengths_match(tmp_path):
    # A single row/column has the same length either way. The exact selected
    # layout, not the physical extent alone, binds a standalone component.
    layout, legacy = packed.MiniLayout(1, 1, (1,), 4), packed.MiniLayout(1, 1, (1,))
    h, g, latent, u, v = (torch.ones(shape) for shape in ((1,), (1,), (1,), (1, 1), (1, 1)))
    streams = freeze_mini_training_state(layout, MiniQATLinear(MiniQATPath(h, g, latent, u, v), scale_group=4))
    data = {_WEIGHTS: streams.packed_weights, _MASTERS: streams.masters}
    digests = {name: sha256(raw).hexdigest() for name, raw in data.items()}
    tensors = {name: torch.frombuffer(bytearray(raw), dtype=torch.uint8) for name, raw in data.items()}
    name = tmp_path / "projection.safetensors"
    atomic_save_tensors_bounded(name, tensors, {"format": _FORMAT, "revision": "3", **digests,
        **_checkpoint_layout_metadata(layout)})
    reader, publication = _read_publication(name, layout, _stream_sizes(layout, False), 4096)
    assert publication.revision == 3
    reopened = {key: reader.tensor(key).numpy().tobytes() for key in data}
    assert reopened == data
    assert publication.digests == tuple(sha256(raw).hexdigest() for raw in reopened.values())
    _verify_pair(layout, reopened)
    with pytest.raises(ValueError, match="metadata"):
        _read_publication(name, legacy, _stream_sizes(legacy, False), 4096)
