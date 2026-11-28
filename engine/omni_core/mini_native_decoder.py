"""Exact Mini ownership for all learned leaves of the ordinary decoder."""
from __future__ import annotations

from dataclasses import dataclass
import struct
import weakref

import torch

from .basic_brain_factory import BasicBrainPlan, _arguments, basic_brain_plan_record, require_basic_brain_plan
from .basic_gain_layout import gain_leaf
from .basic_table_layout import validate_table_declaration
from .mini_checkpoint_context import mini_checkpoint_active
from .mini_native_linear import _LinearFactory, _mini_matrix_layouts
from .native_core_paging import NativeCorePager, current_native_core_pager
from .native_projection_construction import native_projection_construction
from .offload import ResourcePolicy
from .working_attention_paging import WorkingAttentionPager


@dataclass(frozen=True, slots=True)
class _DecoderBinding:
    weights: NativeCorePager
    working: WorkingAttentionPager
    plan_hash: str
    views: tuple
    plan: BasicBrainPlan
    runtime_profile: str
    expert_growth: tuple = ()
    depth_growth: tuple = ()


_ISSUED = weakref.WeakKeyDictionary()


def _half(value, expected):
    return type(value) in (int, float) and 0 < value <= 65504 and struct.pack("<e", value) == expected


class _MiniDecoderFactory(_LinearFactory):
    def __init__(self, plan, pager, queue, records, layouts, checkpoint=None):
        super().__init__(plan, pager, queue, layouts)
        self.records = records
        self.checkpoint = checkpoint
        self.result = []

    def _deferred(self):
        return self.checkpoint is not None or super()._deferred()

    def _leaf(self, native_type, request, recipe, arguments, keywords):
        from .model import PackedAdaptiveBitLinear, PackedAdaptiveTernaryEmbedding, PackedAdaptiveTernaryScalar, RMSNorm

        if native_type is PackedAdaptiveBitLinear and request.kind == "linear":
            view = self._construct(request, recipe, arguments, keywords)
        elif native_type is PackedAdaptiveTernaryEmbedding and request.kind == "embedding":
            view = self._embedding(request.declaration, arguments, keywords)
        elif native_type is RMSNorm and request.kind == "rms":
            view = self._gain(request.declaration, False, arguments, keywords)
        elif native_type is PackedAdaptiveTernaryScalar and request.kind == "scalar":
            view = self._gain(request.declaration, True, arguments, keywords)
        else:
            raise ValueError("Mini decoder encountered a different planned learned operator")
        self.result.append((request.module_path.removeprefix("decoder."), view, view.owner))
        return view

    def _embedding(self, declaration, arguments, keywords):
        from .mini_native_tables import MiniNativeEmbedding

        fields = ("num_embeddings", "embedding_dim", "padding_idx")
        values = _arguments(arguments, keywords, fields, (*fields, "scale", "initial_level", "online_learning_rate"))
        name, _, half = validate_table_declaration(declaration)
        if (any(type(values.get(field)) is not int for field in fields[:2])
                or (values.get(fields[0]), values.get(fields[1])) != (declaration.entries, declaration.dimensions)
                or values.get("padding_idx") != declaration.padding_index
                or values.get("initial_level") != declaration.initial_level
                or values.get("online_learning_rate", 1.) != 1.
                or not _half(values.get("scale", .025), half)):
            raise ValueError("Mini embedding changed exact geometry, padding or initialization")
        owner = self._matrix_owner(self.records[name], padding_idx=declaration.padding_index)
        return MiniNativeEmbedding(owner, declaration)

    def _gain(self, declaration, scalar, arguments, keywords):
        from .mini_native_gains import MiniNativeRMSNorm, MiniNativeScalar
        from .mini_paged_vector import MiniPagedVector

        if scalar:
            values = _arguments(arguments, keywords, ("base",), ("base", "digits", "digit_scale"))
            if (values.get("base") != declaration.base or type(values.get("digits", 16)) is not int
                    or values.get("digits", 16) != declaration.digits
                    or values.get("digit_scale", .025) != declaration.digit_scale):
                raise ValueError("Mini scalar changed its Basic correction geometry")
        else:
            values = _arguments(arguments, keywords, ("dimensions", "eps"), ("dimensions", "eps"))
            if (type(values.get("dimensions")) is not int or values.get("dimensions") != declaration.dimensions
                    or values.get("eps", 1e-6) != declaration.eps):
                raise ValueError("Mini RMS changed its Basic gain geometry")
        name, layout, raw = validate_table_declaration(gain_leaf(declaration))
        recipe = self.records[name]
        level = recipe["weightInitialLevel"]
        if type(level) is not int:
            raise ValueError("Mini initial gains need their fixed Basic level")
        if not self._deferred():
            owner = MiniPagedVector(self.pager, name=name, initial=(level * struct.unpack("<e", raw)[0],) * layout.columns)
        else:
            owner = MiniPagedVector._allocate_for_restore(self.pager, name=name, length=layout.columns)
        return MiniNativeScalar(owner, declaration) if scalar else MiniNativeRMSNorm(owner, declaration)

    def construct_cortical_region(self, width, *, best_pick_enabled):
        self.require_plain_end(width)
        return None

    def require_plain_end(self, width):
        if (self.closed or self.failed or self.busy or self.cursor != len(self.queue)
                or current_native_core_pager() is not self.pager or width != self.plan.config.d_model):
            raise RuntimeError("Mini plain decoder did not consume its exact constructor source")


def construct_mini_decoder(plan, weights, working, *, runtime_profile=None, _checkpoint=None, _matrix_layouts=None):
    """Construct the real decoder with all learned values owned by Mini."""
    from .model import OmniDecoder

    if (type(plan) is not BasicBrainPlan or type(weights) is not NativeCorePager
            or type(working) is not WorkingAttentionPager or current_native_core_pager() is not None
            or type(weights.shared_resource_policy) is not ResourcePolicy
            or working.resource_policy is not weights.shared_resource_policy):
        raise TypeError("Mini decoder requires its exact trusted plan and joined weight/context pagers")
    require_basic_brain_plan(plan)
    if _checkpoint is not None:
        from .mini_decoder_checkpoint import _DecoderSource
        if type(_checkpoint) is not _DecoderSource:
            raise TypeError("Mini decoder restore needs its exact checkpoint source")
        _checkpoint.require(plan, weights)
    data = basic_brain_plan_record(plan)
    records = {item["qualifiedName"]: item for item in data["owners"]}
    requests = tuple(item for item in plan.requests if item.module_path.startswith("decoder."))
    layouts = _mini_matrix_layouts(plan, _matrix_layouts, runtime_profile=runtime_profile)
    factory = _MiniDecoderFactory(plan, weights,
        tuple((item, records.get(item.module_path)) for item in requests), records, layouts.owners, _checkpoint)
    if not weights._lock.acquire(blocking=False):
        raise RuntimeError("Mini decoder requires exclusive pager construction")
    try:
        if any(entry.name == "decoder" or entry.name.startswith("decoder.") for entry in weights._owners.values()):
            raise ValueError("Mini decoder cannot replace an existing owner graph")
        deferred = _checkpoint is not None or mini_checkpoint_active(weights)
        with weights.construction(from_checkpoint=deferred), native_projection_construction(factory), torch.device("cpu"):
            decoder = OmniDecoder(plan.config).eval()
            factory.require_plain_end(plan.config.d_model)
            decoder.working_attention_pager = working
            binding = _DecoderBinding(weights, working, plan.record_sha256, tuple(factory.result), plan, layouts.profile)
            owners = _require_decoder_binding(decoder, binding)
            if _checkpoint is not None:
                _checkpoint.install(decoder, owners)
        _ISSUED[decoder] = binding
        decoder._mini_native_metal_route = True  # Construction only; not selection or device authority.
        return decoder
    finally:
        factory.closed = True
        weights._lock.release()


def _require_decoder_binding(decoder, binding):
    from .mini_paged_owner import MiniPagedProjection
    from .mini_paged_vector import MiniPagedVector
    from .model import OmniDecoder

    if (type(decoder) is not OmniDecoder or not binding.views or tuple(decoder.parameters())
            or decoder.native_core_pager is not binding.weights or decoder.working_attention_pager is not binding.working):
        raise RuntimeError("Mini decoder lost its original owned representation")
    if (type(decoder.experts) is not torch.nn.ModuleList or type(decoder.expert_prototypes) is not torch.nn.ModuleList
            or len(decoder.experts) != len(binding.expert_growth) or len(decoder.expert_prototypes) != len(binding.expert_growth)
            or any(decoder.experts[index] is not item.expert or decoder.expert_prototypes[index] is not item.route
                   or item.cohort.index != index or item.cohort.birth_plan_sha256 != binding.plan_hash
                   or item.cohort.runtime_profile != binding.runtime_profile
                   for index, item in enumerate(binding.expert_growth))):
        raise RuntimeError("Mini decoder expert frontier differs from its original appended owners")
    first = binding.plan.config.n_layers
    if (type(decoder.blocks) is not torch.nn.ModuleList or len(decoder.blocks) != first + len(binding.depth_growth)
            or any(decoder.blocks[index] is not item.block or item.cohort.index != index
                   or item.cohort.birth_plan_sha256 != binding.plan_hash or item.cohort.runtime_profile != binding.runtime_profile
                   for index, item in enumerate(binding.depth_growth, start=first))):
        raise RuntimeError("Mini decoder depth frontier differs from its original appended owners")
    modules = set(decoder.modules())
    owners = tuple(owner for _, _, owner in binding.views)
    if (len(set(owners)) != len(owners)
            or set(owners) != {item for item in modules if item in binding.weights._owners}
            or any(decoder.get_submodule(path) is not view or view.owner is not owner or owner not in modules
                   or type(owner) not in (MiniPagedProjection, MiniPagedVector)
                   or binding.weights._owners[owner].name != owner._name for path, view, owner in binding.views)):
        raise RuntimeError("Mini decoder learned owner closure differs from the actual source graph")
    return owners


def mini_decoder_owners(decoder):
    binding = _ISSUED.get(decoder)
    if binding is None:
        raise ValueError("No trusted Mini decoder binding for this model")
    with binding.weights._lock:
        return _require_decoder_binding(decoder, binding)


def mini_decoder_append_owner_names(decoder):
    # The forest calls this under the same pager lock after
    # `mini_decoder_owners` authenticated every bound view.
    binding = _ISSUED[decoder]
    return frozenset(owner._name for item in (*binding.expert_growth, *binding.depth_growth) for _, _, owner in item.views)
