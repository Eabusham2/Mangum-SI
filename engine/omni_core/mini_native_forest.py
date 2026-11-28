"""Join the exact six planned Mini module roots on one new resource owner."""
from __future__ import annotations

from dataclasses import dataclass
import weakref

import torch

from .basic_brain_factory import BASIC_ROOT_NAMES, BasicBrainPlan, require_basic_brain_plan
from .mini_native_decoder import construct_mini_decoder, mini_decoder_append_owner_names, mini_decoder_owners
from .mini_native_linear import MiniNativeLinear, _mini_matrix_layouts, mini_linear_construction
from .mini_native_liquid import construct_mini_liquid, mini_liquid_owners
from .mini_native_modalities import construct_mini_modalities, mini_modality_owners
from .mini_native_router import construct_mini_router, mini_router_owners
from .native_core_paging import NativeCorePager, current_native_core_pager
from .offload import ResourcePolicy
from .working_attention_paging import WorkingAttentionPager


_KEY = object()
_ISSUED = weakref.WeakKeyDictionary()
_MEMORIES = weakref.WeakKeyDictionary()


@dataclass(frozen=True, slots=True)
class _ForestBinding:
    weights: NativeCorePager
    working: WorkingAttentionPager
    roots: tuple
    born: frozenset
    plan_hash: str


class MiniNativeForest(torch.nn.Module):
    def __init__(self, key, binding):
        if key is not _KEY:
            raise TypeError("Mini module ownership requires an issued forest")
        super().__init__()
        for name, module in zip(BASIC_ROOT_NAMES, binding.roots, strict=True):
            self.add_module(name, module)
        self.training = False
        self._closed = False
        _ISSUED[self] = binding

    def owners(self):
        binding = _ISSUED.get(self)
        if binding is None or self._closed:
            raise RuntimeError("Mini forest is closed or lacks its original attachment")
        weights = binding.weights
        with weights._lock:
            if tuple(self._modules) != BASIC_ROOT_NAMES or any(
                self._modules[name] is not value for name, value in zip(BASIC_ROOT_NAMES, binding.roots, strict=True)
            ) or tuple(self.parameters()):
                raise RuntimeError("Mini forest lost its original six-root composition")
            adapters = (self.memory_bridge, self.idea_adapter[0], self.idea_adapter[2])
            if any(type(view) is not MiniNativeLinear for view in adapters):
                raise RuntimeError("Mini forest lost a planned idea/memory adapter")
            router = mini_router_owners(self.router)
            owners = (mini_decoder_owners(self.decoder) + tuple(view.owner for view in adapters)
                      + router + mini_liquid_owners(self.liquid) + mini_modality_owners(self.modalities))
            authorized = (binding.born | mini_decoder_append_owner_names(self.decoder)
                          | frozenset(owner._name for owner in router if owner._name.startswith(("router.synapses.blocks.", "router.growth."))))
            memory_owners = _memory_owners(self, weights)
            if (len(owners) != len(set(owners)) or frozenset(owner._name for owner in owners) != authorized
                    or set(owners).intersection(memory_owners)
                    or set(owners).union(memory_owners) != set(weights._owners)
                    or not set(owners) <= set(self.modules())):
                raise RuntimeError("Mini forest owner census differs from its topology and router")
            return owners

    def close(self):
        if self._closed:
            return
        binding = _ISSUED[self]
        with binding.weights._lock:
            memory = _MEMORIES.get(self)
            if memory is not None and memory._pending is not None:
                raise RuntimeError("Mini forest cannot retire active associative learning")
            # Keep original custody when an existing owner declines cleanup.
            binding.working.close()
            binding.roots[3].close()
            binding.weights.close()
            self._closed = True


def _memory_owners(forest, weights):
    memory = _MEMORIES.get(forest)
    if memory is None:
        return ()
    from .mini_substrate import MiniNeuralSubstrate, mini_substrate_owners

    if type(memory) is not MiniNeuralSubstrate or memory.pager is not weights or memory.policy is not weights.shared_resource_policy:
        raise RuntimeError("Mini forest lost its original associative memory source")
    pairs = mini_substrate_owners(memory)
    modules = set(memory.module_root.modules())
    if any(owner not in modules or weights._owners.get(owner) is None or weights._owners[owner].name != name
           for name, owner in pairs):
        raise RuntimeError("Mini forest memory contains an unrelated pager owner")
    return tuple(owner for _, owner in pairs)


def _bind_memory(forest, memory):
    binding = _ISSUED.get(forest)
    if binding is None or forest._closed:
        raise ValueError("Mini memory requires a live issued module forest")
    weights = binding.weights
    with weights._lock:
        if forest in _MEMORIES:
            raise ValueError("Mini module forest already has its exact associative source")
        _MEMORIES[forest] = memory
        try:
            forest.owners()
        except BaseException:
            _MEMORIES.pop(forest, None)
            raise


def construct_mini_forest(plan, weights, working, *, runtime_profile=None):
    """Take ownership of empty pagers and construct the complete module stock.

    The separate application memory substrate and durable brain lifecycle are
    not authorized by the existence of this internal module forest.
    """
    from .mini_paged_owner import MiniPagedProjection
    from .model import PackedAdaptiveBitLinear

    if (type(plan) is not BasicBrainPlan or type(weights) is not NativeCorePager
            or type(working) is not WorkingAttentionPager or current_native_core_pager() is not None
            or type(weights.shared_resource_policy) is not ResourcePolicy
            or working.resource_policy is not weights.shared_resource_policy):
        raise TypeError("Mini forest needs an exact plan and joined resource owners")
    require_basic_brain_plan(plan)
    layouts = _mini_matrix_layouts(plan, runtime_profile=runtime_profile)
    if not weights._lock.acquire(blocking=False):
        raise RuntimeError("Mini forest needs exclusive fresh pager custody")
    router = None
    try:
        if weights._owners or weights._closed or working._pages or working._closed:
            raise ValueError("Mini forest cannot replace another live graph")
        try:
            config = plan.config
            decoder = construct_mini_decoder(plan, weights, working, _matrix_layouts=layouts)
            with mini_linear_construction(plan, weights, "memory_bridge", "idea_adapter.0", "idea_adapter.2", _matrix_layouts=layouts):
                memory = PackedAdaptiveBitLinear(config.vsa_dim, config.idea_dim, bias=True)
                ideas = torch.nn.Sequential(PackedAdaptiveBitLinear(config.idea_dim, 2 * config.idea_dim, bias=True),
                    torch.nn.SiLU(), PackedAdaptiveBitLinear(2 * config.idea_dim, config.idea_dim, bias=True)).eval()
            router = construct_mini_router(plan, weights, _matrix_layouts=layouts)
            liquid = construct_mini_liquid(plan, weights, _matrix_layouts=layouts)
            modalities = construct_mini_modalities(plan, weights, _matrix_layouts=layouts)
            identity = _ForestBinding(weights, working, (decoder, memory, ideas, router, liquid, modalities),
                frozenset(item.qualified_name for item in plan.owner_declarations), plan.record_sha256)
            forest = MiniNativeForest(_KEY, identity)
            matrix_owners = {owner._name: owner.layout for owner in forest.owners() if type(owner) is MiniPagedProjection}
            if matrix_owners != layouts.owners:
                raise ValueError("Mini forest did not install the exact born matrix census for its runtime profile")
            return forest
        except BaseException as error:
            # These pagers were handed off empty; no previously published model
            # or borrowed checkpoint path is owned by this failure boundary.
            for close in (None if router is None else router.close, working.close, weights.close):
                if close is not None:
                    try:
                        close()
                    except BaseException as cleanup:
                        error.mini_cleanup_error = cleanup
            raise
    finally:
        weights._lock.release()
