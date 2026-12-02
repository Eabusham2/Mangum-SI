"""Typed owner-side Basic recall/condition loans for private decoder waves.

The real connected forest, memory graph and regional Source remain on their
issuing host. Workers receive only their own neural/recurrent DATA. No copied
substrate, SQLite view, callback grant, Step, RNG bank or Torch mode is lent.
"""
from __future__ import annotations

from contextlib import contextmanager


def _region(domain, region):
    from .basic_connected_activity import _binding
    from .basic_connected_memory import require_basic_connected_memory_callbacks
    from .basic_router import require_basic_router_view
    from .connected_regions import NativeRegion

    if type(region) is not NativeRegion or any(name in vars(region) for name in ("condition", "observe", "attach_recall")):
        raise ValueError("Basic condition loan needs its original declared NativeRegion")
    selected = _binding(region)
    if selected is None or selected[1] is not domain:
        raise ValueError("Basic condition loan crossed its actual connected domain")
    require_basic_connected_memory_callbacks(domain)
    origin = require_basic_router_view(region.router)
    if origin.domain() is not domain:
        raise ValueError("Basic condition loan lost its actual original router")
    return selected[0], origin


def connected_methods_current(decoder):
    from .connected_regions import _BASIC_BEST_WORK_CONNECTED_METHODS
    return all(getattr(cls, field) is original and original.__code__ is code
        and (not isinstance(decoder, cls) or field not in vars(decoder))
        for cls, field, original, code in _BASIC_BEST_WORK_CONNECTED_METHODS)


def connected_basic_closure(domain, regions):
    """Return only actual source-issued memory containers/types for proof."""
    from .basic_connected_plan import require_basic_connected_forest
    from .basic_connected_memory import basic_connected_memory_roots
    from .basic_liquid import BasicCfCCell, require_basic_cfc
    from .basic_ltc import BasicLTCCell, require_basic_ltc
    from .basic_router import BasicAssociativeSpikingRouter, BasicSparseSynapses
    from .basic_substrate import basic_substrate_module_root
    from .connected_recall_binding import ConnectedRecallBinding
    from .connected_recall_wave import _BINDINGS
    from .connected_transaction import _ACTIVE

    if _BINDINGS.get() is not None or _ACTIVE.get() is not None:
        raise ValueError("Basic joined condition cannot inherit another recall/learning authority")
    forest = require_basic_connected_forest(domain)
    if not connected_methods_current(forest["decoder"]):
        raise ValueError("Basic connected decoder/condition producer is not its original native method")
    if not regions:
        raise ValueError("Basic connected proof needs its actual retained regions")
    for _path, region in regions:
        _region(domain, region)
        cell = region.liquid.cell
        if type(cell) is BasicCfCCell: require_basic_cfc(cell)
        elif type(cell) is BasicLTCCell: require_basic_ltc(cell)
        else: raise ValueError("Basic connected condition has another original temporal owner")
        if type(region._recall) is not ConnectedRecallBinding:
            raise ValueError("Basic connected recall must retain its actual installed native binding")
    roots, structural = [], set()
    for path, memory in basic_connected_memory_roots(domain):
        if path == "memory": continue  # The root foreground graph is not a regional recall source.
        root = basic_substrate_module_root(memory)
        roots.append((path, root))
        # Only these checked, noncomputing wrappers may be generic Module.
        structural.update(id(module) for module in (root, root.vectors, root.edges, root.vectors.blocks, root.edges.blocks))
    return roots, structural, {BasicAssociativeSpikingRouter, BasicSparseSynapses, BasicCfCCell, BasicLTCCell}


def basic_recall_snapshot(binding, domain, *, reserve, check_cancelled):
    """Exact actual Basic graph frontier, not a legacy paged-store token."""
    from .basic_connected_memory import require_basic_connected_memory_callbacks, basic_connected_memory_roots
    from .basic_substrate import BasicNeuralSubstrate, require_basic_substrate, _state_digest, _BASIC_BEST_WORK_RECALL_METHODS
    from .connected_recall_binding import ConnectedRecallBinding, _NATIVE_RECALL_BINDING_CALL, _NATIVE_RECALL_BINDING_CALL_CODE

    check_cancelled()
    if type(binding) is not ConnectedRecallBinding:
        raise ValueError("Basic wave cannot borrow an opaque/private replacement recall")
    if (ConnectedRecallBinding.__call__ is not _NATIVE_RECALL_BINDING_CALL
            or _NATIVE_RECALL_BINDING_CALL.__code__ is not _NATIVE_RECALL_BINDING_CALL_CODE
            or any(getattr(BasicNeuralSubstrate, field) is not original or original.__code__ is not code
                for field, original, code in _BASIC_BEST_WORK_RECALL_METHODS)):
        raise ValueError("Basic recall loan lost its original exact native producer")
    memory = binding.authoritative_source
    if type(memory) is not BasicNeuralSubstrate or any(name in vars(memory) for name in
            ("recall_vector", "_recall_vector_impl", "_effective_recall_graph", "_require_sealed_metadata", "_metadata_data")):
        raise ValueError("Basic wave recall needs its exact original native substrate implementation")
    require_basic_substrate(memory, domain)
    require_basic_connected_memory_callbacks(domain)
    roots = basic_connected_memory_roots(domain)
    path = next((path for path, source in roots if source is memory and path != "memory"), None)
    if path is None:
        raise ValueError("Basic wave recall has no actual regional memory namespace")
    tensor = memory._metadata_tensor
    size = 65536 + (0 if tensor is None else int(tensor.numel()) * 8)
    with reserve(size):
        check_cancelled()
        memory._require_sealed_metadata()
        metadata = _state_digest(memory._metadata_data()).hex()
        owners = tuple((owner.owner_id, str(id(owner)), owner.mutation_epoch, str(id(owner._canonical_state)),
            tuple((name, seal.hex()) for name, seal in owner._canonical_state[1])) for owner in memory._ordered_owners())
        check_cancelled()
        return {"sourceObject": str(id(memory)), "namespace": path, "workspaceSlots": binding.workspace_slots,
            "sourceStateRevision": memory.state_revision, "graphRevision": memory.synapses.graph_revision,
            "vectorRevision": memory.neuron_vectors.revision, "metadataSha256": metadata, "owners": owners}


def basic_connected_state(domain, regions, hash_tensor):
    """Persistent regional DATA used by the original condition Source."""
    from .basic_connected_activity import require_basic_connected_activity_fields
    require_basic_connected_activity_fields(domain)
    result = []
    for path, region in regions:
        _binding, origin = _region(domain, region)
        result.append((path, hash_tensor(region.liquid_state),
            tuple((name, hash_tensor(value)) for name, value in origin.activity.values.items())))
    return result


@contextmanager
def condition_source(domain, region, stopped):
    """Bind a loan to its actual original graph before/after host compute."""
    from .basic_substrate import require_basic_substrate
    from .basic_packed_owner import _tensor_binding
    _region(domain, region)
    binding = region._recall
    memory = require_basic_substrate(binding.authoritative_source, domain)
    def check():
        if stopped(): raise InterruptedError("Basic connected condition stopped on its original owner")
    def stamp():
        # The complete sealed metadata/owner proof surrounds the WHOLE wave.
        # Each actual memory Source additionally pins/fences its canonical
        # tiles. Here bind only current logical epochs and the same DATA
        # header, avoiding a corpus-sized metadata hash at every token loan.
        return (region._recall is binding, binding.authoritative_source is memory, memory.state_revision,
            memory.synapses.graph_revision, memory.neuron_vectors.revision,
            None if memory._metadata_tensor is None else _tensor_binding(memory._metadata_tensor),
            tuple((id(owner), owner.mutation_epoch, id(owner._canonical_state)) for owner in memory._ordered_owners()))
    check()
    before = stamp()
    yield
    check()
    if stamp() != before:
        raise RuntimeError("Basic connected recall changed its actual source during a private condition")


@contextmanager
def private_condition_activity(region):
    """Only disposable lookup/audit isolation; no substrate or weight clone.

    The original _Frame/_Track remains the tensor owner on the same issuing
    host. Apply this equally to serial reference and joined private forwards,
    so neither can leak its recall audit into foreground inspection.
    """
    from .operation_auto_registry import PRIVATE_OPERATION
    if not PRIVATE_OPERATION.get():
        yield
        return
    from .basic_connected_activity import _binding
    selected = _binding(region)
    if selected is None:
        raise ValueError("private Basic condition lost its original regional source")
    domain = selected[1]
    _region(domain, region)
    memory = region._recall.authoritative_source
    fields = ("_assembly_index_source", "_assembly_indexed_count", "_assembly_by_id", "_assembly_by_fingerprint",
        "_last_recall_rounds", "_last_recall_audit")
    saved = tuple((name, name in vars(memory), vars(memory).get(name)) for name in fields)
    metadata_bytes = 65536 + (0 if memory._metadata_tensor is None else int(memory._metadata_tensor.numel()) * 8)
    with domain.policy.reserve_ram(metadata_bytes, "Basic connected owner-side private recall activity"):
        if memory._assembly_index_source is not memory.assemblies or memory._assembly_indexed_count != len(memory.assemblies):
            # A complete warm lookup is borrowed read-only. An incomplete
            # one is rebuilt privately, never filled in the foreground map.
            memory._assembly_index_source, memory._assembly_indexed_count = None, 0
            memory._assembly_by_id, memory._assembly_by_fingerprint = {}, {}
        try:
            yield
        finally:
            for name, present, value in saved:
                if present: setattr(memory, name, value)
                else: vars(memory).pop(name, None)


from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
_register_pure_helpers(globals())
