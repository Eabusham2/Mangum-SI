"""One atomic Mini image: module forest, native memory factors and memory graph."""
import torch

from .mini_checkpoint_context import _mini_checkpoint_scope
from .mini_decoder_checkpoint import (
    _CHECKPOINT_KEY, _ModuleCheckpointSource, _checkpoint_reader, _digest, _save_module_checkpoint,
)
from .mini_forest_checkpoint import _forest_tile_keys
from .mini_native_forest import _ISSUED, construct_mini_forest
from .mini_native_host import MiniNativeHost, _attach_mini_host
from .mini_native_router import append_mini_router_population
from .mini_paged_owner import _bytes_view
from .mini_router_growth import checkpoint_mini_router_populations


_FORMAT = "omni-mini-native-host-1"
_TOPOLOGY = "memory_topology"


def _image(host, topology):
    # The archive borrows the two exact owned module closures. It doesn't
    # construct or clone any learned representation or optimizer state.
    result = torch.nn.Module()
    result.add_module("forest", host.forest)
    result.add_module("memory", host.memory.module_root)
    result.register_buffer(_TOPOLOGY, topology)
    return result


def require_mini_host_factor_extents(reader, plan, runtime_profile):
    """Check static matrix byte streams from the original format-8 recipe.

    Header-only readers must not infer the chosen rank from tensor lengths.
    Dynamic router/memory state is checked separately by its own restore.
    """
    from .basic_brain_factory import basic_brain_plan_record
    import json
    from types import SimpleNamespace
    from .mini_decoder_growth import checkpoint_mini_depth_cohorts, checkpoint_mini_expert_cohorts
    from .mini_native_architecture import mini_factor_layouts
    from .mini_paged_owner import _BIAS, _WEIGHTS, _stream_sizes

    data = basic_brain_plan_record(plan)
    layouts = mini_factor_layouts(data, runtime_profile)
    for owner in data["owners"]:
        name = owner["qualifiedName"]
        if name not in layouts:  # Direct FP16 values have no factor geometry.
            continue
        module = "forest." + name
        prefixes = [prefix for prefix in (module + ".", module + ".owner.") if prefix + _WEIGHTS in reader.specs]
        if len(prefixes) != 1:
            raise ValueError("Mini checkpoint has no unique factor owner for its selected runtime profile")
        base = prefixes[0]
        sizes = _stream_sizes(layouts[name], owner["bias"])
        if (_BIAS not in sizes and base + _BIAS in reader.specs or any(
                (spec := reader.specs.get(base + stream)) is None or spec.dtype is not torch.uint8
                or spec.shape != (size,) or spec.byte_count != size for stream, size in sizes.items())):
            raise ValueError("Mini checkpoint factor extents differ from the selected runtime profile")
    # Close constructor-free connected parent inspection too; it may not
    # accept a partial expert cohort just because the original ranks fit.
    owners, controls = (json.loads(reader.metadata[field]) for field in ("owners", "controls"))
    if type(owners) is not dict or type(controls) is not dict:
        raise ValueError("Mini checkpoint factor inventory has invalid owner or control data")
    source = SimpleNamespace(plan=plan, owners=owners, controls=controls, reader=reader)
    checkpoint_mini_depth_cohorts(source, runtime_profile, tensor_root="forest.")
    checkpoint_mini_router_populations(source)
    return checkpoint_mini_expert_cohorts(source, runtime_profile, tensor_root="forest.")


def save_mini_host(host, path):
    from .mini_substrate_checkpoint import encode_mini_memory_topology

    if type(host) is not MiniNativeHost:
        raise TypeError("Mini checkpoint needs the actual issued host")
    binding = _ISSUED[host.forest]
    weights, memory = binding.weights, host.memory
    # Memory operations acquire their operation lock before native pins.
    # Keep that order here instead of blocking on memory under the pager.
    if not memory._operation.acquire(blocking=False):
        raise RuntimeError("Mini checkpoint cannot borrow active associative learning")
    try:
        with weights._lock:
            owners = host.owners()
            if memory._pending is not None:
                raise RuntimeError("Mini checkpoint cannot save tentative associative learning")
            topology = encode_mini_memory_topology(memory)
            with memory.policy.reserve_ram(len(topology) + 4096, "Mini associated checkpoint topology buffer"):
                data = torch.frombuffer(bytearray(topology), dtype=torch.uint8)
                _save_module_checkpoint(_image(host, data), owners, weights, path, format_name=_FORMAT,
                                        plan_hash=binding.plan_hash)
    finally:
        memory._operation.release()


def load_mini_host(plan, weights, working, path, *, growth_guard=None, expected_identity=None, runtime_profile=None,
                   expected_expert_count=None, _selected_depth=None, _selected_router=()):
    from .mini_decoder_growth import (checkpoint_mini_depth_cohorts, checkpoint_mini_expert_cohorts,
        restore_mini_checkpoint_depth, restore_mini_checkpoint_experts)
    from .mini_substrate_checkpoint import prepare_mini_memory_restore, validate_mini_memory_restored

    with _checkpoint_reader(plan, weights, path, sparse=True) as reader:
        if expected_identity is not None and reader._identity != expected_identity:
            raise ValueError("Mini connected regional checkpoint changed after verification")
        source = _ModuleCheckpointSource(_CHECKPOINT_KEY, plan, weights, reader, format_name=_FORMAT)
        spec = reader.specs.get(_TOPOLOGY)
        if (spec is None or _TOPOLOGY not in source.controls or spec.dtype is not torch.uint8
                or spec.shape != (spec.byte_count,) or spec.byte_count < 1):
            raise ValueError("Mini checkpoint has no exact associative topology stream")
        cohorts = checkpoint_mini_expert_cohorts(source, runtime_profile, tensor_root="forest.")
        depth = checkpoint_mini_depth_cohorts(source, runtime_profile, tensor_root="forest.", selected_depth=_selected_depth)
        populations = checkpoint_mini_router_populations(source, _selected_router)
        if expected_expert_count is not None and (type(expected_expert_count) is not int or len(cohorts) != expected_expert_count):
            raise ValueError("Mini connected selected host changed its retained expert census without a growth receipt")
        keys = _forest_tile_keys(plan, frozenset(name for name in source.owners if not name.startswith("memory.")),
                                 expert_cohorts=cohorts, depth_cohorts=depth, router_populations=populations)
        policy = weights.shared_resource_policy
        with policy.reserve_ram(spec.byte_count * 4 + 65536, "Mini associated checkpoint topology read"):
            raw = reader.tensor(_TOPOLOGY)
            if _digest(raw) != source.controls[_TOPOLOGY]:
                raise ValueError("Mini checkpoint associative topology changed")
            payload = bytes(_bytes_view(raw))
            with weights._lock, _mini_checkpoint_scope(weights):
                forest = construct_mini_forest(plan, weights, working, runtime_profile=runtime_profile)
                try:
                    for key in keys:
                        forest.router.synapses.allocate_block(key)
                    for population, sites in populations:
                        append_mini_router_population(forest.router, population.declaration.neurons, _selected=population)
                        for key in sites:
                            forest.router.growth[population.ordinal].synapses.allocate_block(key)
                    if cohorts:
                        restore_mini_checkpoint_experts(forest.decoder, source, cohorts)
                    if depth:
                        restore_mini_checkpoint_depth(forest.decoder, source, depth)
                    memory = prepare_mini_memory_restore(weights, payload, dimensions=plan.config.vsa_dim,
                                                         seed=plan.seed, growth_guard=growth_guard)
                    host = _attach_mini_host(forest, memory)
                    with weights.construction(from_checkpoint=True):
                        source.install(_image(host, raw), host.owners())
                        validate_mini_memory_restored(memory, payload)
                    return host
                except BaseException as error:
                    try:
                        forest.close()
                    except BaseException as cleanup:
                        error.mini_cleanup_error = cleanup
                    raise
