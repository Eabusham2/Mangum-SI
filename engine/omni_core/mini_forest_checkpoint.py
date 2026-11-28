"""Atomic full module-forest snapshots with exact deferred Mini restoration."""
from .basic_router_layout import router_block_address, router_block_recipe
from .mini_checkpoint_context import _mini_checkpoint_scope
from .mini_decoder_checkpoint import (
    _CHECKPOINT_KEY, _ModuleCheckpointSource, _checkpoint_reader, _save_module_checkpoint,
)
from .mini_native_forest import _ISSUED, construct_mini_forest


_FORMAT = "omni-mini-native-six-root-1"
_BLOCK = "router.synapses.blocks."


def save_mini_forest(forest, path):
    binding = _ISSUED.get(forest)
    if binding is None:
        raise ValueError("Mini checkpoint requires an issued forest")
    with binding.weights._lock:
        _save_module_checkpoint(forest, forest.owners(), binding.weights, path,
                                format_name=_FORMAT, plan_hash=binding.plan_hash)


def _forest_tile_keys(plan, durable, *, expert_cohorts=(), depth_cohorts=(), router_populations=()):
    born = (frozenset(item.qualified_name for item in plan.owner_declarations)
            | frozenset(row.recipe.declaration.qualified_name for cohort in (*expert_cohorts, *depth_cohorts) for row in cohort.owners)
            | frozenset(recipe.qualified_name for population, sites in router_populations
                for recipe in (*population.recipes, *(router_block_recipe(population.declaration, site) for site in sites))))
    if not born <= durable:
        raise ValueError("Mini forest checkpoint omitted a born owner")
    router = next(item.declaration for item in plan.requests if item.module_path == "router" and item.kind == "router")
    keys = []
    for name in durable - born:
        if not name.startswith(_BLOCK):
            raise ValueError("Mini forest checkpoint has an undeclared extra owner")
        key = name.removeprefix(_BLOCK)
        keys.append((router_block_address(router, key)[:2], key))
    return tuple(key for _, key in sorted(keys))


def load_mini_forest(plan, weights, working, path, *, runtime_profile=None):
    """Restore all six roots and router topology, or publish none of them."""
    from .mini_decoder_growth import checkpoint_mini_expert_cohorts, restore_mini_checkpoint_experts

    with _checkpoint_reader(plan, weights, path, sparse=True) as reader:
        source = _ModuleCheckpointSource(_CHECKPOINT_KEY, plan, weights, reader, format_name=_FORMAT)
        cohorts = checkpoint_mini_expert_cohorts(source, runtime_profile, tensor_root="")
        keys = _forest_tile_keys(plan, frozenset(source.owners), expert_cohorts=cohorts)
        with weights._lock, _mini_checkpoint_scope(weights):
            forest = construct_mini_forest(plan, weights, working, runtime_profile=runtime_profile)
            try:
                for key in keys:
                    forest.router.synapses.allocate_block(key)
                if cohorts:
                    restore_mini_checkpoint_experts(forest.decoder, source, cohorts)
                with weights.construction(from_checkpoint=True):
                    source.install(forest, forest.owners())
                return forest
            except BaseException as error:
                try:
                    forest.close()
                except BaseException as cleanup:
                    error.mini_cleanup_error = cleanup
                raise
