"""Actual Ultra branch of the existing brain slow-learning lifecycle.

The four ordinary tiers never call this module. A live execution boundary ends
at the caller's logical slow commit/rollback, not when a retained snapshot is
eventually discarded. Only the existing selected neural module scope rolls
back; valid fast substrate/working-memory admission is retained.
"""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import threading

from .ultra_native_factory import UltraRegistryDomain, REGISTRY_DOMAIN
from .ultra_slow_state_snapshot import UltraSlowStateSnapshot, UltraSlowSnapshotError
from . import ultra_native_neural_state as neural
from .connected_execution import require_joint_mutation_allowed
from .generation_invocation import current_generation_invocation
from .offload import NeuralStateResourcePause


def _pause(reason, stage):
    return NeuralStateResourcePause(reason, {"paused": True, "recoverable": True,
        "deferred": True, "stage": stage, "topologyMutationStarted": False,
        "retryBoundary": "retained logical native operation and its admitted source"})


def _guard(brain):
    require_joint_mutation_allowed(brain, operation="Ultra slow neural mutation")
    if current_generation_invocation() is not None:
        raise _pause("Ultra slow mutation waits for the active generation compute boundary", "ultra-slow-admission")
    for owner in (brain, getattr(brain, "trainer", None), getattr(brain, "_distributed_trainer", None)):
        controller = getattr(owner, "_packed_collective_controller", None)
        if controller is not None and getattr(controller, "step_id", None) is not None:
            raise _pause("Ultra slow mutation waits for the current packed collective commit", "ultra-slow-admission")


def capture(brain, modules=None):
    """Enter real gates, then call the complete typed snapshot before mutation."""
    selected = dict(modules) if modules is not None else brain._slow_transaction_modules()
    if not selected or any(getattr(brain, name, None) is not module for name, module in selected.items()):
        raise UltraSlowSnapshotError("Ultra slow scope must be the exact named modules of this brain")
    root, _modules = neural._roots(tuple(selected.values()))
    closure = neural._inspect(root)
    domains = closure.domains
    if not domains or any(type(domain) is not UltraRegistryDomain for domain in domains):
        raise UltraSlowSnapshotError("Ultra slow mutation requires the complete exact owned domain closure")
    _guard(brain)
    execution = ExitStack()
    try:
        for domain in domains: execution.enter_context(domain.slow_transaction())
        _guard(brain)
        directory = Path(brain._live_paging_cache_directory)
        policy = brain.resource_policy
        snapshot = UltraSlowStateSnapshot.capture(brain, modules=selected, resources=domains[0].resources,
            directory=directory, disk_reserve=policy.reserve_spill, allow_growth=True, prepay_restore=True)
        snapshot._execution_boundary, snapshot._execution_thread = execution, threading.get_ident()
        return snapshot
    except BaseException:
        execution.close()
        raise


def restore(brain, snapshot):
    if type(snapshot) is not UltraSlowStateSnapshot:
        raise UltraSlowSnapshotError("Ultra slow restoration requires its exact typed snapshot")
    _guard(brain)
    snapshot.restore(brain)


def maybe_grow(brain, novelty, prototype):
    """Same native threshold, but topology waits for real safe record gates."""
    next_streak = brain.novelty_streak + 1 if novelty >= brain.config.growth_novelty_threshold else max(0, brain.novelty_streak - 1)
    if next_streak < brain.config.growth_patience:
        brain.novelty_streak = next_streak
        return False
    _guard(brain)
    from .architecture_migration import assert_architecture_quiescent
    try: assert_architecture_quiescent(brain)
    except RuntimeError as error:
        raise _pause("Ultra growth waits for its retained source/collective record boundary: " + str(error), "ultra-growth-deferred") from error
    domain = brain.decoder.__dict__.get(REGISTRY_DOMAIN)
    from .ultra_connected_ownership import UltraCompositeDomain
    if type(domain) not in (UltraRegistryDomain, UltraCompositeDomain):
        raise UltraSlowSnapshotError("Ultra growth has no exact owned decoder domain")
    width = brain.config.d_model
    estimated = width * max(16, brain.config.d_ff // 2) * 3 * 12
    if not brain._allow_substrate_growth(estimated):
        raise _pause("Ultra growth waits for the existing RCC allocation reserve", "ultra-growth-resource-admission")
    scope = domain.quiescent_growth(cancelled=getattr(brain, "_learning_cancel_check", None))
    try: admitted = scope.__enter__()
    except RuntimeError as error:
        raise _pause("Ultra growth waits for the end of active native compute", "ultra-growth-deferred") from error
    try:
        brain.decoder.grow_expert(prototype.detach().reshape(-1))
        if type(domain) is UltraCompositeDomain:
            host = brain.__dict__.get("_ultra_native_host")
            from .ultra_connected_host import UltraConnectedBrainHost
            if type(host) is not UltraConnectedBrainHost or host.result.domain is not domain:
                raise UltraSlowSnapshotError("connected growth lost its actual same-brain native host")
            host.result._refresh_under_topology(admitted)
    finally: scope.__exit__(None, None, None)
    if type(domain) is UltraCompositeDomain:
        from .ultra_native_brain_host import MODULE_NAMES
        brain.core_pager.bind_names((name + ".", getattr(host.result.root, name)) for name in MODULE_NAMES)
        brain.core_pager.refresh_budget(force=True)
    brain._configure_packed_stability()
    brain.novelty_streak, brain.growth_pause = 0, None
    brain._replace_optimizer()
    brain._sync_stability_state()
    return True


__all__ = ["capture", "restore", "maybe_grow"]
