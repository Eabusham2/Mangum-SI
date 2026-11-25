"""Actual connected Ultra host/pool facade over one shared RCC authority.

Each component keeps its immutable namespace, real page pool, native domain
and lifetime. Cache targets are a PARTITION of one brain's target, never an
extra per-parent allowance. Production callers supply privately restored
parents; this module does not load a brain or authorize live-source transfer.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import threading

import torch

from .offload import NeuralStateResourcePause
from .ultra_connected_native import UltraNativeConnectedForest
from .ultra_native_brain_host import (UltraNativeBrainHost, UltraNativeCorePagingView,
    UltraRouterPagingView, UltraLegacyPagerUnsupported, MODULE_NAMES, _integer)


class UltraConnectedCorePagingView(UltraNativeCorePagingView):
    def _reserve_admission(self, byte_count, device):
        if torch.device(device).type == "cpu": return super()._reserve_admission(byte_count, device)
        from .ultra_connected_device import UltraConnectedDeviceCoordinator
        coordinator = getattr(self.host, "_device_adapter", None)
        if type(coordinator) is not UltraConnectedDeviceCoordinator:
            raise UltraLegacyPagerUnsupported("connected Ultra admission needs its actual prepared component coordinator")
        return coordinator.require_context_capacity(device, byte_count)

    def execution_status(self):
        states = tuple(domain.execution_status() for domain in self.host.result.domain.domains)
        kinds = tuple(state["exclusiveKind"] for state in states if state["exclusiveKind"] is not None)
        return {"activeReadLeases": sum(state["activeReadLeases"] for state in states),
            "exclusiveKind": None if not kinds else "connected:" + ",".join(kinds),
            "componentDomains": len(states), "componentStates": states}

    @contextmanager
    def quiescent(self, *, operation="native-connected-host-boundary"):
        if type(operation) is not str or not operation or self._closed:
            raise ValueError("connected quiescence requires an open typed operation boundary")
        with ExitStack() as scopes:
            receipts = {id(domain): scopes.enter_context(domain._execution_gate.exclusive("snapshot"))
                for domain in self.host.result.domain.domains}
            yield receipts

    def status(self):
        result = super().status()
        pools = self.host.pools
        cached, disk = sum(pool.cached_bytes for pool in pools), sum(pool.disk_bytes for pool in pools)
        result.update(mode="ultra-native-packed26-connected-real-page-pools",
            cpuHeapBytes=self.fixed_control_residency().get("cpu", 0) + cached,
            sharedPoolCachedBytes=cached, sharedPoolPhysicalDiskBytes=disk, cpuSpillBytes=disk,
            sharedPoolPinnedReaders=sum(pool.pinned_readers for pool in pools),
            pendingPoolRetirements=sum(pool.pending_retirements for pool in pools),
            actualComponentPools=len(pools), actualComponentDomains=len(self.host.result.domain.domains),
            cacheTargetsAreOneSharedPartition=True)
        return result

    def cool_to_budget(self, cpu_hot_bytes=None, *, cancelled=None):
        target = self.cpu_hot_bytes if cpu_hot_bytes is None else _integer(cpu_hot_bytes, "connected Ultra hot target")
        intrinsic = self.fixed_control_residency().get("cpu", 0)
        available, pools = max(0, target - intrinsic), self.host.pools
        previous = tuple(pool.cache_bytes for pool in pools)
        records = []
        try:
            for index, pool in enumerate(pools):
                share = available // len(pools) + int(index < available % len(pools))
                records.append(pool.set_cache_budget(share, cancelled=cancelled))
            reached = intrinsic <= target and all(record["targetReached"] for record in records)
            result = {"targetReached": reached, "requestedHotBytes": target,
                "intrinsicControlBytes": intrinsic, "sharedCacheTargetBytes": available,
                "componentTargets": tuple(pool.cache_bytes for pool in pools), "components": tuple(records)}
            self._last_trim = result
            if not reached:
                raise NeuralStateResourcePause("connected Ultra hot allocation awaits its actual shared controls/borrows", {"paused": True, **result})
        except BaseException:
            # Restore policy, not evicted cache content. Immutable authority
            # and accepted activity are untouched by a partial cache reclaim.
            for pool, old in zip(pools, previous): pool.set_cache_budget(old)
            raise
        self.cpu_hot_bytes = target
        return result

    def reclaim_for_context(self, device, needed, *, cancelled=None):
        needed = _integer(needed, "connected Ultra context request")
        if torch.device(device).type != "cpu":
            from .ultra_connected_device import UltraConnectedDeviceCoordinator
            coordinator = getattr(self.host, "_device_adapter", None)
            if type(coordinator) is not UltraConnectedDeviceCoordinator:
                raise UltraLegacyPagerUnsupported("connected Ultra requested-device activity needs its actual component coordinator")
            result = coordinator.reclaim_for_context(device, needed, cancelled=cancelled)
            self._last_trim = result
            return result
        reading = self.shared_resource_policy.status(fresh_memory_sample=True)
        deficit = max(0, needed - max(0, int(reading.get("availableSafeRamBytes") or 0)))
        records = []
        for pool in self.host.pools:
            before = pool.cached_bytes
            record = pool.trim_cache(max(0, before - deficit), cancelled=cancelled)
            deficit = max(0, deficit - (before - pool.cached_bytes))
            records.append(record)
        result = {"targetReached": deficit == 0 and all(record["targetReached"] for record in records),
            "remainingDeficitBytes": deficit, "components": tuple(records)}
        self._last_trim = result
        if not result["targetReached"]:
            raise NeuralStateResourcePause("connected context awaits actual retained packed borrows", {"paused": True, **result})
        return result

    def flush(self):
        if self._closed: raise RuntimeError("connected Ultra host is closed")
        with self.quiescent(operation="connected immutable page flush"):
            self.host.result.domain._current()
            self.host.retry_cleanup()
            collected = sum(pool.collect() for pool in self.host.pools)
        return {"immutablePagesAlreadyCommitted": True, "unreachableBatchesRemoved": collected,
            "learnedGenerationChanged": False, "actualComponentPools": len(self.host.pools)}


class UltraConnectedBrainHost:
    """Adopt only exact native lifetimes charged to the SAME ResourcePolicy."""
    def __init__(self, forest, *, parent_hosts, bridge_host, cpu_hot_bytes, budget_provider=None):
        parent_hosts = tuple(parent_hosts)
        if (type(forest) is not UltraNativeConnectedForest or forest._closed or
                type(bridge_host) is not UltraNativeBrainHost or bridge_host._closed or
                bridge_host.backend is not forest.backend or bridge_host.backend._result is not forest.bridge_result or
                len(parent_hosts) != len(forest.parents)):
            raise ValueError("connected host requires exact privately constructed parent/bridge lifetimes")
        allowed = (UltraNativeBrainHost, UltraConnectedBrainHost)
        policy = bridge_host.resources.policy
        target_device = torch.device(getattr(policy, "execution_device", "cpu"))
        if target_device.type != "cpu":
            from .optional_native_execution import ultra_native_target
            target_device = ultra_native_target(policy, target_device)
        for host, parent in zip(parent_hosts, forest.parents):
            if (type(host) not in allowed or host._closed or host.resources.policy is not policy or
                    host.result is not parent.component.result):
                raise ValueError("connected parents must share the exact new-brain RCC authority, not independent allowances")
        self.result, self.parent_hosts, self.bridge_host = forest, parent_hosts, bridge_host
        self.resources, self.pool, self.backend = bridge_host.resources, bridge_host.pool, bridge_host.backend
        self.native_identity_owner = bridge_host.native_identity_owner
        self._lock, self._phase, self._closed, self._closing = threading.RLock(), "adopt", False, False
        self._retired, self._working_continuations, self._parent_shells = [], [], ()
        self._inherited_execution_delegations = []
        self._device_adapter = None
        self.core_pager, self.router_pager = None, None
        try:
            if bridge_host.result is not None and bridge_host.result is not forest.bridge_result:
                raise ValueError("fresh bridge host has another published source")
            # This is the backend's ACTUAL journaled result, not a fabricated
            # whole-forest FactoryResult. The connected host exposes its own
            # distinct typed lifetime/result explicitly.
            bridge_host.result = forest.bridge_result
            if target_device.type != "cpu":
                from .ultra_connected_device import UltraConnectedDeviceCoordinator
                UltraConnectedDeviceCoordinator(self)
            self.core_pager = UltraConnectedCorePagingView(self, cpu_hot_bytes=cpu_hot_bytes, budget_provider=budget_provider)
            self.router_pager = UltraRouterPagingView(self)
            self.core_pager.bind_names((name + ".", getattr(forest.root, name)) for name in MODULE_NAMES)
            self.core_pager.cool_to_budget()
        except BaseException as error:
            self._phase = None
            try: self._close_views()
            except BaseException as cleanup:
                cleanup.retirement_owner = self
                raise cleanup from error
            raise
        self._phase = None

    @property
    def pools(self):
        values = [self.pool]
        for host in self.parent_hosts:
            values.extend(host.pools if type(host) is UltraConnectedBrainHost else (host.pool,))
        return tuple({id(pool): pool for pool in values}.values())

    def _retire(self, lease):
        if lease is not None: self._retired.append(lease)

    def _close_views(self):
        if self.router_pager is not None: self.router_pager.close()
        if self.core_pager is not None and self.core_pager._metadata is not None:
            self._retire(self.core_pager._metadata); self.core_pager._metadata = None
        while self._retired:
            self._retired[0].release(); self._retired.pop(0)

    def retry_cleanup(self):
        while self._retired:
            self._retired[0].release(); self._retired.pop(0)
        for owner in self._working_continuations: owner.retry_cleanup()
        if self._device_adapter is not None: self._device_adapter.retry_cleanup()
        if self.result.domain is not None: self.result.domain.retry_cleanup()
        self.bridge_host.retry_cleanup()
        for host in self.parent_hosts: host.retry_cleanup()

    def cleanup_status(self):
        return {"closed": self._closed, "closing": self._closing,
            "pendingAdapterRetirements": len(self._retired),
            "pendingPoolRetirements": sum(pool.pending_retirements for pool in self.pools),
            "actualComponentPools": len(self.pools)}

    def refresh_after_growth(self, *, cancelled=None):
        changed = self.result.refresh_topology(cancelled=cancelled)
        if changed:
            self.core_pager.bind_names((name + ".", getattr(self.result.root, name)) for name in MODULE_NAMES)
            self.core_pager.refresh_budget(force=True)
        return changed

    def close(self):
        with self._lock:
            from .ultra_inherited_imagination_observation import require_inherited_artifact_retirement
            require_inherited_artifact_retirement(self)
            if self._phase is not None: raise RuntimeError("cannot close connected host during ownership publication")
            if self._closed: return self.cleanup_status()
            self._phase, self._closing = "close", True
            try:
                self.retry_cleanup()
                for owner in self._working_continuations: owner.close()
                for owner in self._inherited_execution_delegations: owner.close()
                self._close_views()
                # The composite first withdraws global activity/bridges while
                # EVERY parent domain is still alive for the genuine gate.
                # Private shell custody then retires its working/SQL/services
                # before that child's native result/pool, in normal close order.
                self.result.close(adopted=False)
                if self._device_adapter is not None: self._device_adapter.close()
                for shell in self._parent_shells: shell.close()
                for host in self.parent_hosts: host.close()
                self.bridge_host.close()
                self._closed = True
                self.core_pager._closed = True
                return self.cleanup_status()
            except BaseException as error:
                error.retirement_owner = self
                raise
            finally: self._phase = None


__all__ = ["UltraConnectedBrainHost", "UltraConnectedCorePagingView"]
