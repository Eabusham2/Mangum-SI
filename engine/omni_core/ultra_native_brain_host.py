"""One explicitly owned Ultra forest for the existing AdaptiveBrain modules.

This is not another brain/model: decoder, memory bridge, idea adapter, router,
liquid controller, modalities and the plain native memory owner are the exact
objects installed on AdaptiveBrain. One constructor journal, page pool and
registry/execution domain own them all. The public tier remains separately
guarded. Device placement and older archives are never guessed here.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from pathlib import Path
import threading

import torch
from torch import nn

from .offload import NeuralStateResourcePause
from .ultra_host_resources import UltraHostResources
from .ultra_native_construction import UltraNativeConstruction
from .ultra_paged_connections import UltraPagePool
from .ultra_torch import UltraTorchMatrixOwner, UltraPackedEmbedding, _ROW_TILE, _COLUMN_TILE, _BATCH_TILE
from .ultra_torch_cortex import UltraTorchCorticalRegion
from .ultra_native_architecture import ultra_fresh_inventory


MODULE_NAMES = ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities")
_MAX_BYTES = (1 << 53) - 1


class UltraLegacyPagerUnsupported(ValueError):
    """An old16 optimization/load is not proof for actual packed26 owners."""


def _integer(value, name):
    if type(value) is not int or not 0 <= value <= _MAX_BYTES:
        raise ValueError(name + " needs an exact nonnegative safe byte count")
    return value


def _shape(config):
    return {"dModel": config.d_model, "layers": config.n_layers, "feedForward": config.d_ff,
        "nHeads": config.n_heads, "vsaDimensions": config.vsa_dim, "routerNeurons": config.router_neurons,
        "modalityChannels": config.modality_channels, "imageSize": config.image_size,
        "audioSamples": config.audio_samples, "videoFrames": config.video_frames,
        "workingMemoryItems": config.working_memory_slots,
        "workspaceLatents": max(8, config.working_memory_slots // 4), "vocabSize": config.vocab_size,
        "liquidMode": config.liquid_mode}


def constructor_envelopes(config):
    """Conservative pre-admission from the actual native constructor map."""
    inventory = ultra_fresh_inventory(_shape(config))
    count = inventory["projectionOwners"]
    return {"metadata_budget_bytes": 131072 + count * 16384 + config.n_layers * 4096,
        "auxiliary_budget_bytes": 65536 + count * 128 + config.router_neurons * 32 +
            config.n_layers * config.d_model * 16,
        "build_scratch_bytes": 256 * 1024}


def _projection_minimum(owner):
    rows, columns = min(owner.matrix.rows, _ROW_TILE), min(owner.matrix.columns, _COLUMN_TILE)
    encoded = rows * sum((columns * bits + 7) // 8 for bits in (2, 5, 4))
    if owner.bias_matrix is not None:
        width = min(owner.bias_matrix.columns, _COLUMN_TILE)
        encoded = max(encoded, sum((width * bits + 7) // 8 for bits in (2, 5, 4)))
    # Exact base projection admission expressions used by the actual adapter
    # and paged resident_tile. Independent parallel contacts add their actual
    # per-operation charges; they are not silently coalesced into this floor.
    outer = 32768 + rows * columns * 16 + _BATCH_TILE * (rows + columns) * 128
    decode = 8192 + rows * columns * 96
    return encoded, outer + decode


class UltraNativeCorePagingView:
    """Truthful typed view, not fabricated legacy _owners/buffer records."""
    ultraNativePaging = True
    chunk_bytes = 65536

    def __init__(self, host, *, cpu_hot_bytes, budget_provider=None):
        self.host, self.cpu_hot_bytes, self.budget_provider = host, _integer(cpu_hot_bytes, "Ultra hot cache"), budget_provider
        self.shared_resource_policy = host.resources.policy
        self.reserve_disk = host.resources.policy.require_disk
        self.reserve_admission = self._reserve_admission
        self.regional_execution_epoch = None
        self._names, self._metadata, self._closed = {}, None, False
        self._last_budget, self._last_trim = {}, {}

    @property
    def _owners(self):
        raise UltraLegacyPagerUnsupported("legacy16 pager owner/device/buffer records cannot represent Ultra26; use typed native authority APIs")

    def canonical_owners(self):
        return () if self.host.result is None else self.host.result.owners

    def named_authorities(self):
        return dict(self._names)

    def bind_names(self, roots):
        if self.host.result is None or self._closed:
            raise RuntimeError("Ultra names require a published open native forest")
        roots = tuple(roots)
        canonical = {id(owner): owner for owner in self.canonical_owners()}
        size = 65536 + len(canonical) * 2048
        lease = self.host.resources.hooks().acquire(size, "Ultra native authority name index")
        names = {}
        try:
            for prefix, root in roots:
                if type(prefix) is not str or not isinstance(root, nn.Module):
                    raise TypeError("Ultra names require exact module roots and textual prefixes")
                for name, module in root.named_modules():
                    if type(module) is UltraTorchMatrixOwner:
                        if canonical.get(id(module)) is not module:
                            raise ValueError("Ultra name index contains foreign authority")
                        names[prefix + name] = module
            if {id(owner) for owner in names.values()} != set(canonical):
                raise ValueError("Ultra name index omits an actual native projection owner")
        except BaseException:
            self.host._retire(lease)
            self.host.retry_cleanup()
            raise
        prior, self._metadata, self._names = self._metadata, lease, names
        if prior is not None:
            self.host._retire(prior)
            self.host.retry_cleanup()

    def _reserve_admission(self, byte_count, device):
        _integer(byte_count, "Ultra compute admission")
        if torch.device(device).type != "cpu":
            raise UltraLegacyPagerUnsupported("Ultra device activity allocation is not yet verified; no implicit CPU/device migration")
        status = self.shared_resource_policy.status(estimated_ram_bytes=byte_count)
        if status.get("memoryPressure"):
            raise NeuralStateResourcePause("Ultra native bounded activity awaits its existing RCC allocation", status)

    def fixed_control_residency(self):
        """Actual fixed buffers/codes, deduplicated by physical storage.

        Learned signed26 codes and quantization remainders are compact integer
        authority, not floating matrix masters. Invocation cursors/tapes/pages
        are separately admitted and are deliberately not static placement floors.
        """
        result, seen = {}, set()
        root = None if self.host.result is None else self.host.result.module
        if root is None or self.host.result._closed: return result
        for module in root.modules():
            for value in module._buffers.values():
                if not isinstance(value, torch.Tensor): continue
                storage = value.untyped_storage()
                identity = (str(value.device), storage._cdata)
                if identity not in seen:
                    seen.add(identity)
                    result[str(value.device)] = result.get(str(value.device), 0) + storage.nbytes()
        for region in self.host.result.cortical_regions:
            for families in (region.control_owner.codes, region.control_owner.remainders):
                for controls in families.values():
                    for value in controls.values():
                        pointer, length = value.buffer_info()
                        identity = ("array", pointer, length * value.itemsize)
                        if identity not in seen:
                            seen.add(identity)
                            result["cpu"] = result.get("cpu", 0) + length * value.itemsize
            result["cpu"] = result.get("cpu", 0) + 44
        # Paged projection controls keep only the numeric policy header in RAM.
        result["cpu"] = result.get("cpu", 0) + 16 * len(self.canonical_owners())
        return result

    def execution_status(self):
        if self.host.result is None:
            return {"activeReadLeases": 0, "exclusiveKind": None, "constructionInProgress": True}
        return self.host.result.registry_domain.execution_status()

    @contextmanager
    def quiescent(self, *, operation="native-host-boundary"):
        if type(operation) is not str or not operation:
            raise ValueError("Ultra quiescence requires its actual operation label")
        if self.host.result is None or self._closed:
            raise RuntimeError("Ultra quiescence requires its published live domain")
        with self.host.result.registry_domain._execution_gate.exclusive("snapshot") as receipt:
            yield receipt

    def status(self):
        result, pool = self.host.result, self.host.pool
        owners = self.canonical_owners()
        open_owners = tuple(owner for owner in owners if not owner._closed)
        learned = sum(owner.matrix.packed_authoritative_bytes +
            (0 if owner.bias_matrix is None else owner.bias_matrix.packed_authoritative_bytes) for owner in open_owners)
        maxima = [_projection_minimum(owner) for owner in open_owners]
        controls = self.fixed_control_residency()
        recurrences = () if result is None else result.recurrence_owners
        router = max((owner.tile_bytes + (owner.pre_neurons + owner.post_neurons) * 32 for owner in recurrences), default=0)
        regions = () if result is None else result.cortical_regions
        readout = 0
        if result is not None:
            for module in result.module.modules():
                region = getattr(module, "_ultra_cortical_region", None)
                embedding = getattr(module, "embedding", None)
                if type(region) is UltraTorchCorticalRegion and type(embedding) is UltraPackedEmbedding:
                    readout += region.width * {torch.float32: 4, torch.float64: 8}[embedding.output_dtype]
        maximum = max((owner.matrix.packed_authoritative_bytes +
            (0 if owner.bias_matrix is None else owner.bias_matrix.packed_authoritative_bytes) for owner in open_owners), default=0)
        return {"mode": "ultra-native-packed26-shared-page-pool", "ultraNativePaging": True,
            "weightAuthority": "immutable-packed26-generations-with-independent-contact-identities",
            "fp32WeightMaster": False, "checkpointWritableMapped": False, "hardCpuRssBound": False,
            "cpuHeapBytes": controls.get("cpu", 0) + pool.cached_bytes,
            "cpuMappedLogicalBytes": 0, "cpuMappedAllocatedBytes": 0,
            "cpuMappedAllocationBasis": "no-mmap-explicit-bounded-page-reads",
            "cpuHotTargetBytes": self.cpu_hot_bytes, "acceleratorAdmittedBytes": 0,
            "acceleratorAdmittedByDevice": {}, "acceleratorPackedBudgetBytes": 0,
            "registeredPackedOwners": len(open_owners), "canonicalPackedProjectionOwners": len(open_owners),
            "maximumPackedOwnerBytes": maximum, "totalPackedOwnerBytes": learned,
            "minimumPackedTileBytes": max((value[0] for value in maxima), default=0),
            "minimumPackedTileScratchBytes": max((value[1] for value in maxima), default=0),
            "minimumRouterActivityTileBytes": router, "corticalReadoutBytesPerToken": readout,
            "corticalControlOwners": len(regions), "controlResidencyIncludesLiveCursors": False,
            "sharedPoolCachedBytes": pool.cached_bytes, "sharedPoolPhysicalDiskBytes": pool.disk_bytes,
            "sharedPoolPinnedReaders": pool.pinned_readers, "pendingPoolRetirements": pool.pending_retirements,
            "pinnedOwners": sum(owner._mutation_phase is not None or "_ultra_native_deferred_step" in vars(owner)
                for owner in open_owners), "pinnedOwnersBasis": "actual-projection-mutation-or-deferred-learning-phase",
            "activeDomainReadLeases": self.execution_status().get("activeReadLeases", 0),
            "cpuSpillBytes": pool.disk_bytes, "sharedBudget": dict(self._last_budget),
            "lastActualCacheReclaim": dict(self._last_trim), "deviceActivityAllocationVerified": False,
            "legacyOwnerBufferApiAvailable": False, "constructionInProgress": result is None,
            "closed": self._closed, "cleanup": self.host.cleanup_status()}

    def cool_to_budget(self, cpu_hot_bytes=None, *, cancelled=None):
        target = self.cpu_hot_bytes if cpu_hot_bytes is None else _integer(cpu_hot_bytes, "Ultra hot target")
        intrinsic = self.fixed_control_residency().get("cpu", 0)
        result = self.host.pool.set_cache_budget(max(0, target - intrinsic), cancelled=cancelled)
        self._last_trim = result
        if not result["targetReached"] or intrinsic > target:
            raise NeuralStateResourcePause("Ultra hot allocation cannot evict active borrows or intrinsic compact controls", {
                "paused": True, "intrinsicControlBytes": intrinsic, "requestedHotBytes": target, **result})
        self.cpu_hot_bytes = target
        return result

    def refresh_budget(self, *, force=False):
        if type(force) is not bool: raise TypeError("Ultra budget refresh force must be boolean")
        if self.budget_provider is not None:
            budget = self.budget_provider(self.status())
            if type(budget) is not dict: raise TypeError("Ultra budget provider must return actual typed policy fields")
            self._last_budget = dict(budget)
            target = _integer(budget["liveCoreHotBytes"], "Ultra selected hot budget")
            return self.cool_to_budget(target)
        return self.cool_to_budget()

    def reclaim_for_context(self, device, needed, *, cancelled=None):
        needed = _integer(needed, "Ultra context request")
        if torch.device(device).type != "cpu":
            raise UltraLegacyPagerUnsupported("Ultra context device reclaim lacks a verified nonCPU activity adapter")
        reading = self.shared_resource_policy.status(fresh_memory_sample=True)
        available = max(0, int(reading.get("availableSafeRamBytes") or 0))
        deficit = max(0, needed - available)
        target = max(0, self.host.pool.cached_bytes - deficit)
        result = self.host.pool.trim_cache(target, cancelled=cancelled)
        self._last_trim = result
        if not result["targetReached"]:
            raise NeuralStateResourcePause("Ultra context is waiting for an actual borrowed packed tile", {"paused": True, **result})
        return result

    def flush(self):
        if self.host.result is None or self._closed: raise RuntimeError("Ultra host is not published/open")
        state = self.execution_status()
        if state["activeReadLeases"] or state["exclusiveKind"] is not None:
            raise RuntimeError("Ultra flush awaits its genuine completed compute/learning boundary")
        self.host.result.registry_domain._current()
        self.host.retry_cleanup()
        return {"immutablePagesAlreadyCommitted": True, "unreachableBatchesRemoved": self.host.pool.collect(),
            "learnedGenerationChanged": False}

    def observation(self, module_name, *, enabled, start=0, count=64, capture_id=None):
        return {"available": False, "enabled": False, "module": module_name, "observed": False,
            "observation": None, "reason": "legacy16-forward-observation-is-not-an-Ultra26-activity-proof"}

    def construction(self, **_kwargs):
        raise UltraLegacyPagerUnsupported("Ultra construction must use its one typed native backend/domain")

    def finish_load(self):
        raise UltraLegacyPagerUnsupported("Ultra load completion requires its complete typed neural checkpoint adapter")

    def observe_learning_owners(self, _modules):
        raise UltraLegacyPagerUnsupported("old16 Auto learning observers cannot qualify Ultra26 owners")

    @property
    def learning_revision(self):
        raise UltraLegacyPagerUnsupported("Ultra learning evidence requires its typed complete learned signature")

    @property
    def mutation_revision(self):
        raise UltraLegacyPagerUnsupported("Ultra cache evidence requires its typed complete learned signature")

    def retire_learning_observation(self):
        raise UltraLegacyPagerUnsupported("no legacy16 learning observer was installed on the Ultra host")

    def execution_counters(self):
        raise UltraLegacyPagerUnsupported("old16 kernel transfer counters are not evidence for Ultra26 execution")

    def close(self):
        return self.host.close()


class UltraRouterPagingView:
    """A real recurrence status view, not a second memory/cache allocation."""
    def __init__(self, host):
        self.host, self._closed = host, False
        self.resource_policy = host.resources.policy
        self.hot_bytes, self.journal_ram_bytes = 0, 0
        self._metadata = host.resources.hooks().acquire(4096, "Ultra shared router paging view")

    @property
    def _active(self):
        state = self.host.core_pager.execution_status()
        return state.get("activeReadLeases", 0) + int(state.get("exclusiveKind") is not None)

    @property
    def tile_bytes(self): return self.host.core_pager.status()["minimumRouterActivityTileBytes"]

    def status(self):
        result = self.host.result
        recurrences = () if result is None else result.recurrence_owners
        traces = sum((owner.pre_neurons + owner.post_neurons) * 4 + 16 for owner in recurrences if not owner._closed)
        return {"mode": "ultra-native-shared-packed-pool-recurrence-view", "ultraNativePaging": True,
            "cpuHeapBytes": traces, "registeredFieldOwners": len(recurrences), "registeredStateBytes": traces,
            "mappedLogicalBytes": 0, "mappedAllocatedBytes": 0, "mappedHotRetainedBytesEstimate": 0,
            "sharedPackedCacheSeparatelyBilled": False, "tileBytes": self.tile_bytes, "journalRamBytes": 0,
            "activeOperations": self._active, "checkpointWritableMapped": False, "closed": self._closed}

    def cool_to_budget(self):
        return self.host.core_pager.cool_to_budget()

    def flush(self): return self.host.core_pager.flush()

    def construction(self, **_kwargs):
        raise UltraLegacyPagerUnsupported("Ultra recurrence must join its typed native construction domain")

    def close(self):
        if self._metadata is not None:
            self._metadata.release(); self._metadata = None
        self._closed = True


class UltraNativeBrainHost:
    def __init__(self, policy, directory, owner_id, *, seed, cpu_hot_bytes,
                 budget_provider=None, envelopes=None, cancelled=None, _canonical_restore_custody=None):
        if str(getattr(policy, "execution_device", "cpu")) != "cpu":
            from .ultra_private_restore import UltraCompleteRestorePlan
            from .ultra_connected_restore import UltraConnectedRestorePlan
            from .ultra_fresh_device import UltraFreshDeviceSource
            if type(_canonical_restore_custody) not in(UltraCompleteRestorePlan,UltraConnectedRestorePlan,UltraFreshDeviceSource):
                raise UltraLegacyPagerUnsupported("Ultra constructor currently verifies CPU activity only; no silent device fallback")
            _canonical_restore_custody.require_native_construction(policy, owner_id, directory)
        elif _canonical_restore_custody is not None:
            raise UltraLegacyPagerUnsupported("canonical accelerator restore custody cannot replace a CPU construction")
        self.resources = UltraHostResources(policy)
        self.native_identity_owner = str(owner_id)
        self._lock, self._phase, self._closed, self._closing = threading.RLock(), "construct", False, False
        self._retired, self.result, self.backend, self.pool = [], None, None, None
        self.core_pager, self.router_pager = None, None
        try:
            namespace = "brain-ultra:" + hashlib.sha256(str(owner_id).encode()).hexdigest()
            self.pool = UltraPagePool(Path(directory), namespace, page_bytes=65536,
                cache_bytes=_integer(cpu_hot_bytes, "Ultra selected packed cache"),
                max_disk_bytes=_MAX_BYTES, max_metadata_bytes=_MAX_BYTES,
                resources=self.resources.hooks(), reserve_spill=self.resources.reserve_spill)
            from .ultra_native_kernel import UltraProjectionExecutor, load_packaged_ultra_kernel
            self.backend = UltraNativeConstruction(namespace, seed=seed, resources=self.resources.hooks(),
                executor=UltraProjectionExecutor(native=load_packaged_ultra_kernel()),
                page_pool=self.pool, cancelled=cancelled, **(envelopes or {}))
            self.core_pager = UltraNativeCorePagingView(self, cpu_hot_bytes=cpu_hot_bytes, budget_provider=budget_provider)
            self.router_pager = UltraRouterPagingView(self)
        except BaseException:
            self._phase = None
            self.close()
            raise
        self._phase = None

    def _retire(self, lease):
        if lease is not None: self._retired.append(lease)

    def retry_cleanup(self):
        while self._retired:
            self._retired[0].release(); self._retired.pop(0)
        for owner in self.__dict__.get("_working_continuations", ()):
            owner.retry_cleanup()
        if self.result is not None:
            for region in self.result.cortical_regions:
                region.control_owner.retry_cleanup()
            for owner in self.result.owners:
                owner.retry_retired_leases()
            for owner in self.result.recurrence_owners:
                owner.retry_cleanup()
        if self.backend is not None: self.backend.retry_cleanup()
        if self.pool is not None: self.pool.retry_cleanup()

    def build(self, source, *, metaplasticity=True, stability_strength=.025):
        with self._lock:
            if self._phase is not None or self._closed or self.result is not None:
                raise RuntimeError("Ultra brain host construction is closed, active or already published")
            self._phase = "build"
            try:
                with torch.device("cpu"):
                    result = self.backend.build(source)
                self.result = result
                root = result.module
                if set(root._modules) != set(MODULE_NAMES) or not hasattr(root, "memory"):
                    raise ValueError("Ultra host must publish the same six native modules and plain memory together")
                if len({id(root._modules[name]) for name in MODULE_NAMES}) != len(MODULE_NAMES):
                    raise ValueError("Ultra host cannot substitute shared aliases for the six existing functional modules")
                for owner in result.owners:
                    owner.configure_packed_stability(enabled=metaplasticity, strength=stability_strength)
                self.core_pager.bind_names((name + ".", getattr(root, name)) for name in MODULE_NAMES)
                return root
            except BaseException:
                self._phase = None
                self.close()
                raise
            finally:
                self._phase = None

    def cleanup_status(self):
        return {"closed": self._closed, "closing": self._closing, "pendingAdapterRetirements": len(self._retired),
            "pendingPoolRetirements": 0 if self.pool is None else self.pool.pending_retirements}

    def close(self):
        with self._lock:
            if self._phase is not None: raise RuntimeError("cannot close Ultra host during construction/publication")
            if self._closed: return self.cleanup_status()
            self._phase, self._closing = "close", True
            try:
                if self.result is not None:
                    from .native_sensory_feedback import require_sensory_outputs_retired
                    require_sensory_outputs_retired(self.result.module)
                self.retry_cleanup()
                for owner in self.__dict__.get("_working_continuations", ()):
                    owner.close()
                if self.router_pager is not None: self.router_pager.close()
                if self.result is not None: self.result.close()
                device_adapter = getattr(self, "_device_adapter", None)
                if device_adapter is not None: device_adapter.close()
                if self.backend is not None: self.backend.close()
                if self.core_pager is not None and self.core_pager._metadata is not None:
                    self.core_pager._metadata.release(); self.core_pager._metadata = None
                if self.pool is not None: self.pool.retry_cleanup(); self.pool.close()
                self.resources.close()
                self._closed = True
                if self.core_pager is not None: self.core_pager._closed = True
                return self.cleanup_status()
            except BaseException as error:
                error.retirement_owner = self
                raise
            finally: self._phase = None


def construct_brain_modules(brain, *, loading_checkpoint=False, connected_descriptor=None, cancelled=None):
    """Called only by the explicit Ultra constructor branch, never old tiers."""
    if loading_checkpoint or connected_descriptor is not None:
        raise UltraLegacyPagerUnsupported("Ultra native checkpoint/connected loading requires its typed complete restore path, not an older tensor archive")
    if (getattr(brain.config, "native_architecture", None) or {}).get("formatVersion") == 4:
        raise UltraLegacyPagerUnsupported("a native connected descriptor requires verified component construction, never a fresh summed-width decoder")
    if torch.device(brain.device).type != "cpu":
        raise UltraLegacyPagerUnsupported("Ultra device activity allocation is not yet verified; requested device was not replaced")
    config = brain.config
    budget = brain._native_core_budget_for_device({})
    from .ultra_fresh_device import fresh_native_construction_source,bind_fresh_native_birth
    source=fresh_native_construction_source(brain)
    host,root=construct_unpublished_brain_host(config, brain.resource_policy, brain._live_paging_cache_directory,
        brain.brain_id, cpu_hot_bytes=budget["liveCoreHotBytes"], budget_provider=brain._native_core_budget_for_device,
        growth_guard=brain._allow_substrate_growth,cancelled=cancelled,_canonical_restore_custody=source)
    bind_fresh_native_birth(brain,host,root)
    return host,root


def native_brain_source(config, *, growth_guard=None):
    """Trusted source constructor, invoked only inside one explicit backend.

    The descriptor/host caller validates its configuration before calling.
    This neither initializes an AdaptiveBrain nor publishes metadata/save files.
    """
    from .native_projection_construction import _FACTORY
    if type(_FACTORY.get()) is not UltraNativeConstruction:
        raise UltraLegacyPagerUnsupported("native brain source requires its exact active unpublished Ultra construction scope")
    from .model import OmniDecoder, PackedAdaptiveBitLinear as BitLinear
    from .spiking import AssociativeSpikingRouter
    from .liquid import LiquidController
    from .modalities import ModalityHub
    from .vsa import NeuralSubstrate
    from .native_projection_construction import construct_native_substrate
    from .ultra_source_initialization import construct_native_decoder_source
    root = nn.Module()
    root.decoder = construct_native_decoder_source(config)
    root.memory_bridge = BitLinear(config.vsa_dim, config.idea_dim, bias=True)
    root.idea_adapter = nn.Sequential(BitLinear(config.idea_dim, config.idea_dim * 2, bias=True), nn.SiLU(),
        BitLinear(config.idea_dim * 2, config.idea_dim, bias=True))
    root.router = AssociativeSpikingRouter(config.idea_dim, config.router_neurons,
        leak=config.membrane_leak, threshold=config.firing_threshold, learning_rate=config.stdp_learning_rate,
        tau_pre=config.stdp_tau_pre, tau_post=config.stdp_tau_post, a_plus=config.stdp_a_plus,
        a_minus=config.stdp_a_minus, metaplasticity_rate=config.metaplasticity_rate if config.metaplasticity else 0.)
    root.liquid = LiquidController(config.idea_dim, mode=config.liquid_mode, solver_steps=config.liquid_steps)
    root.modalities = ModalityHub(config)
    root.memory = construct_native_substrate(NeuralSubstrate, (config.vsa_dim,),
        {"seed": config.seed, "growth_guard": growth_guard})
    return root


def construct_unpublished_brain_host(config, resource_policy, cache_parent, owner_id, *, cpu_hot_bytes,
                                     budget_provider=None, growth_guard=None, cancelled=None, _canonical_restore_custody=None):
    """Fresh private exact forest for NEW creation or trusted typed restore.

    Restore must use an independently validated descriptor/configuration and
    empty private cache directory, then restore/check all learned owners BEFORE
    assigning application fields. This function never loads a legacy archive,
    bypasses host permissions, calls save, or mutates an existing app brain.
    """
    if getattr(config, "hardware_tier", None) != "ultra-workstation":
        raise ValueError("unpublished Ultra construction requires an explicit Ultra configuration")
    from .ultra_source_initialization import source_initialization
    cache_parent = Path(cache_parent)
    source, host = source_initialization(config, resource_policy, owner_id, cache_parent), None
    try:
        with source:
            host = UltraNativeBrainHost(resource_policy, cache_parent / "ultra-native", owner_id,
                seed=config.seed, cpu_hot_bytes=cpu_hot_bytes, budget_provider=budget_provider,
                envelopes=constructor_envelopes(config), cancelled=cancelled, _canonical_restore_custody=_canonical_restore_custody)
            source.bind_host(host)
            root = host.build(lambda: native_brain_source(config, growth_guard=growth_guard),
                metaplasticity=config.metaplasticity, stability_strength=config.slow_stability_strength)
            from .ultra_substrate_paging import migrate_ultra_substrate_to_paged
            migrate_ultra_substrate_to_paged(root.memory, cache_parent / "ultra-memory",
                reserve_spill=host.resources.reserve_spill, cancelled=cancelled)
            source.finish(host, root)
        return host, root
    except BaseException as operation:
        source.abort(host)
        try: source.retry_cleanup()
        except BaseException as cleanup:
            cleanup.operation_error, cleanup.retirement_owner = operation, source
            raise cleanup from operation
        raise


__all__ = ["UltraNativeBrainHost", "UltraNativeCorePagingView", "UltraRouterPagingView",
    "UltraLegacyPagerUnsupported", "constructor_envelopes", "construct_brain_modules", "MODULE_NAMES",
    "native_brain_source", "construct_unpublished_brain_host"]
