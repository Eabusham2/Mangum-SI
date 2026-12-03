"""Complete Ultra activity proof for the existing same-owner CPU wave gate.

No learned owner is copied and no schedule is qualified on import. A live
frontier supplies independent activity forks; the portable cortical codec
covers all six roles, readout history and queued coordination, including the
UNCOMMITTED result candidate that a tensor-only checksum cannot observe.
Genuine MPS waves use the separate fixed, ordered actual-mode cohort. CUDA
is not inferred from a storage grant or a CPU packed-operator implementation.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack, nullcontext
import hashlib
import json
import math

import torch

from .cached_whole_operation_native import NativeCachedWholeOperationOps
from .decoder_execution_native import NativeDecoderExecutionOps, _tensor_guard
from .ultra_native_cortical_runtime import UltraGenerationActivity, UltraGenerationActivityState
from .whole_path_execution import digest
from .accelerator_storage import OPTIONAL_STORAGE_BACKENDS
from .standard_best_work_cohort import StandardBestWorkHost


class UltraWaveProofCleanupError(RuntimeError):
    def __init__(self, owner, cause, operation_error=None):
        self.retirement_owner, self.cleanup_error = owner, cause
        self.operation_error = operation_error
        super().__init__("Ultra wave proof retains its original activity/RAM cleanup owner")


def _cleanup(owner, close, operation=None):
    try:
        close()
    except BaseException as error:
        if isinstance(operation, (InterruptedError, KeyboardInterrupt)):
            operation.cleanup_error = error
            if getattr(operation, "retirement_owner", None) is None:
                operation.retirement_owner = owner
            raise operation from error
        raise UltraWaveProofCleanupError(owner, error, operation) from error


@contextmanager
def _proof_ram(policy, size, purpose):
    lease = policy.reserve_ram(size, purpose)
    operation = None
    try:
        yield
    except BaseException as error:
        operation = error
        raise
    finally:
        _cleanup(lease, lease.release, operation)


class UltraBestWorkHost(StandardBestWorkHost):
    """Use real Ultra pool I/O, never the deliberately absent legacy pager."""

    def topology_sha(self):
        from .regional_execution import topology_identity
        return digest(topology_identity(self.brain._regional_topology()))

    @contextmanager
    def observation_resources(self, candidate, budget_sha):
        from .ultra_best_work_recall import ultra_recall_rows
        sources = {id(source): source for _path, _region, _binding, source in
            ultra_recall_rows(self.brain.decoder, self.brain.resource_policy) if source is not None}
        caches = {id(source._paged_authority.cache): source._paged_authority.cache
            for source in sources.values() if source._paged_authority is not None}
        with ExitStack() as observed:
            for cache in caches.values(): observed.enter_context(cache.observe_execution_io())
            with super().observation_resources(candidate, budget_sha) as resources:
                yield resources

    def counters(self):
        brain = self.brain
        from .ultra_native_brain_host import UltraNativeBrainHost
        from .ultra_connected_host import UltraConnectedBrainHost
        host = brain.__dict__.get("_ultra_native_host")
        if (type(host) not in (UltraNativeBrainHost, UltraConnectedBrainHost) or host._closed or host._closing
                or host.resources.policy is not brain.resource_policy or brain.device.type not in {"cpu", "mps"} | OPTIONAL_STORAGE_BACKENDS
                or torch.device(brain.resource_policy.execution_device).type != brain.device.type):
            raise ValueError("Ultra wave counters need the actual same-allocation native host")
        # PRIVATE_OPERATION disables measured off-home projection routing.
        # CPU routes have no device work. MPS uses its one actual shared
        # allocator's completed transfer/tile residency counters, once.
        pools = host.pools if type(host) is UltraConnectedBrainHost else (host.pool,)
        readings = tuple(pool.execution_io_counters() for pool in pools)
        packed = {name: sum(row[name] for row in readings) for name in ("coreReadBytes", "coreWriteBytes")}
        from .ultra_best_work_recall import ultra_recall_rows
        sources = {id(source): source for _path, _region, _binding, source in
            ultra_recall_rows(brain.decoder, brain.resource_policy) if source is not None}
        caches = {id(source._paged_authority.cache): source._paged_authority.cache
            for source in sources.values() if source._paged_authority is not None}
        for cache in caches.values():
            row = cache.execution_io_counters()
            for name in packed:
                packed[name] = None if packed[name] is None or row[name] is None else packed[name] + row[name]
        pager = brain.working_attention_pager
        device = {"coreTransferBytes": 0, "corePageIns": 0, "corePageOuts": 0, "activationTransferBytes": 0}
        if brain.device.type != "cpu":
            from .ultra_app_activity import _adapter
            device = _adapter(brain).allocator.execution_counters()
        return {**packed, **device,
            "attentionReadBytes": pager._metrics["bytesRead"],
            "attentionWriteBytes": pager._metrics["bytesWritten"]}


class UltraBestWorkOps(NativeCachedWholeOperationOps):
    """Closed actual Ultra forest plus full invocation/result/source proof."""

    def _native_scope(self):
        if self.brain.device.type == "cpu": return nullcontext()
        from .ultra_app_activity import native_activity_scope
        return native_activity_scope(self.brain)

    def _device_hash(self, value, *, raw=False):
        from .ultra_device_tensor_state import UltraDeviceTensorFamily
        from .ultra_app_activity import _adapter
        if (type(value) is not torch.Tensor or value.device.type not in {"mps"} | OPTIONAL_STORAGE_BACKENDS
                or str(value.device).replace("mps:0", "mps") != str(self.brain.device).replace("mps:0", "mps")):
            raise ValueError("Ultra exact device hash requires its actual selected native Tensor")
        with self._native_scope():
            allocator = _adapter(self.brain).allocator
            if not allocator.owns_storage(value):
                raise ValueError("Ultra wave checksum cannot adopt an unowned device result")
            family = UltraDeviceTensorFamily(self.brain._ultra_native_host.resources.hooks(),
                ((("best-work", "tensor"), value),), chunk_bytes=65536)
            with family:
                hasher = hashlib.sha256(b"" if raw else json.dumps([str(value.dtype), list(value.shape)],
                    separators=(",", ":")).encode())
                with family.validation_window():
                    for chunk in family.chunks(value):
                        self.brain.working_attention_pager.check_cancelled()
                        hasher.update(chunk)
                return hasher.hexdigest()

    def _hash_tensor(self, value):
        if value is None or value.device.type == "cpu": return super()._hash_tensor(value)
        return self._device_hash(value)

    def _page_sha(self, pager, identifier):
        value = pager._pages[identifier].tensor
        if (value is None or value.device.type == "cpu"
                or str(value.device).replace("mps:0", "mps") != str(self.brain.device).replace("mps:0", "mps")):
            return super()._page_sha(pager, identifier)
        if pager is not self.brain.working_attention_pager:
            raise ValueError("Ultra device page checksum has another actual activity owner")
        return self._device_hash(value, raw=True)

    @contextmanager
    def _activity_source(self, value):
        from .ultra_working_continuation import _activity_tensor_leaves
        records = tuple((tuple(path), tensor) for path, tensor in _activity_tensor_leaves(value)
            if tensor.device.type != "cpu")
        if not records:
            yield None
            return
        from .ultra_device_tensor_state import UltraDeviceTensorFamily
        family = UltraDeviceTensorFamily(self.brain._ultra_native_host.resources.hooks(), records, chunk_bytes=65536)
        with self._native_scope(), family:
            yield family

    def _activity_signature(self, value, family):
        from .ultra_working_continuation import _activity_signature
        with (nullcontext() if family is None else family.validation_window()):
            return _activity_signature(value, device_read=family)

    def _closure(self):
        from . import exact_prefix_reuse as pure
        from .model import OmniDecoder, RotaryEmbedding
        from .connected_regions import ConnectedOmniDecoder
        from .execution_instrumentation import python_callbacks_clear
        from .trusted_backend_extensions import current_backend_fingerprint
        from .ultra_native_brain_host import UltraNativeBrainHost, MODULE_NAMES
        from .ultra_connected_host import UltraConnectedBrainHost
        from .ultra_best_work_recall import ultra_recall_rows
        from .ultra_native_cortical_runtime import _regions, _domains
        from .ultra_native_runtime import ultra_native_owners
        from .ultra_device_activity import ultra_cohort_eligible

        brain, decoder = self.brain, self.brain.decoder
        host = brain.__dict__.get("_ultra_native_host")
        connected = type(host) is UltraConnectedBrainHost
        if (type(host) not in (UltraNativeBrainHost, UltraConnectedBrainHost)
                or type(decoder) is not (ConnectedOmniDecoder if connected else OmniDecoder)
                or host._closed or host._closing or host._phase is not None or host.result is None
                or host.result._closed or host.result._closing or host.resources.policy is not brain.resource_policy
                or host.result.module.decoder is not decoder or host.core_pager is not brain.core_pager
                or brain.device.type not in {"cpu", "mps"} | OPTIONAL_STORAGE_BACKENDS
                or torch.device(brain.resource_policy.execution_device).type != brain.device.type
                or getattr(brain.config, "hardware_tier", None) != "ultra-workstation"
                or any(getattr(brain, name, None) is not host.result.module._modules.get(name) for name in MODULE_NAMES)
                or getattr(brain, "_native_execution_restore_required", False)
                or brain.__dict__.get("unlearningSourceFence") is not None
                or current_backend_fingerprint() is not None
                or not (ultra_cohort_eligible(brain) if brain.device.type != "cpu" else pure._modes_clear())
                or not pure._global_hooks_clear() or pure._autocast_active()
                or not python_callbacks_clear((), include_future_threads=True)
                or torch.autograd._profiler_enabled()):
            raise ValueError("Ultra wave needs its original unextended same-allocation CPU host")
        pager = decoder._working_pager()
        if (pager is not brain.working_attention_pager or pager.resource_policy is not brain.resource_policy
                or pager.compute_device.type != brain.device.type or pager._closed or pager._closing):
            raise ValueError("Ultra CPU wave has a foreign or accelerator-backed activity pager")
        domains, regions, owners = _domains(decoder), _regions(decoder), ultra_native_owners(decoder)
        expected_domains = host.result.domain.domains if connected else (host.result.registry_domain,)
        pools = host.pools if connected else (host.pool,)
        if (domains != expected_domains or not owners or len(owners) > 4096
                or any(pool.pending_retirements or pool._closed for pool in pools)):
            raise ValueError("Ultra CPU wave has no settled bounded original native domain")
        recall_rows = ultra_recall_rows(decoder, brain.resource_policy)
        recall_sources = tuple({id(source): source for _path, _region, _binding, source in recall_rows
            if source is not None}.values())
        # The canonical method witnesses are made at each native module's
        # definition footer, never learned from a possibly patched frontier.
        modules = tuple(decoder.named_modules())
        if not modules or len(modules) > 8192 or tuple(decoder.parameters()):
            raise ValueError("Ultra wave requires its parameter-free bounded native module graph")
        for _path, module in modules:
            if (module.training or getattr(module, "_compiled_call_impl", None) is not None
                    or any(getattr(module, name, {}) for name in
                        ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"))
                    or any(name in vars(module) for name in (*pure._PURE_METHODS, "_generation_step", "_isolated_generation_logits",
                        "step", "_step", "condition", "_condition_router", "_initial_router_membrane", "_recurrent_rows"))
                    or any(not pure.canonical_pure_type(type(module), field) for field in pure._PURE_METHODS)
                    or any(type(value) is not torch.Tensor or value.device.type != brain.device.type or value.is_inference()
                        for value in module._buffers.values() if value is not None)):
                raise ValueError("Ultra wave cannot replay changed native code, hooks or device buffers")
        for region in regions:
            if (region._closed or region._closing or region._active_wave is not None or region._scopes
                    or not pure.canonical_pure_function(type(region).step)
                    or not pure.canonical_pure_function(type(region)._step)):
                raise ValueError("Ultra wave cortical source is busy or has a foreign step implementation")
        for _path, region, _binding, _source in recall_rows:
            if any(not pure.canonical_pure_function(getattr(type(region), name)) for name in
                    ("condition", "_condition_router", "_condition_router_neurons", "_initial_router_membrane", "_recurrent_rows")):
                raise ValueError("Ultra connected wave has a changed original condition implementation")
        # Portable capture/fork are also exact executable dependencies. The
        # helper registry is installed at the cortical runtime's source footer.
        for function in (UltraGenerationActivity.fork, UltraGenerationActivity.portable,
                UltraGenerationActivityState.fork):
            if not pure.canonical_pure_function(function):
                raise ValueError("Ultra wave has a changed typed activity codec")
        return {"host": host, "modules": modules, "owners": owners, "cortical": regions,
            "domains": domains, "pools": pools, "recall_rows": recall_rows, "recall_sources": recall_sources,
            "regions": tuple((path, region) for path, region, _binding, _source in recall_rows),
            "rotaries": tuple(module for _, module in modules
                if type(module) is RotaryEmbedding)}

    def fork_source_scope(self, request):
        from .generation_forward import NativeForwardRequest
        from .ultra_best_work_source import fork_source_scope
        if type(request) is not NativeForwardRequest or request.decoder is not self.brain.decoder:
            raise ValueError("Ultra source fork scope needs its actual same-brain ready request")
        return fork_source_scope(request)

    def _scope(self, closure):
        # Learned-byte fingerprinting and the portable codec acquire/retire
        # their own exact bounded scratch. No legacy16 epoch observer exists.
        return None

    def retire_observation(self):
        self._template = None

    def _state(self, closure, scope, session):
        from .ultra_native_cortical_runtime import execution_read
        from .ultra_native_fingerprint import ultra_native_checksum, _cortical_guard
        from .ultra_native_runtime import ultra_generation_signature

        current = self._closure()
        if any(current[name] != closure[name] for name in
                ("host", "modules", "owners", "cortical", "domains", "pools", "recall_rows", "recall_sources")):
            raise RuntimeError("Ultra complete wave lost its original source closure")
        policy, decoder = self.brain.resource_policy, self.brain.decoder
        with self._native_scope(), execution_read(decoder, kind="best-work-source-proof"), _proof_ram(policy,
                65536 + len(closure["modules"]) * 2048, "Ultra complete wave source metadata"):
            before = ultra_generation_signature(decoder)
            learned = ultra_native_checksum((decoder, *closure["recall_sources"]), on_chunk=lambda _count:
                self.brain.working_attention_pager.check_cancelled())
            controls = []
            for region in closure["cortical"]:
                guard = _cortical_guard(region.control_owner, 65536)
                controls.append(["cortical-control-and-remainder-bytes", region.owner_id,
                    guard[:-1], guard[-1].hex()])
            fields = {"dimensions", "in_features", "out_features", "embedding_dim", "num_embeddings",
                "n_heads", "head_dim", "slots", "iterations", "eps", "base", "width", "seed",
                "query_chunk_tokens", "key_chunk_tokens", "query_chunk_slots", "max_seq_len",
                "max_cached_tokens", "cached_seq_len", "coordination_enabled", "coordination_workers", "best_pick_enabled"}
            for path, module in closure["modules"]:
                structural = {name: getattr(module, name) for name in
                    sorted(fields | set(getattr(module, "_packed_structural_fields", ())))
                    if type(getattr(module, name, None)) in (str, bool, int, float, tuple)}
                controls.append([path, id(module), type(module).__module__, type(module).__name__, structural,
                    [[name, _tensor_guard(value), self._hash_tensor(value)] for name, value in module._buffers.items()
                        if value is not None]])
            if ultra_generation_signature(decoder) != before:
                raise RuntimeError("Ultra learned source changed during complete wave fingerprinting")
            from .ultra_best_work_recall import ultra_recall_source_snapshot
            from .ultra_best_work_source import working_source_contract
            recall = [ultra_recall_source_snapshot(source, cancelled=lambda:
                self.brain.working_attention_pager.check_cancelled()) for source in closure["recall_sources"]]
            working = [working_source_contract(frame, decoder, self.portable_activity_contract)
                for frame in closure.get("working_frames", ())]
            versions = {"domain:" + str(id(domain)): domain.mutation_revision for domain in closure["domains"]}
            versions.update({"projection:" + owner.owner_id: owner.revision for owner in closure["owners"]})
            versions.update({"cortical:" + region.owner_id: region.control_owner.revision for region in closure["cortical"]})
            return {"kind": "live-owner-epochs", "bindingSha256": digest([learned, before, controls, recall, working,
                decoder.config.to_dict()]), "ownerSessionId": session, "complete": True, "ownerVersions": versions}

    def ready(self, closure, requests):
        from .generation_forward import NativeForwardRequest, _NATIVE_FORWARD_RUN, _NATIVE_FORWARD_RUN_CODE
        from .ultra_native_cortical_runtime import ACTIVITY_FIELD
        from .ultra_best_work_source import working_source_for_frame

        if (NativeForwardRequest.run is not _NATIVE_FORWARD_RUN
                or NativeForwardRequest.run.__code__ is not _NATIVE_FORWARD_RUN_CODE):
            return False
        for request in requests:
            if (type(request) is not NativeForwardRequest or request.decoder is not self.brain.decoder
                    or request.running or request.done or request.closed
                    or request.window.device.type != self.brain.device.type or request.window.ndim != 2
                    or request.window.dtype != torch.long or request.window.shape[0] != 1):
                return False
            value = request.invocation.state_for(request.decoder).get(ACTIVITY_FIELD)
            if (type(value) is not UltraGenerationActivity or value.root() is not request.decoder
                    or value._closed or value._retired or value._phase is not None or value._trial_readers
                    or value.pending is None or value.branch_id != vars(request.invocation).get("ultra_best_pick_branch_id")):
                return False
            working_source_for_frame(request.invocation, request.decoder)
        closure["working_frames"] = tuple(request.invocation for request in requests)
        end = max(request.window.shape[1] for request in requests)
        # Shared RoPE growth is a source mutation, not private activity. It
        # must already have been warmed by the normal owner's preceding work.
        return bool(closure["rotaries"]) and all(min(end, rotary.max_cached_tokens) <= rotary.cached_seq_len
            and rotary.cos.device.type == rotary.sin.device.type == self.brain.device.type
            and rotary.cos.shape == rotary.sin.shape for rotary in closure["rotaries"])

    def _portable_data(self, value, depth=0):
        from .working_attention_paging import PagedTensorSequence, SavedActivityTensor
        if depth > 96: raise ValueError("Ultra wave activity exceeds its closed typed nesting protocol")
        kind = type(value)
        if kind is torch.Tensor:
            return {"tensor": self._hash_tensor(value)}
        if kind in (PagedTensorSequence, SavedActivityTensor):
            if (value._closed or value.pager is not self.brain.working_attention_pager
                    or any(page not in value.pager._pages for page in value.pages)):
                raise ValueError("Ultra activity proof has a retired or foreign retained page owner")
            return {"pages": [[list(value.pager._pages[page].shape), str(value.pager._pages[page].dtype),
                self._page_sha(value.pager, page)] for page in value.pages], "shape": list(value.shape),
                "dtype": str(value.dtype), "axis": getattr(value, "axis", None), "ends": getattr(value, "ends", None)}
        if kind is dict:
            if any(type(key) is not str for key in value): raise ValueError("Ultra activity fields must be textual")
            return {key: self._portable_data(item, depth + 1) for key, item in value.items()}
        if kind in (tuple, list): return [self._portable_data(item, depth + 1) for item in value]
        if value is None or kind in (str, bool, int): return value
        if kind is float and math.isfinite(value): return value
        raise ValueError("Ultra activity proof cannot serialize an opaque owner")

    def portable_activity_contract(self, value):
        """Owned exact logical bytes; no source IDs or queues are discarded."""
        if type(value) is UltraGenerationActivityState:
            if value.state is None: raise ValueError("Ultra wave portable activity was retired")
            state = value.state
            value._verified_source(state)
            before = digest(self._portable_data(state))
            if value.state is not state or value._verified_source(state) is None:
                raise RuntimeError("Ultra portable wave source changed during its proof")
            if digest(self._portable_data(state)) != before:
                raise RuntimeError("Ultra portable wave bytes changed during their proof")
            return before
        if type(value) is not UltraGenerationActivity or value.root() is not self.brain.decoder:
            raise TypeError("Ultra wave proof requires the exact live activity owner")
        size = 262144 + value._metadata_bytes() * 3
        with self._native_scope(), _proof_ram(self.brain.resource_policy, size, "Ultra complete cortical wave activity proof"), value._lock, self._activity_source(value) as family:
            before = self._activity_signature(value, family)
            image, operation = value.portable(_proof_only=True), None
            # Keep the accepted source fenced through checksum admission and
            # image retirement callbacks, without publishing a source rebind.
            with value._transition("portable-capture"):
                try:
                    result = digest(self._portable_data(image.state))
                except BaseException as error:
                    operation = error
                    raise
                finally:
                    _cleanup(image, image.close, operation)
            if self._activity_signature(value, family) != before:
                raise RuntimeError("Ultra private cortical activity changed during its complete proof")
            return result

    def result_contract(self, request):
        """Prove the pending adoption, not merely the visible output Tensor."""
        from .generation_forward import NativeForwardRequest
        from .ultra_native_cortical_runtime import ACTIVITY_FIELD, UltraForwardTrial
        from .ultra_native_runtime import ultra_generation_signature
        if (type(request) is not NativeForwardRequest or request.decoder is not self.brain.decoder
                or not request.done or request.running or request.closed or request.error is not None
                or type(request.result) is not tuple or len(request.result) != 3):
            raise ValueError("Ultra wave result proof requires its completed unconsumed real request")
        _logits, cache, state = request.result
        trial = getattr(state, "_ultra_cortical_trial", None)
        activity = request.invocation.state_for(request.decoder).get(ACTIVITY_FIELD)
        if (type(state) is not torch.Tensor or type(trial) is not UltraForwardTrial
                or trial.root is not request.decoder or trial.window is not request.window
                or trial.activity is not activity or trial.closed or trial.committed or trial._phase is not None
                or type(trial.candidate) is not UltraGenerationActivity or trial.candidate is activity
                or trial.receipt != activity.pending or trial.learned_signature != ultra_generation_signature(request.decoder)
                or cache is not None and getattr(cache, "_ultra_cortical_activity", None) is not activity):
            raise ValueError("Ultra wave lost the original pending cortical result/adoption owner")
        origin = trial.candidate._origin
        if (origin is None or origin[0]() is not activity or origin[1] != activity._revision
                or any(key not in trial.candidate.sessions or
                    trial.candidate.sessions[key].frontier != trial.receipt["generatedLength"]
                    for key in trial.candidate.regions)):
            raise ValueError("Ultra wave pending candidate is stale or omits a real cortical frontier")
        return {"receipt": self._portable_data(trial.receipt),
            "learnedSignature": digest(trial.learned_signature),
            "pendingCandidate": self.portable_activity_contract(trial.candidate),
            "workingSource": self.working_contract(request)}

    def working_contract(self, request):
        from .ultra_best_work_source import working_source_contract
        return working_source_contract(request.invocation, request.decoder, self.portable_activity_contract)


__all__ = ["UltraBestWorkHost", "UltraBestWorkOps", "UltraWaveProofCleanupError"]
