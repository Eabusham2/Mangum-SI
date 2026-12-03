"""Per-lane disposable recall over one actual connected Ultra source forest.

Only derived SQL/readout frontiers are private. The real source lock remains
the selector for those frontiers and the real learned substrate is never
copied, replaced, or serviced by a legacy16 graph snapshot.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import hashlib
import threading

import torch
from .accelerator_storage import OPTIONAL_STORAGE_BACKENDS

from .connected_recall_binding import ConnectedRecallBinding
from .ultra_private_recall import UltraPrivateRecallOwner
from .ultra_substrate import UltraNeuralSubstrate
from .whole_path_execution import digest


def _source_policy(source):
    from .ultra_host_resources import UltraHostResources
    from .ultra_native_construction import UltraNativeConstruction, _Resources
    resources = source.resources
    if (type(resources) is not _Resources or type(resources.backend) is not UltraNativeConstruction
            or resources.backend._result is None or source not in resources.backend._result.substrate_owners):
        raise ValueError("Ultra recall source has no original issued native resource lifetime")
    acquire = resources.hooks.acquire
    host = getattr(acquire, "__self__", None)
    if (type(host) is not UltraHostResources or getattr(acquire, "__func__", None) is not UltraHostResources.reserve_ram
            or host._closed or host._closing):
        raise ValueError("Ultra recall source lost its exact Main-granted host resources")
    return host.policy


def ultra_recall_rows(decoder, policy):
    """Read-only actual region/source census, including nested components."""
    from .connected_regions import ConnectedOmniDecoder, NativeRegion
    from .exact_prefix_reuse import canonical_pure_function
    from .ultra_connected_ownership import composite_domain
    if type(decoder) is not ConnectedOmniDecoder:
        return ()
    domain = composite_domain(decoder)
    if domain is None:
        raise ValueError("connected Ultra recall needs its actual qualified composite domain")
    rows = []
    for path, region in decoder.named_modules():
        if not isinstance(region, NativeRegion):
            continue
        if type(region) is not NativeRegion:
            raise ValueError("Ultra recall cannot infer an extension region's source authority")
        binding = region._recall
        if binding is None:
            rows.append((path, region, None, None))
            continue
        if type(binding) is not ConnectedRecallBinding:
            raise ValueError("Ultra recall needs the exact original regional binding")
        source = binding.authoritative_source
        if (type(source) is not UltraNeuralSubstrate or _source_policy(source) is not policy
                or source.space.dimensions != region.config.vsa_dim
                or type(binding.workspace_slots) is not int or binding.workspace_slots < 1):
            raise ValueError("Ultra regional recall has another substrate, geometry or allocation owner")
        if (any(name in vars(source) for name in ("recall_vector", "_prepare_paged_recall_graph", "generation_signature"))
                or any(not canonical_pure_function(getattr(UltraPrivateRecallOwner, name)) for name in
                    ("recall_vector", "consume", "close"))
                or any(not canonical_pure_function(getattr(UltraNeuralSubstrate, name)) for name in
                    ("recall_vector", "generation_signature", "_phase"))):
            raise ValueError("Ultra regional recall has a changed original source/derived-owner implementation")
        domain.qualified_address(source)
        rows.append((path, region, binding, source))
    if not rows or len(rows) > 4096:
        raise ValueError("Ultra recall wave has no bounded connected regional source closure")
    return tuple(rows)


def ultra_recall_source_snapshot(source, *, cancelled=lambda: False):
    """Exact original metadata/attention identity under its real source phase.

    Full learned bytes are separately hashed by the complete wave source
    adapter. This includes every effective attention membership, not a copied
    set root or a revision guessed from an unrelated legacy graph.
    """
    if type(source) is not UltraNeuralSubstrate:
        raise TypeError("Ultra recall proof requires its exact native substrate")
    with source._phase():
        if cancelled(): raise InterruptedError("Ultra recall source proof stopped")
        before = source.generation_signature()
        attention = source._activity()
        if attention._retired or attention._pending:
            raise ValueError("Ultra recall attention has unsettled original publication custody")
        hasher = hashlib.sha256()
        for part in attention.parts():
            if cancelled(): raise InterruptedError("Ultra recall attention proof stopped")
            hasher.update(part)
        if source.generation_signature() != before:
            raise RuntimeError("Ultra recall source changed during its original metadata proof")
        return {"sourceObject": str(id(source)), "ownerId": source.owner_id,
            "sourceSignatureSha256": digest(before), "attentionSha256": hasher.hexdigest()}


class _UltraRecallBinding:
    def __init__(self, owner, slots, width, policy):
        if type(owner) is not UltraPrivateRecallOwner:
            raise TypeError("Ultra wave recall binding requires its issued disposable owner")
        self.owner, self.slots, self.width, self.policy = owner, slots, width, policy

    def _cpu_cue(self, cue):
        from .ultra_device_activity import current_device_activity
        from .ultra_device_tensor_state import UltraDeviceTensorFamily
        scope = current_device_activity()
        if (cue.device.type not in {"mps"} | OPTIONAL_STORAGE_BACKENDS or scope is None or scope.allocator.policy is not self.policy
                or not scope.allocator.owns_storage(cue)):
            raise ValueError("Ultra graph cue transport needs its original same-owner native activity")
        owner = self.owner
        # This typed phase preserves BOTH native modes. CPU graph arithmetic
        # remains the original canonical CPU algorithm; only owned activity
        # bytes cross the device boundary, never learned projection weights.
        with owner._select("owned-device-cue-readback"):
            size = cue.numel() * cue.element_size()
            lease = owner.source._internal_resources.acquire(8192 + size * 3,
                "Ultra private canonical graph CPU cue transport")
            owner._leases.append(lease)
            result = torch.empty(tuple(cue.shape), dtype=cue.dtype, device="cpu")
            raw = memoryview(result.view(torch.uint8).numpy()).cast("B")
            try:
                family = UltraDeviceTensorFamily(owner.source.resources, ((("recall", "cue"), cue),), chunk_bytes=65536)
                with family, family.validation_window():
                    offset = 0
                    for chunk in family.chunks(cue):
                        raw[offset:offset + len(chunk)] = chunk
                        offset += len(chunk)
                    if offset != size:
                        raise RuntimeError("Ultra owned graph cue readback changed its exact byte coverage")
            finally: raw.release()
            return result

    def __call__(self, cue):
        if (type(cue) is not torch.Tensor or cue.device.type not in {"cpu", "mps"} | OPTIONAL_STORAGE_BACKENDS
                or cue.ndim != 1 or cue.numel() != self.width):
            raise ValueError("Ultra wave recall received a foreign cue geometry/device")
        with self.owner._lock, self.owner.source._lock:
            incoming = cue if cue.device.type == "cpu" else self._cpu_cue(cue)
            value = self.owner.consume(incoming, self.slots)
        if type(value) is not torch.Tensor or value.device.type != "cpu" or value.numel() != self.width:
            raise ValueError("Ultra private recall returned another native readout geometry/device")
        return value


class PreparedUltraRecallWave:
    """One joined wave; a worker owns/cleans its own disposable frontiers."""
    def __init__(self, decoder, policy, *, cancelled):
        from .ultra_native_cortical_runtime import has_cortical_runtime
        if (not has_cortical_runtime(decoder) or torch.device(policy.execution_device).type not in {"cpu", "mps"} | OPTIONAL_STORAGE_BACKENDS
                or decoder._working_pager().resource_policy is not policy):
            raise ValueError("Ultra recall wave needs its actual same-owner CPU/MPS decoder")
        self.decoder, self.policy, self.cancelled = decoder, policy, cancelled
        self.rows = ultra_recall_rows(decoder, policy)
        self.sources = tuple({id(source): source for _path, _region, _binding, source in self.rows
            if source is not None}.values())
        self.snapshots = tuple(ultra_recall_source_snapshot(source, cancelled=cancelled) for source in self.sources)
        self._lock, self._workers, self.closed = threading.RLock(), 0, False
        self.validate()

    def _check(self, stopped=None):
        if self.closed: raise RuntimeError("Ultra recall wave was retired before its worker joined")
        if self.cancelled() or stopped is not None and stopped():
            raise InterruptedError("Ultra private recall wave stopped")

    def validate(self):
        self._check()
        if ultra_recall_rows(self.decoder, self.policy) != self.rows:
            raise RuntimeError("Ultra recall wave lost its original composite regional bindings")
        if tuple(ultra_recall_source_snapshot(source, cancelled=self.cancelled)
                for source in self.sources) != self.snapshots:
            raise RuntimeError("Ultra recall wave changed original learned/attention source identity")

    @contextmanager
    def worker(self, stopped):
        from .ultra_native_cortical_runtime import execution_read
        owners, by_source, bindings, operation = [], {}, {}, None
        read = ExitStack()
        with self._lock:
            self._check(stopped)
            self._workers += 1
        try:
            read.enter_context(execution_read(self.decoder, kind="best-work-private-recall"))
            for _path, region, binding, source in self.rows:
                self._check(stopped)
                if binding is None:
                    bindings[id(region)] = None
                    continue
                if id(source) not in by_source:
                    owner = UltraPrivateRecallOwner(source, stopped)
                    owners.append(owner)
                    by_source[id(source)] = owner
                bindings[id(region)] = _UltraRecallBinding(by_source[id(source)], binding.workspace_slots,
                    source.space.dimensions, self.policy)
            yield bindings
        except BaseException as error:
            operation = error
            raise
        finally:
            failure = None
            for owner in reversed(owners):
                try: owner.close()
                except BaseException as error: failure = failure or error
            try: read.close()
            except BaseException as error: failure = failure or error
            with self._lock:
                self._workers -= 1
            if failure is not None:
                if isinstance(operation, (InterruptedError, KeyboardInterrupt)):
                    operation.cleanup_error = failure
                    if getattr(operation, "retirement_owner", None) is None:
                        operation.retirement_owner = getattr(failure, "retirement_owner", None)
                    raise operation from failure
                raise failure from operation

    def close(self):
        with self._lock:
            if self._workers:
                raise RuntimeError("Ultra recall wave must join its actual source readers before retirement")
            self.closed = True
            self.rows, self.sources, self.snapshots = (), (), ()


from .exact_prefix_reuse import register_native_pure_helpers as _register_ultra_wave_recall
_register_ultra_wave_recall(globals())
