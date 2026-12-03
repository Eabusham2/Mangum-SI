"""Joined Standard source fences using the existing stock-mode journals.

One mode per admitted lane stays installed until every forward has drained.
Nested bounded source fences change only that lane's protected storage set;
they never enter or exit Torch modes while another lane executes tensors.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import threading

from .standard_regional_tensor_read import _ReadOnly
from .ultra_activity_lifecycle import ModeLease, require_clean, retain, retired
from .ultra_best_work_cohort import OrderedUltraModeCohort
from .decoder_execution_native import NativeDecoderExecutionOps


_LANE = ContextVar("standard_best_work_source_lane", default=None)


class StandardCohortUnavailable(ValueError):
    pass


def _canonical(device):
    value = str(device)
    return "mps" if value == "mps:0" else value


def _synchronize(device):
    import torch
    from .accelerator_storage import optional_storage_execution, synchronize_optional_device
    if device == "mps": torch.mps.synchronize()
    elif device.startswith("cuda:"): torch.cuda.synchronize(torch.device(device))
    elif optional_storage_execution(device): synchronize_optional_device(torch, device)
    else: raise StandardCohortUnavailable("Standard transfer endpoint has no actual synchronization API")


def _optional_rng_getter(device):
    """Pure waves compare state; they never need a setter or reset a stream."""
    import torch
    target = torch.device(device)
    module = getattr(torch, target.type, None)
    getter, argument = getattr(module, "get_rng_state", None), target.index
    public = getattr(torch, "accelerator", None)
    current_fn = getattr(public, "current_accelerator", None)
    try: current = current_fn() if callable(current_fn) else None
    except (RuntimeError, ValueError, TypeError): current = None
    public_getter = getattr(getattr(public, "random", None), "get_rng_state", None)
    if getattr(current, "type", None) == target.type and callable(public_getter):
        getter, argument = public_getter, target
    return (getter, argument) if target.index is not None and callable(getter) else None


class StandardTransferJoin:
    """Actual retained-page transports, not accelerator arithmetic routing."""
    def __init__(self, brain):
        from .accelerator_storage import optional_storage_execution
        self.brain, self.policy = brain, brain.resource_policy
        home = _canonical(brain.device)
        self.pools = self._selected_pools()
        self.devices = tuple(sorted({device for _identity, _group, device, _page in self.pools}
            | ({home} if home != "cpu" else set())))
        for device in self.devices:
            if device != "mps" and not (device.startswith("cuda:") and device[5:].isascii() and device[5:].isdigit()) and not optional_storage_execution(device):
                raise StandardCohortUnavailable("Standard retained endpoint has no registered same-process transport")
            if optional_storage_execution(device):
                if _optional_rng_getter(device) is None:
                    raise StandardCohortUnavailable("native retained endpoint has no exact public SDK RNG state protocol")
        self.identity = self._snapshot()

    def _selected_pools(self):
        return tuple((pool.get("deviceId"), pool.get("memoryGroupId"),
            _canonical(pool.get("executionDevice", "cpu")), pool.get("pageBytes"))
            for pool in getattr(self.brain.working_attention_pager, "_retained_context_pools", ())
            if pool.get("executionDevice", "cpu") != "cpu")

    def _snapshot(self):
        result = []
        for identity, group, device, page_bytes in self.pools:
            budget = self.policy.device_budget(device, fresh=True)
            grant = self.policy.shared_ledger.device_grant(self.policy.shared_resource_owner_id, device)
            if (not budget or not grant or budget.get("deviceId") != identity or budget.get("memoryGroupId") != group
                    or budget.get("executionDevice") != device or budget.get("enabled") is not True
                    or budget.get("capacityMeasured") is not True or budget.get("allocatorMeasurementVerified") is not True
                    or budget.get("retainedStorageSupported") is not True or grant.get("device_id") != identity
                    or grant.get("memory_group_id") != group or type(page_bytes) is not int or page_bytes <= 0):
                raise StandardCohortUnavailable("Standard retained endpoint lost its actual measured storage grant")
            result.append((identity, group, device, page_bytes, grant["epoch"], grant["selection_sha256"]))
        return tuple(result)

    def validate(self):
        if (self.brain.resource_policy is not self.policy or self._selected_pools() != self.pools
                or self._snapshot() != self.identity):
            raise StandardCohortUnavailable("Standard retained transport identity changed during its joined wave")

    def admit(self, width, forward_bytes):
        for _identity, _group, device, page_bytes in self.pools:
            self.policy.require_device(device, width * max(forward_bytes, page_bytes),
                "Standard joined retained-page transfer command allowance")
        self.validate()

    def drain(self):
        failure = None
        for device in self.devices:
            try: _synchronize(device)
            except BaseException as error: failure = failure or error
        if failure is not None:
            failure.standard_transfer_retirement_owner = self
            raise failure

    def rng(self, hash_tensor):
        import torch
        result = {}
        for device in self.devices:
            if device == "mps": value = torch.mps.get_rng_state()
            elif device.startswith("cuda:"): value = torch.cuda.get_rng_state(device)
            else:
                functions = _optional_rng_getter(device)
                if functions is None:
                    raise StandardCohortUnavailable("Standard retained transport has no exact SDK RNG getter")
                getter, getter_device = functions
                value = getter(getter_device)
                if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.dtype != torch.uint8
                        or value.ndim != 1 or not value.is_contiguous()):
                    raise StandardCohortUnavailable("Standard retained SDK RNG getter returned no exact CPU byte state")
            result[device] = hash_tensor(value)
        return result


def current_standard_source_lane():
    lane = _LANE.get()
    if lane is not None and lane.thread != threading.get_ident():
        raise RuntimeError("Standard source fence crossed its actual lane thread")
    return lane


class StandardSourceLane(_ReadOnly):
    def __init__(self, policy):
        super().__init__(())
        self.thread = self.lease = self.token = None
        self.policy, self.readers = policy, {}

    def reader(self, original):
        if current_standard_source_lane() is not self:
            raise RuntimeError("Standard byte workspace crossed its native lane")
        entry = self.readers.get(id(original))
        if entry is not None:
            if entry[0] is not original: raise RuntimeError("Standard lane reader identity changed")
            return entry[1]
        from .standard_regional_tensor_read import StandardRegionalTensorReader
        # One independent, explicitly charged 64 KiB byte workspace per
        # actually used source reader. Shared runtime locks never wait on a
        # sibling's readback buffer or quota callback.
        reader = StandardRegionalTensorReader.allocate(self.policy)
        # Keep the actual native source's original per-read admission path
        # (including its regional tile gate), not only a storage grant.
        reader.admit_device = original.admit_device
        self.readers[id(original)] = (original, reader)
        self.readers[id(reader)] = (reader, reader)
        return reader

    def __enter__(self):
        require_clean()
        if self.thread is not None or _LANE.get() is not None:
            raise RuntimeError("Standard native source lanes cannot alias or reenter")
        self.thread = threading.get_ident()
        self.token = _LANE.set(self)
        try:
            self.lease = ModeLease(self)
            self.lease.enter()
            return self
        except BaseException as operation:
            self.__exit__(type(operation), operation, operation.__traceback__)
            raise

    @contextmanager
    def protect(self, storages):
        if current_standard_source_lane() is not self:
            raise RuntimeError("Standard read protection needs its actual installed lane")
        previous = self.storages
        self.storages = previous | frozenset(storages)
        try:
            yield
        finally:
            self.storages = previous

    def quarantine(self, error):
        if self.thread != threading.get_ident():
            raise RuntimeError("Standard native cleanup must remain on its original TLS thread")
        raise retain(self, error)

    def __exit__(self, kind, operation, traceback):
        if self.thread != threading.get_ident():
            raise retain(self, RuntimeError("Standard mode cleanup crossed its TLS owner"), operation)
        try:
            while self.readers:
                _key, (_original, reader) = next(iter(self.readers.items()))
                reader.close()
                self.readers = {key: entry for key, entry in self.readers.items() if entry[1] is not reader}
            if self.lease is not None: self.lease.close()
            if self.storages:
                raise RuntimeError("Standard native lane retained an unfinished source fence")
            _LANE.reset(self.token)
            self.token = self.thread = self.lease = None
            retired(self)
        except BaseException as cleanup:
            raise retain(self, cleanup, operation) from cleanup
        return False


def standard_cohort_eligible(brain):
    """Only a genuine unextended Standard owner, never a storage-only backend."""
    from .standard_regional import standard_regional_for
    from .standard_connected_runtime import connected_standard_routes
    from .best_work_wave import _accelerator_join_observers_clear
    from .accelerator_storage import OPTIONAL_STORAGE_BACKENDS
    for node in brain.decoder.modules():
        runtime = standard_regional_for(node)
        if runtime is None: continue
        if (runtime.working_pager is not brain.working_attention_pager or runtime._source_reader is None
                or any(name in vars(runtime) for name in ("step", "initial_state", "clone_state", "generation_signature",
                    "_operation", "_admit_device", "source_digest"))
                or any(name in vars(runtime._source_reader) for name in ("digest", "column_digests", "_fragment_bytes", "_raw_storage"))):
            return False
    backend = brain.device.type
    regional = standard_regional_for(brain.decoder) is not None or bool(connected_standard_routes(brain.decoder))
    # Legacy native16 optional decoders use the same already-qualified packed
    # consumer and complete closure proof, without inventing regional state.
    if not regional and backend not in OPTIONAL_STORAGE_BACKENDS: return False
    if (backend not in {"cpu", "mps"} | OPTIONAL_STORAGE_BACKENDS
            or brain.decoder.training or brain.working_attention_pager is not brain.decoder._working_pager()
            or brain.working_attention_pager.resource_policy is not brain.resource_policy
            or str(brain.working_attention_pager.compute_device) != str(brain.device)
            or str(brain.resource_policy.execution_device) != str(brain.device)
            or not _accelerator_join_observers_clear()):
        return False
    require_clean()
    if backend in OPTIONAL_STORAGE_BACKENDS:
        from .optional_packed_kernels import native_packed_capability
        receipt = native_packed_capability(str(brain.device), architecture="standard16")
        if receipt is None or not receipt.cpu_fallback_disabled or _optional_rng_getter(brain.device) is None:
            return False
    try:
        joins = StandardTransferJoin(brain)
        # Require the public state getter before any comparison can run.
        # This inspection neither reads state nor initializes another device.
        for device in joins.devices:
            if device != "mps" and not device.startswith("cuda:") and _optional_rng_getter(device) is None:
                return False
    except (ValueError, RuntimeError, AttributeError, KeyError) as error:
        from .ultra_best_work_cohort import _uncertain_cleanup
        if _uncertain_cleanup(error) is not None: raise
        return False
    return True


def standard_mode_cohort(width, policy):
    # Same ordered entry, all-finished/drained barrier, reverse exit and
    # uncertain-cleanup quarantine as the native Ultra cohort, not a second
    # independently implemented Torch-global state protocol.
    return OrderedUltraModeCohort(width, lambda: StandardSourceLane(policy))


class StandardBestWorkHost(NativeDecoderExecutionOps):
    def _budgets(self):
        policy = self.brain.resource_policy
        # Include the selected optional device's real physical memory group;
        # never manufacture GPU/VRAM capacity from an SDK's backend name.
        rows = policy.device_resources.budgets(policy.status())
        return [{key: row[key] for key in ("deviceId", "memoryGroupId", "kind", "enabled",
            "ceilingBytes", "selection", "autoIncrease")} for row in rows]

    def synchronize(self, devices):
        for device in devices: _synchronize(device)
        return list(devices)


from .exact_prefix_reuse import register_native_pure_helpers as _register_standard_cohort
_register_standard_cohort(globals())
