"""Pre-admitted, fixture-only passive RAM/Store observation.

Never replaces a reserve/Source/validator method, calls a new status sample
inside the observer, changes a ceiling, or infers cleanup from missing data.
Every authentic event contributes to fixed-size counters/maxima. Only pressure,
Store events, large requests and periodic/final aggregates are serialized.
"""
import json
import os
import threading
import time

from omni_core.offload import ResourcePolicy, _PolicyResourceLease
from omni_core.ultra_state_store import UltraStateStore


STATUS_FIELDS = ("estimatedRamBytes", "projectedProcessMemoryBytes", "projectedGlobalMemoryBytes",
    "processMemoryBytes", "processPeakMemoryBytes", "admissionResidentMemoryBytes",
    "globalAdmissionResidentMemoryBytes", "managedProcessMemoryBytes", "managedMemoryRootPid",
    "managedMemoryProcessCount", "managedMemoryScope", "systemRamBudgetBytes", "globalRamCeilingBytes",
    "availableMemoryBytes", "availableSafeRamBytes", "totalMemoryBytes", "ramReserveBytes",
    "memoryPressure", "ramAdmissionVerified", "memoryAccountingBasis", "memoryAccountingVerified",
    "globalMemoryAccountingVerified", "managedMemorySampleStartedNs", "globalMemorySampleStartedNs")
MAXIMUM_FIELDS = tuple(name for name in STATUS_FIELDS if name.endswith("Bytes"))
QUOTA_MAXIMUM_FIELDS = ("ramEscrowBytes", "ownerRamEscrowBytes", "pendingSpillBytes", "physicalSpillUsageBytes")
READING_FIELDS = ("managed_worker_rss_bytes", "managed_process_memory_bytes", "process_memory_bytes", "process_peak_memory_bytes")
LARGE_REQUEST_BYTES = 1024 * 1024
AGGREGATE_INTERVAL = 128


def actual_status(value):
    if type(value) is not dict: return None
    result = {name: value[name] for name in STATUS_FIELDS if name in value}
    quota = value.get("sharedQuota")
    if type(quota) is dict:
        result["sharedQuota"] = {name: item for name, item in quota.items()
            if item is None or type(item) in (bool, int, float, str)}
    return result


class NativeRamMeasurementDeferred(RuntimeError):
    def __init__(self, owner):
        super().__init__("retained passive RAM diagnostic failed; refusing the next pre-effect reserve/save call")
        self.retirement_owner, self.operation_error = owner, owner.diagnostic_error


class NativeRamFamilyGuardExceeded(RuntimeError):
    def __init__(self, observation):
        super().__init__("actual managed family RSS exceeded the fixture measurement guard")
        self.observation = observation


class NativeRamMeasurement:
    """Prepaid bounded aggregate; RETURN observation cannot revoke a grant."""
    def __init__(self, policy, path, *, maximum_bytes=8 * 1024 * 1024, family_rss_limit_bytes=None):
        if family_rss_limit_bytes is not None and (type(family_rss_limit_bytes) is not int or family_rss_limit_bytes < 0):
            raise ValueError("fixture family RSS guard must be an exact nonnegative byte count")
        self.policy, self.path, self.maximum_bytes = policy, path, maximum_bytes
        self.family_rss_limit_bytes, self.family_guard_observation = family_rss_limit_bytes, None
        self.fd, self.ram, self.spill, self.bytes, self.sequence = None, None, None, 0, 0
        self.lock, self.closed = threading.RLock(), False
        self.diagnostic_error, self.diagnostic_site = None, None
        self.counters = dict.fromkeys(("statusReturns", "statusNonRecordReturns", "reserveReturns", "actualLeaseReturns", "noLeaseReturns",
            "pressureStatusReturns", "largeReserveReturns", "storePreflightReturns", "storeSaveCalls"), 0)
        self.maxima = {name: 0 for name in MAXIMUM_FIELDS}
        self.quota_maxima = {name: 0 for name in QUOTA_MAXIMUM_FIELDS}
        self.reading_maxima = {name: 0 for name in READING_FIELDS}
        self.maximum_encoding_request, self.maximum_requested_bytes = 0, 0
        self.observed_events, self.last_aggregate_event = 0, 0
        self.reserve_code, self.status_code = ResourcePolicy.reserve_ram.__code__, ResourcePolicy.status.__code__
        self.preflight_code, self.save_code = UltraStateStore._preflight.__code__, UltraStateStore.save.__code__
        self.ram = policy.reserve_ram(262144, "fixture passive RAM measurement framing window")
        try:
            self.spill = policy.reserve_spill(maximum_bytes, "fixture passive RAM measurement journal")
            self.fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            self.spill.commit(path=path, promised_bytes=maximum_bytes, retain_open_backing=True)
            self.write({"event": "measurement-window", "memoryPromiseBytes": 262144,
                "spillPromiseBytes": maximum_bytes, "actualAdmission": actual_status(self.ram.status),
                "coverage": "every authentic status/reserve counted with exact scalar maxima; full pressure/Store/large requests only",
                "largeRequestThresholdBytes": LARGE_REQUEST_BYTES, "aggregateIntervalEvents": AGGREGATE_INTERVAL,
                "measuredFamilyRssLimitBytes": family_rss_limit_bytes})
        except BaseException as error:
            error.retirement_owner = self
            raise

    def write(self, record):
        with self.lock:
            if self.closed or self.fd is None: raise RuntimeError("RAM measurement journal is not active")
            self.sequence += 1
            record = {"sequence": self.sequence, "monotonicNs": time.monotonic_ns(), **record}
            raw = (json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
            if len(raw) > 65536 or self.bytes + len(raw) > self.maximum_bytes:
                raise RuntimeError("explicit fixture RAM-measurement window exhausted; retain this journal")
            offset = 0
            while offset < len(raw):
                count = os.write(self.fd, raw[offset:])
                if count <= 0: raise OSError("RAM measurement journal did not accept its complete record")
                offset += count
            self.bytes += len(raw)

    def aggregate(self):
        with self.lock:
            return {"counters": dict(self.counters), "statusScalarMaxima": dict(self.maxima),
                "quotaScalarMaxima": dict(self.quota_maxima), "actualReadingScalarMaxima": dict(self.reading_maxima),
                "maximumEncodingRequestBytes": self.maximum_encoding_request,
                "maximumRequestedBytes": self.maximum_requested_bytes, "observedEvents": self.observed_events,
                "measuredFamilyRssLimitBytes": self.family_rss_limit_bytes,
                "familyGuardObservation": self.family_guard_observation}

    def _retain_diagnostic(self, error, site):
        if self.diagnostic_error is None:
            self.diagnostic_error, self.diagnostic_site = error, site

    def _require_safe_call(self):
        if self.diagnostic_error is not None:
            raise NativeRamMeasurementDeferred(self) from self.diagnostic_error

    def _emit(self, record, *, returned):
        if self.diagnostic_error is not None: return
        try: self.write(record)
        except BaseException as error:
            # Crucially, never throw from the authentic reserve RETURN after
            # the ledger committed a lease. Preserve its normal return first.
            self._retain_diagnostic(error, "return" if returned else "pre-effect-call")
            if not returned: self._require_safe_call()

    def _status_maxima(self, status):
        if type(status) is not dict: return
        for name in MAXIMUM_FIELDS:
            value = status.get(name)
            if type(value) in (int, float): self.maxima[name] = max(self.maxima[name], value)
        quota = status.get("sharedQuota")
        if type(quota) is dict:
            for name in QUOTA_MAXIMUM_FIELDS:
                value = quota.get(name)
                if type(value) in (int, float): self.quota_maxima[name] = max(self.quota_maxima[name], value)

    def observe(self, frame, event, returned):
        if event == "return":
            try:
                # Includes frame/metadata access, counters, maxima, locking,
                # record construction and serialization: NOTHING diagnostic
                # may interrupt receipt of an already-committed lease.
                self._observe_return(frame, returned)
            except BaseException as error:
                self._retain_diagnostic(error, "return-aggregation")
            return
        code = frame.f_code
        if event == "call" and code in (self.reserve_code, self.save_code):
            self._require_safe_call()  # BEFORE the actual function body/effect.
            if code is self.save_code:
                values, owner = frame.f_locals, frame.f_locals["self"]
                with self.lock:
                    self.counters["storeSaveCalls"] += 1
                    self._emit({"event": "actual-store-save-call", "store": str(owner.root),
                        "ownerScope": owner.owner_scope, "revision": values["revision"],
                        "metadataBudgetBytes": owner.metadata_budget_bytes}, returned=False)
            return

    def _observe_return(self, frame, returned):
        code = frame.f_code
        if code not in (self.reserve_code, self.status_code, self.preflight_code): return
        values = frame.f_locals
        with self.lock:
            self.observed_events += 1
            if code is self.reserve_code:
                owner, status = values["self"], values.get("status")
                known = type(returned) is _PolicyResourceLease
                self.counters["reserveReturns"] += 1
                self.counters["actualLeaseReturns" if known else "noLeaseReturns"] += 1
                requested = values["estimated_bytes"]
                self.maximum_requested_bytes = max(self.maximum_requested_bytes, requested)
                self._status_maxima(status)
                large = requested >= LARGE_REQUEST_BYTES
                if large: self.counters["largeReserveReturns"] += 1
                if large or (type(status) is dict and status.get("memoryPressure") is True):
                    self._emit({"event": "actual-reserve-ram-return", "policyId": id(owner),
                        "owner": owner.shared_resource_owner_id, "requestedBytes": requested,
                        "operation": values["operation"], "returnedActualLease": known,
                        "leaseToken": returned._lease.token if known else None,
                        "status": actual_status(status)}, returned=True)
            elif code is self.status_code:
                self.counters["statusReturns"] += 1
                if type(returned) is not dict:
                    self.counters["statusNonRecordReturns"] += 1
                    return
                self._status_maxima(returned)
                reading = values.get("reading")
                if reading is not None:
                    for name in READING_FIELDS:
                        value = getattr(reading, name)
                        if type(value) in (int, float): self.reading_maxima[name] = max(self.reading_maxima[name], value)
                    family = reading.managed_process_memory_bytes
                    if (self.family_rss_limit_bytes is not None and type(family) is int
                            and family > self.family_rss_limit_bytes and self.family_guard_observation is None):
                        self.family_guard_observation = {"actualManagedFamilyRssBytes": family,
                            "limitBytes": self.family_rss_limit_bytes, "actualRootPid": reading.managed_memory_root_pid,
                            "actualScope": reading.managed_memory_scope, "actualVerified": reading.managed_memory_verified}
                        self._emit({"event": "actual-family-rss-limit-observed", **self.family_guard_observation}, returned=True)
                        self._retain_diagnostic(NativeRamFamilyGuardExceeded(self.family_guard_observation), "return-family-rss")
                if returned.get("memoryPressure") is True:
                    self.counters["pressureStatusReturns"] += 1
                    owner, caller = values["self"], frame.f_back
                    operation = (caller.f_locals.get("operation")
                        if caller is not None and caller.f_code is self.reserve_code else None)
                    self._emit({"event": "actual-policy-status-return", "policyId": id(owner),
                        "owner": owner.shared_resource_owner_id, "requestedBytes": values["estimated_ram_bytes"],
                        "operation": operation, "status": actual_status(returned),
                        "actualReading": None if reading is None else {
                            "workerRssBytes": reading.managed_worker_rss_bytes,
                            "managedFamilyRssBytes": reading.managed_process_memory_bytes,
                            "currentWorkerFootprintBytes": reading.process_memory_bytes,
                            "workerPeakBytes": reading.process_peak_memory_bytes}}, returned=True)
            elif code is self.preflight_code and type(returned) is tuple:
                self.counters["storePreflightReturns"] += 1
                owner = values["self"]
                encoding = returned[1] * 32 + owner.chunk_bytes + 4096
                self.maximum_encoding_request = max(self.maximum_encoding_request, encoding)
                self._emit({"event": "actual-store-preflight-return", "store": str(owner.root),
                    "ownerScope": owner.owner_scope, "actualNodeCount": returned[0], "actualEstimateBytes": returned[1],
                    "actualMetadataBudgetBytes": owner.metadata_budget_bytes, "encodingRequestBytes": encoding}, returned=True)
            if self.observed_events - self.last_aggregate_event >= AGGREGATE_INTERVAL:
                self.last_aggregate_event = self.observed_events
                self._emit({"event": "measurement-aggregate", **self.aggregate()}, returned=True)

    def close(self):
        if self.closed: return
        if self.diagnostic_error is None:
            try: self.write({"event": "measurement-final-aggregate", **self.aggregate()})
            except BaseException as error: self._retain_diagnostic(error, "final-aggregate")
        try:
            if self.fd is not None:
                os.fsync(self.fd); os.close(self.fd); self.fd = None
            if self.spill is not None:
                self.spill.backing_closed(); self.spill.release(); self.spill = None
            if self.ram is not None: self.ram.release(); self.ram = None
            self.closed = True
        except BaseException as error:
            error.retirement_owner = self
            raise
        self._require_safe_call()  # Outside the model/lease return path.
