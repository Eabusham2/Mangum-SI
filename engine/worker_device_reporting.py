"""Current-process driver reports for existing Main-owned device grants.

No brain construction, Load, device selection or new allocation grant. The
ledger validates this real process's birth/custody and the captured Main grant
again after the sampler returns. A missing/failed report is unknown, never a
synthetic zero. Stdout remains owned by the worker protocol.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
import re
import threading
import sys
import time

from device_usage_scope import device_usage_source_kind


_OWNER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SESSION = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z")
_MAX_SAFE = (1 << 53) - 1


def _driver_samples(grants, *, torch_module):
    from omni_core.process_device_usage import sample_current_process_devices
    return sample_current_process_devices(grants, torch_module=torch_module)


class WorkerDeviceReporter:
    """One bounded metadata thread, independent of the serial neural queue."""

    def __init__(self, owner, *, ledger_provider, torch_module, sample_provider=_driver_samples,
                 interval_seconds=0.25, monotonic=time.monotonic):
        if (not isinstance(owner, str) or not _OWNER.fullmatch(owner)
                or type(interval_seconds) not in (int, float) or not 0 < interval_seconds <= 0.5
                or not callable(ledger_provider) or not callable(sample_provider)):
            raise ValueError("worker GPU reporting needs an exact actor and bounded observation interval")
        self.owner, self.ledger_provider = owner, ledger_provider
        self.torch_module, self.sample_provider = torch_module, sample_provider
        self.interval, self.monotonic = float(interval_seconds), monotonic
        self._stop = threading.Event()
        self._tick_lock, self._publish_lock, self._state_lock = threading.Lock(), threading.Lock(), threading.Lock()
        self._thread = None
        self._closed = False
        self._state = {"measurementVerified": False, "reportedDevices": 0, "failedDevices": 0,
            "reason": "awaiting-existing-main-device-grants"}

    def _state_update(self, **value):
        with self._state_lock:
            self._state = dict(value)

    def status(self):
        with self._state_lock:
            return {**self._state, "stopped": self._stop.is_set()}

    @staticmethod
    def _identity(value):
        if not isinstance(value, dict):
            raise ValueError("device report requires a captured grant identity")
        identity = tuple(value.get(key) for key in ("deviceId", "executionDevice", "memoryGroupId"))
        if any(not isinstance(part, str) or not part or len(part) > 256 for part in identity):
            raise ValueError("device report lost its exact current identity")
        return identity

    @classmethod
    def _observation(cls, grant, reports):
        if not isinstance(reports, list) or len(reports) != 1 or cls._identity(reports[0]) != cls._identity(grant):
            raise ValueError("driver sample changed or omitted its captured Main device")
        report = reports[0]
        allocated, observed = report.get("allocatedBytes"), report.get("measuredAtNs")
        scope = device_usage_source_kind(grant["executionDevice"])
        if (report.get("verified") is not True or report.get("usageScope") != scope
                or type(allocated) is not int or not 0 <= allocated <= _MAX_SAFE
                or type(observed) is not int or not 0 < observed < (1 << 63)):
            raise ValueError("driver sample is unavailable, unverified or outside exact byte accounting")
        return {"deviceId": report["deviceId"], "executionDevice": report["executionDevice"],
            "memoryGroupId": report["memoryGroupId"], "allocatedBytes": allocated,
            "observedNs": observed, "usageScope": scope, "measurementVerified": True}

    def sample_once(self):
        """Publish genuine current-PID samples, not an exhaustive-family claim."""
        if self._stop.is_set():
            return 0
        with self._tick_lock:
            if self._stop.is_set():
                return 0
            reported, failed, failure = 0, 0, None
            try:
                # The normal heartbeat also retires expired byte-storage
                # views after all brains unload. Never import/create the
                # neural runtime merely to perform this cleanup.
                storage_runtime = sys.modules.get("omni_core.ultra_device_resources")
                cleanup = getattr(storage_runtime, "retry_optional_tensor_storage_cleanup", None)
                if callable(cleanup):
                    cleanup()
                ledger = self.ledger_provider()
                grants = ledger.process_device_grants(self.owner)
                if not isinstance(grants, (list, tuple)) or len(grants) > 256:
                    raise ValueError("current device grants exceed their metadata envelope")
                # Capture before invoking any provider. It cannot silently
                # rewrite the expected grant to a newer epoch during its I/O.
                grants = copy.deepcopy(grants)
                identities = [self._identity(grant) for grant in grants]
                if len(set(identities)) != len(identities):
                    raise ValueError("current device grants repeat an identity")
                # One provider frame covers the device list (not one driver
                # subprocess per GPU). Complete coverage is validated before
                # publishing any record from that frame.
                reports = self.sample_provider(copy.deepcopy(grants), torch_module=self.torch_module) if grants else []
                if not isinstance(reports, list) or len(reports) != len(grants):
                    raise ValueError("driver frame lost its exact device coverage")
                by_identity = {self._identity(report): report for report in reports}
                if len(by_identity) != len(grants) or set(by_identity) != set(identities):
                    raise ValueError("driver frame repeats or changes its device identities")
                observations = [self._observation(grant, [by_identity[self._identity(grant)]]) for grant in grants]
                for grant, observation in zip(grants, observations):
                    if self._stop.is_set():
                        break
                    try:
                        with self._publish_lock:
                            if self._stop.is_set():
                                break
                            counter = by_identity[self._identity(grant)].get("nativeReservationCounter")
                            options = ({} if counter is None or not callable(getattr(ledger, "process_device_reservation_sample", None))
                                else {"native_reservation_counter": counter})
                            ledger.record_process_device_sample(self.owner, observation, expected_grant=grant, **options)
                        reported += 1
                    except Exception as error:
                        failed += 1
                        failure = type(error).__name__
                self._state_update(measurementVerified=bool(reported) and failed == 0,
                    reportedDevices=reported, failedDevices=failed,
                    reason="sample-unavailable:" + failure if failure else
                        "awaiting-existing-main-device-grants" if not grants else
                        "current-process-driver-samples" if all(row["usageScope"] == "process-driver" for row in observations)
                        else "current-process-device-samples")
            except Exception as error:
                self._state_update(measurementVerified=False, reportedDevices=0, failedDevices=0,
                    reason="sample-unavailable:" + type(error).__name__)
            return reported

    def _run(self):
        while not self._stop.is_set():
            started = self.monotonic()
            self.sample_once()
            # A slow provider cannot overlap its own next observation. Its
            # old sample ages out at the independent ledger freshness guard.
            self._stop.wait(max(0.0, self.interval - (self.monotonic() - started)))

    def start(self):
        with self._publish_lock:
            if self._closed:
                raise RuntimeError("worker GPU reporter was already closed")
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="omni-process-device-reporting", daemon=True)
                self._thread.start()
        return self

    def close(self):
        self._stop.set()
        # No publication can begin after close returns. A current bounded
        # SQLite write may finish; its original observation time never changes.
        with self._publish_lock:
            self._closed = True
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._state_update(measurementVerified=False, reportedDevices=0, failedDevices=0, reason="reporter-stopped")


def start_worker_device_reporting(*, torch_module, environment=None, sample_provider=_driver_samples,
                                  ledger_factory=None, interval_seconds=0.25):
    """Only a trusted pooled worker is eligible; standalone starts no thread."""
    environment = dict(os.environ if environment is None else environment)
    actor, session = environment.get("OMNI_MEMORY_BRAIN_OWNER_ID"), environment.get("OMNI_MEMORY_OWNER_SESSION")
    path = environment.get("OMNI_SHARED_RESOURCE_LEDGER")
    if (environment.get("OMNI_MEMORY_OWNER_SCOPE") != "brain-worker-family"
            or not isinstance(actor, str) or not _OWNER.fullmatch(actor)
            or not isinstance(session, str) or not _SESSION.fullmatch(session)
            or not isinstance(path, str) or not Path(path).is_absolute()):
        return None
    location, retained = Path(path), []
    def ledger_provider():
        # Wait for Main's actual file; never create a new ledger merely to
        # advertise a worker or bootstrap a missing allocation grant.
        if location.is_symlink() or not location.is_file():
            raise ValueError("current Main resource ledger is unavailable")
        if not retained:
            if ledger_factory is None:
                from omni_core.shared_resource_ledger import SharedResourceLedger
                retained.append(SharedResourceLedger(location))
            else:
                retained.append(ledger_factory(location))
        return retained[0]
    return WorkerDeviceReporter(actor, ledger_provider=ledger_provider, torch_module=torch_module,
        sample_provider=sample_provider, interval_seconds=interval_seconds).start()
