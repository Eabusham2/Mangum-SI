"""Persistent, untrusted *ordering hints* for exact native calibration.

No prompt, learned value, output, RNG, authority or executable route is stored.
Restoration can prioritize an already admitted candidate, never activate it or
remove another candidate. Every operation still performs fresh exact A/B/A
qualification. The bounded metadata-cache pattern is inspired by Smart AI
Studio's speed-profile store; this implementation uses Omni's existing policy.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import stat
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path

_SHA = re.compile(r"[0-9a-f]{64}\Z")
_APPLICATION_ID = 0x4F535048
_MAX_DATABASE_BYTES = 2 * 1024 * 1024
_MAX_PROFILES = 64
_SCHEMA = "CREATE TABLE profiles (fingerprint TEXT PRIMARY KEY, hint_sha256 TEXT NOT NULL, samples INTEGER NOT NULL, total_ns TEXT NOT NULL, updated_ns TEXT NOT NULL)"


def _sha(value):
    return type(value) is str and _SHA.fullmatch(value) is not None


def _digest(value):
    hasher = hashlib.sha256()
    for chunk in json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False).iterencode(value):
        hasher.update(chunk.encode("utf-8"))
    return hasher.hexdigest()


def candidate_hint_sha(candidate):
    """Stable performance identity, not a current route/registry capability."""
    if type(candidate) is not dict:
        raise ValueError("speed hint needs a current candidate")
    keys = ("executionDevice", "deviceId", "memoryGroupId", "backendMode", "asyncDevices", "supported", "fallbackAcknowledged")
    body = {key: candidate[key] for key in keys}
    schedule = candidate.get("regionSchedule")
    if schedule is not None:
        body["regionSchedule"] = {"version": schedule["version"], "regionCount": schedule["regionCount"],
            "outer": candidate_hint_sha(schedule["outerCandidate"]),
            "segments": [{"first": row["first"], "count": row["count"], "candidate": candidate_hint_sha(row["candidate"])}
                         for row in schedule["segments"]]}
    return _digest(body)


def profile_fingerprint(*, model_sha256, runtime_sha256, geometry_sha256, identity, candidates):
    """Never fingerprint/store input, output, live RNG or text hashes."""
    if any(not _sha(value) for value in (model_sha256, runtime_sha256, geometry_sha256)):
        raise ValueError("speed profile lacks actual model/runtime/geometry identity")
    pool = hashlib.sha256()
    for candidate in candidates:
        pool.update(candidate_hint_sha(candidate).encode("ascii"))
    cache = identity.get("cache", {})
    # Like context length in Smart AI Studio, these are stable performance
    # inputs. A cache's content hash or actual RNG/input state is not.
    workload = [identity.get("stageCoverage"), cache.get("heat"), cache.get("backendInitialization")]
    return _digest({"version": 2, "model": model_sha256, "runtime": runtime_sha256, "geometry": geometry_sha256,
        "hardware": identity["topologySha256"], "budget": identity["budgetSha256"], "policy": identity["policySha256"],
        "workKind": identity["workKind"], "workloadClass": workload, "candidates": pool.hexdigest()})


@contextmanager
def _profile_ram_scope(scope):
    """Do not turn the original Stop into a later optional cleanup error."""
    stopped = None
    try:
        with scope:
            try: yield
            except InterruptedError as error:
                stopped = error
                raise
    except BaseException as cleanup:
        if stopped is None or cleanup is stopped: raise
        raise stopped from cleanup


class SpeedProfileStore:
    """Small, corruption-tolerant cache; SQLite data never grants authority."""
    def __init__(self, path, *, reserve_ram, require_disk, clock_ns=time.time_ns):
        self.path = Path(path).absolute()
        self.reserve_ram, self.require_disk, self.clock_ns = reserve_ram, require_disk, clock_ns

    def _leaf(self):
        try: return self.path.lstat()
        except FileNotFoundError: return None

    @staticmethod
    def _leaf_signature(info):
        if info is None: return None
        return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns,
                getattr(info, "st_file_attributes", 0))

    @staticmethod
    def _regular_leaf(info):
        return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= _MAX_DATABASE_BYTES
                and not getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))

    def _open(self, *, write=False, create=False):
        before = self._leaf()
        if (before is None and not (write and create)) or (before is not None and not self._regular_leaf(before)):
            return None
        issued = False
        if write:
            existing_bytes = before.st_size if before is not None else 0
            self.require_disk(existing_bytes + 131072, "native speed-profile derived metadata and rollback journal")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Admission may change the namespace. Never initialize a database
            # that appeared while we were waiting for the budget callback.
            if self._leaf_signature(before) != self._leaf_signature(self._leaf()): return None
            if before is None:
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
                descriptor = os.open(self.path, flags, 0o600)
                try: before = os.fstat(descriptor)
                finally: os.close(descriptor)
                issued = True
                if not self._regular_leaf(before) or self._leaf_signature(before) != self._leaf_signature(self._leaf()):
                    return None
        # SQLite never gets CREATE. Schema writes require our exclusively
        # created leaf, not an exists() result obtained before callbacks.
        connection = sqlite3.connect(self.path.as_uri() + ("?mode=rw" if write else "?mode=ro"),
            uri=True, timeout=0.02)
        try:
            if self._leaf_signature(before) != self._leaf_signature(self._leaf()):
                raise ValueError("speed-profile cache leaf changed during open")
            connection.execute("PRAGMA trusted_schema=OFF")
            connection.execute("PRAGMA cache_size=-64")
            connection.execute("PRAGMA mmap_size=0")
            if issued:
                connection.execute("PRAGMA application_id=" + str(_APPLICATION_ID))
                connection.execute(_SCHEMA)
                connection.commit()
            if connection.execute("PRAGMA application_id").fetchone()[0] != _APPLICATION_ID:
                raise ValueError("not an Omni speed-profile cache")
            schema = connection.execute("SELECT type,name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
            if schema != [("table", "profiles", _SCHEMA)]:
                raise ValueError("speed-profile cache has an incompatible schema")
            return connection
        except BaseException:
            connection.close()
            raise

    def _reservation_bytes(self):
        try: size = min(_MAX_DATABASE_BYTES, self.path.lstat().st_size)
        except OSError: size = 0
        return 262144 + size * 4

    def get(self, fingerprint):
        row = self._record(fingerprint)
        return None if row is None else row[0]

    def _record(self, fingerprint):
        if not _sha(fingerprint): return None
        try:
            with _profile_ram_scope(self.reserve_ram(self._reservation_bytes(), "native speed-profile cache read")):
                connection = self._open()
                if connection is None: return None
                try:
                    row = connection.execute("SELECT hint_sha256,samples,total_ns,updated_ns FROM profiles WHERE fingerprint=?", (fingerprint,)).fetchone()
                    if (row is None or not _sha(row[0]) or type(row[1]) is not int or row[1] < 2
                            or type(row[2]) is not str or not row[2].isdigit() or not 1 <= len(row[2]) <= 80 or int(row[2]) <= 0
                            or type(row[3]) is not str or not row[3].isascii() or not row[3].isdigit()
                            or not 1 <= len(row[3]) <= 80):
                        return None
                    return row
                finally: connection.close()
        except InterruptedError:
            raise
        except Exception:
            return None

    def put(self, fingerprint, hint_sha256, evidence):
        if (not _sha(fingerprint) or not _sha(hint_sha256) or type(evidence) is not dict
                or type(evidence.get("samples")) is not int or not 2 <= evidence["samples"] <= (1 << 53) - 1
                or type(evidence.get("sumNanoseconds")) is not str or not evidence["sumNanoseconds"].isdigit()
                or not 1 <= len(evidence["sumNanoseconds"]) <= 80 or int(evidence["sumNanoseconds"]) <= 0):
            return False
        try:
            with _profile_ram_scope(self.reserve_ram(self._reservation_bytes(), "native speed-profile cache write")):
                connection = self._open(write=True, create=True)
                if connection is None: return False
                try:
                    with connection:
                        connection.execute("INSERT OR REPLACE INTO profiles VALUES (?,?,?,?,?)",
                            (fingerprint, hint_sha256, evidence["samples"], evidence["sumNanoseconds"], str(self.clock_ns())))
                        connection.execute("DELETE FROM profiles WHERE fingerprint IN (SELECT fingerprint FROM profiles ORDER BY length(updated_ns) DESC,updated_ns DESC,fingerprint LIMIT -1 OFFSET ?)", (_MAX_PROFILES,))
                    return True
                finally: connection.close()
        except InterruptedError:
            raise
        except Exception:
            return False

    def discard(self, fingerprint, *, expected=None):
        if not _sha(fingerprint): return
        try:
            with _profile_ram_scope(self.reserve_ram(self._reservation_bytes(), "native speed-profile cache invalidation")):
                connection = self._open(write=True)
                if connection is None: return
                try:
                    with connection:
                        if expected is None:
                            connection.execute("DELETE FROM profiles WHERE fingerprint=?", (fingerprint,))
                        else:
                            # A separately completed writer can replace this
                            # preference while the current owner remeasures.
                            connection.execute("DELETE FROM profiles WHERE fingerprint=? AND hint_sha256=?"
                                " AND samples=? AND total_ns=? AND updated_ns=?", (fingerprint, *expected))
                finally: connection.close()
        except InterruptedError:
            raise
        except Exception:
            pass


class NativeSpeedProfile:
    """A persisted preference can only reorder the current admitted pool."""
    def __init__(self, store, fingerprint, candidates):
        self.store, self.fingerprint, self.candidates = store, fingerprint, candidates
        saved_row = store._record(fingerprint)
        matched, count = None, 0
        if saved_row is not None:
            for row in candidates:
                if candidate_hint_sha(row) == saved_row[0]:
                    matched, count = row["planSha256"], count + 1
        self.preferred_plan_sha = matched if count == 1 else None
        self._restored_row = saved_row if count == 1 else None

    def record(self, decision, selected_candidate):
        controls = decision.get("calibration", {})
        if (decision.get("decision") != "propose-at-quiescence"
                or controls.get("validControls") is not True
                or selected_candidate["planSha256"] != decision.get("proposedCandidate", {}).get("planSha256")):
            if (self._restored_row is not None and controls.get("validControls") is True
                    and decision.get("decision") == "retain-supported-current-fallback"
                    and selected_candidate["planSha256"] == decision.get("currentCandidate", {}).get("planSha256")
                    and controls.get("measuredLosingProfilePlanSha256") == self.preferred_plan_sha):
                self.store.discard(self.fingerprint, expected=self._restored_row)
            return
        candidate = next((row for row in self.candidates if row == selected_candidate), None)
        if candidate is None: return
        self.store.put(self.fingerprint, candidate_hint_sha(candidate), decision.get("candidateEvidence"))


def prepare_speed_profile(ops, operation, review, candidates):
    """Optional cache failures cannot change the actual operation/fallback."""
    try:
        factory = getattr(ops, "speed_profile", None)
        return factory(operation, review, candidates) if callable(factory) else None
    except InterruptedError:
        raise
    except Exception:
        return None


def speed_profile_selector(profile, selector):
    """Verify the restored preference using only the already issued trial stream."""
    preferred = None if profile is None else profile.preferred_plan_sha
    return (partial(selector, prior_profile_plan_sha256=preferred) if _sha(preferred) else selector)


def record_speed_profile(profile, decision, selected_candidate):
    if profile is not None:
        try: profile.record(decision, selected_candidate)
        except InterruptedError: raise
        except Exception: pass
