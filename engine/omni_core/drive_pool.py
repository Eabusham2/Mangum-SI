"""Authorized session-owned ephemeral spill files across physical drive pools.

Imported configuration paths are preferences, never authority. The desktop
picker records local owner grants in the shared ledger; this module only reads
them. Authoritative checkpoints keep their existing instance-local paths.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import stat
import struct
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

from .demand_allocation import MAX_SAFE, demand_allocation_increase
from .shared_resource_ledger import SharedAllocationLease, SharedQuotaPause


def selection_signature(selection):
    body = {key: selection[key] for key in ("deviceId", "enabled", "mode")}
    body["percentBits"] = struct.pack(">d", float(selection["percent"])).hex()
    return "native-spill-selection-1:" + hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _directory_identity(path):
    value = Path(path).lstat()
    if (not stat.S_ISDIR(value.st_mode) or stat.S_ISLNK(value.st_mode)
            or int(getattr(value, "st_file_attributes", 0)) & 0x400):
        raise ValueError("spill root must remain a real directory")
    return str(value.st_dev), str(value.st_ino)


class PlacedSpillLease:
    def __init__(self, manager, grant, directory, identity, path, quota, promised):
        self.manager, self.grant = manager, grant
        self.directory, self.identity, self.path = directory, identity, path
        self.quota, self.promised_bytes = quota, promised
        self.allocated = False
        self._held = False
        self._physical = None

    def owns_path(self, path):
        if Path(path) != self.path or self.path.parent != self.directory:
            return False
        self.manager.verify_grant(self.grant)
        return _directory_identity(self.directory) == self.identity

    def bind_path(self, path):
        if not self.owns_path(path):
            raise ValueError("spill lease cannot bind a caller-selected path")
        self.quota.bind_path(path)
        return self

    def open(self, flags=os.O_RDWR):
        if not self.owns_path(self.path):
            raise ValueError("spill directory identity changed before allocation")
        flags |= os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        if os.open in os.supports_dir_fd:
            parent = os.open(self.directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
            try:
                observed = os.fstat(parent)
                if (str(observed.st_dev), str(observed.st_ino)) != self.identity:
                    raise ValueError("spill directory identity changed before open")
                return os.open(self.path.name, flags, 0o600, dir_fd=parent)
            finally:
                os.close(parent)
        return os.open(self.path, flags, 0o600)

    def commit(self, actual_allocated_bytes=None, *, path=None, promised_bytes=0, retain_open_backing=False, _expected_file=None):
        self.bind_path(self.path if path is None else path)
        if _expected_file is None:
            self.quota.commit(actual_allocated_bytes, path=self.path, promised_bytes=promised_bytes,
                              retain_open_backing=retain_open_backing)
        else:
            self.quota.commit(actual_allocated_bytes, path=self.path, promised_bytes=promised_bytes,
                              retain_open_backing=retain_open_backing, _expected_file=_expected_file)
        self.allocated = True
        self._held = retain_open_backing
        if _expected_file is None:
            value = self.path.stat()
            self._physical = int(value.st_blocks) * 512 if hasattr(value, "st_blocks") else value.st_size
        else:
            self._physical = self.quota._physical  # Same descriptor-checked observation used by SQL.
        return self

    def _require_file_publication(self, publication, *, created=True):
        from .bounded_tensor_io import _OwnedTensorPublication
        if (type(publication) is not _OwnedTensorPublication or publication.path != self.path.absolute()
                or publication.parent_identity is None
                or created and (publication.temporary is None or publication.temporary.parent != self.directory.absolute())
                or not self.owns_path(self.path)
                or tuple(str(value) for value in publication.parent_identity[:2]) != self.identity):
            raise ValueError("selected publication lost its original grant/parent/target")

    def begin_file_publication(self, publication):
        self._require_file_publication(publication, created=False)
        self.quota.begin_file_publication(publication)
        return self

    def prepare_file_publication(self, publication):
        self._require_file_publication(publication)
        publication.require_created_temporary()
        self.quota.prepare_file_publication(publication)
        self.allocated, self._held = True, True
        info = publication._original()
        self._physical = info.st_blocks * 512 if hasattr(info, "st_blocks") else info.st_size
        return self

    def finish_file_publication(self, publication):
        self._require_file_publication(publication)
        self.quota.finish_file_publication(publication)
        self.allocated, self._held = True, True
        info = publication._original()
        self._physical = info.st_blocks * 512 if hasattr(info, "st_blocks") else info.st_size
        return self

    def refresh_physical(self):
        value = self.path.stat()
        physical = int(value.st_blocks) * 512 if hasattr(value, "st_blocks") else value.st_size
        if physical != self._physical:
            self.commit(path=self.path, promised_bytes=value.st_size, retain_open_backing=self._held)

    def extend_promise(self, byte_count, operation="existing selected-drive journal growth"):
        return self.manager.extend_open(self, byte_count, operation)

    def release(self):
        self.quota.release()
        with self.manager._lock:
            if not self.path.exists():
                self.manager._retire_empty_unopened_directory(self.directory, self.identity, self.quota.ledger)

    def release_unopened_spill(self, path):
        with self.manager._lock:
            try:
                if self.allocated or not self.owns_path(path): return False
            except InterruptedError: raise
            except (OSError, ValueError): return False
            if not self.quota.release_unopened_spill(path): return False
            self.manager._retire_empty_unopened_directory(self.directory, self.identity, self.quota.ledger)
            return True

    def backing_closed(self):
        self.quota.backing_closed()
        self.release()


class _UnopenedDriveReservation:
    """Hold an exact promise until handoff, or retire it without adopting a path."""

    def __init__(self, manager, grant, path):
        self.manager, self.grant, self.path = manager, grant, path
        self.quota = self.placed = None
        self.directory_identity = None
        self.retiring = self._settling = False

    def close(self):
        with self.manager._lock:
            pending = self.manager._unopened_reservations
            if self not in pending:
                return  # Handoff or an acknowledged retry already owns this result.
            if not self.retiring or self._settling:
                raise RuntimeError("selected spill reservation cannot retire during its active operation")
            self._settling = True
            try:
                if self.placed is None:
                    self.manager.verify_grant(self.grant)
                elif (self.placed.allocated or self.placed.quota is not self.quota
                        or not self.placed.owns_path(self.path)):
                    raise OSError("selected spill lost its original unopened placement")
                if self.quota.release_unopened_spill(self.path) is not True:
                    raise OSError("selected spill awaits retirement of its original unopened promise")
                pending.discard(self)
                if self.directory_identity is not None:
                    self.manager._retire_empty_unopened_directory(self.path.parent, self.directory_identity, self.quota.ledger)
            finally:
                self._settling = False


class DrivePoolManager:
    def __init__(self, policy, settings, *, disk_usage=shutil.disk_usage):
        self.policy, self.settings, self.disk_usage = policy, settings, disk_usage
        self._session = uuid.uuid4().hex
        self._directories = {}
        self._lock = threading.RLock()
        self._cleanup_done = False
        self._demand_proposals = {}
        self._accepted_proposals = {}
        self._unopened_reservations = set()

    def _retry_unopened_reservations(self):
        for reservation in tuple(self._unopened_reservations):
            if reservation.retiring and not reservation._settling:
                try:
                    reservation.close()
                except InterruptedError:
                    raise
                except (OSError, ValueError):
                    pass  # A different eligible placement can still fit while this promise stays charged.

    def _retire_empty_unopened_directory(self, directory, identity, ledger):
        # An empty directory does not imply no owners. A sibling may still
        # be in placement, or have a bound lease but no opened descriptor.
        if any(holder.path.parent == directory for holder in self._unopened_reservations):
            return
        try:
            if _directory_identity(directory) != identity:
                return
            with os.scandir(directory) as entries:
                if next(entries, None) is not None:
                    return  # Normal nonempty cleanup needs no additional ledger transaction.
            prefix = str(directory) + os.sep
            with ledger._transaction() as db:
                if db.execute("SELECT 1 FROM leases WHERE substr(path,1,?)=? LIMIT 1", (len(prefix), prefix)).fetchone():
                    return
                if _directory_identity(directory) == identity:
                    directory.rmdir()
        except (OSError, ValueError, sqlite3.Error):
            pass  # Optional directory housekeeping cannot undo a lease ACK.

    def cleanup_stale(self, choices, cancelled=None):
        """Retire only registered generated files from demonstrably dead jobs."""
        by_id = {grant["pool_id"]: grant for grant, _selection in choices}
        ledger = self.policy.shared_ledger
        cursor = ""
        while True:
            rows = ledger.drive_cleanup_candidates(self.policy.shared_resource_owner_id, after_token=cursor)
            if not rows:
                return
            for record in rows:
                if cancelled is not None:
                    cancelled()
                cursor = record["token"]
                grant = by_id.get(record["pool_id"])
                if grant is None or ledger.drive_backing_has_live_owner(record["token"]):
                    continue
                self.verify_grant(grant)
                path = Path(record["path"])
                published_temp = re.fullmatch(r"[a-f0-9]{32}\.packed-rollback\.[a-z0-9_]{8}\.tmp", path.name) is not None
                if (path.parent.parent != Path(grant["backing_path"])
                        or re.fullmatch(r"[a-f0-9]{32}", path.parent.name) is None
                        or (re.fullmatch(r"[a-f0-9]{32}\.(?:packed-page|router-page|activity|saved-activation|packed-rollback|mcp-media)", path.name) is None
                            and not published_temp)
                        or published_temp and record["identity"] is None):
                    continue
                try:
                    if ledger.native_media_data_protected(record["token"]):
                        continue  # Original retained DATA is not a dead-session temporary.
                    if not ledger.file_publication_cleanup_allowed(record["token"], path, require_publication=published_temp): continue
                    _directory_identity(path.parent)
                    value = path.lstat()
                    identity = "%d:%d" % (value.st_dev, value.st_ino)
                    if (not stat.S_ISREG(value.st_mode) or value.st_nlink != 1
                            or int(getattr(value, "st_file_attributes", 0)) & 0x400
                            or record["identity"] is not None and identity != record["identity"]):
                        continue
                    if ledger.native_media_data_protected(record["token"]): continue
                    path.unlink()
                except FileNotFoundError:
                    pass
                except InterruptedError:
                    raise
                except OSError:
                    continue  # Detached/OS-held storage remains charged.
                SharedAllocationLease(ledger, record["token"], "spill").backing_closed()
                try:
                    path.parent.rmdir()
                except OSError:
                    pass

    @staticmethod
    def verify_grant(grant):
        root, backing = Path(grant["path"]), Path(grant["backing_path"])
        if (not root.is_absolute() or backing.parent != root
                or not backing.name.startswith(".omni-spill-")):
            raise ValueError("invalid local spill-root grant")
        if _directory_identity(root) != (grant["device"], grant["inode"]):
            raise ValueError("selected drive root changed; select it again")
        if _directory_identity(backing) != (grant["backing_device"], grant["backing_inode"]):
            raise ValueError("owned drive backing changed; select the drive again")

    def _selected(self, *, prefer_external=False):
        roots = self.settings["storageDirectories"]
        if not self.settings["allowStorageSpill"]:
            raise SharedQuotaPause("storage spill is disabled", {"spillDisabled": True})
        if not roots:
            return []
        grants = {value["path"]: value for value in self.policy.shared_ledger.authorized_drive_pools(self.policy.shared_resource_owner_id)}
        result = []
        for root in roots:
            # Do not resolve a path provided by imported metadata into new
            # authority. It must match the exact canonical path from the picker.
            grant = grants.get(root)
            if grant is None:
                raise SharedQuotaPause("select the requested spill directories on this device first", {"storageAuthorizationRequired": True})
            self.verify_grant(grant)
            identifier = "storage:" + hashlib.sha256(root.encode()).hexdigest()[:24]
            choice = next((item for item in self.settings["allocations"] if item["deviceId"] == identifier),
                          {"deviceId": identifier, "enabled": True, "mode": "auto", "percent": 90, "autoIncrease": False})
            if choice["enabled"]:
                result.append((grant, choice))
        # Preserve the original rate order except for retained KV, which
        # should keep more room free on the volume containing checkpoints.
        # The registered physical group also identifies aliases (e.g. APFS).
        primary_device = primary_group = None
        if prefer_external and len(result) > 1:
            try:
                primary_device = str(self.policy.probe_path.stat().st_dev)
            except OSError:
                pass  # Never make a new placement grant from a guessed root.
            if primary_device is not None:
                primary_group = self.policy.shared_ledger.spill_physical_group(primary_device)
        def on_primary(grant):
            return primary_group == grant["physical_group"] if primary_group is not None else primary_device == grant["device"]
        return sorted(result, key=lambda item: (on_primary(item[0]), -int(item[0]["rate"]), item[0]["pool_id"]))

    def _proposed_ceiling(self, grant, selection, usage, reserve, additional_bytes):
        """Propose opt-in growth; the following ledger transaction admits it.

        Snapshot arithmetic is not a new grant. Every write still checks the
        current global pool, physical group and real remaining drive space
        together in reserve_drive/extend_open_drive_spill.
        """
        safe_capacity = max(0, int(usage.free) - reserve)
        baseline = int(safe_capacity * selection["percent"] / 100)
        if not (selection["enabled"] and selection["autoIncrease"]
                and self.settings["allowStorageSpill"] and self.settings["autoIncreaseStorage"]):
            return baseline
        ledger = self.policy.shared_ledger
        group = next((item for item in ledger.drive_usage(self.policy.shared_resource_owner_id)
            if item["physicalGroup"] == grant["physical_group"]), None)
        status = ledger.status()
        if group is None:
            return baseline  # No observed group authority, hence no new proposal.
        values = (group.get("chargedBytes"), group.get("pendingBytes"),
            status.get("physicalSpillUsageBytes"), status.get("pendingSpillBytes"),
            status.get("largestConfiguredPoolBytes"), additional_bytes, safe_capacity)
        if any(type(value) is not int or not 0 <= value <= MAX_SAFE for value in values):
            return baseline
        group_used = values[0] + values[1]
        required = group_used + additional_bytes
        if required > MAX_SAFE:
            return baseline
        other_groups = max(0, values[2] + values[3] - group_used)
        authorized = max(0, values[4] - other_groups)
        previous = self._accepted_proposals.get(grant["pool_id"])
        remembered = previous[1] if previous is not None and previous[0] == selection_signature(selection) else 0
        current = max(baseline, remembered)
        result = demand_allocation_increase(current_ceiling_bytes=current,
            capacity_bytes=safe_capacity, authorized_maximum_bytes=authorized,
            required_bytes=required, enabled=True, auto_increase=True)
        self._demand_proposals[selection["deviceId"]] = {**result,
            "physicalGroup": grant["physical_group"], "proposalOnly": True,
            "demandBasis": "group-charges-and-pending-plus-next-write-upper-bound"}
        return result["ceilingBytes"]

    def demand_proposals(self):
        with self._lock:
            return {identifier: dict(value) for identifier, value in self._demand_proposals.items()}

    def require_selected(self):
        """Verify existing enabled drive grants without issuing a lease."""
        with self._lock:
            if not self._selected():
                raise SharedQuotaPause("no authorized selected drive is enabled", {"storageAuthorizationRequired": True})

    def allocate(self, byte_count, operation, suffix, *, cancelled=None, prefer_external=False):
        if type(byte_count) is not int or byte_count < 0 or suffix not in {".packed-page", ".router-page", ".activity", ".saved-activation", ".packed-rollback", ".mcp-media"}:
            raise ValueError("invalid internal spill allocation")
        with self._lock:
            if self._unopened_reservations:
                self._retry_unopened_reservations()
            choices = self._selected(prefer_external=prefer_external) if prefer_external else self._selected()
            if not self.settings["storageDirectories"]:
                return None  # Preserve the existing single-drive path exactly.
            if not self._cleanup_done:
                self.cleanup_stale(choices, cancelled)
                self._cleanup_done = True
            failures = []
            for grant, selection in choices:
                if cancelled is not None:
                    cancelled()
                self.verify_grant(grant)
                usage = self.disk_usage(grant["path"])
                reserve = max(int(self.policy.configured_disk_reserve), self.policy._adaptive_disk_reserve(int(usage.total)))
                try:
                    unit = max(4096, int(os.statvfs(grant["path"]).f_frsize))
                except (AttributeError, OSError):
                    unit = 65536
                promised = math.ceil(byte_count / unit) * unit
                proposed = self._proposed_ceiling(grant, selection, usage, reserve, promised)
                # Enabling automatic growth alone is not a manual resize and
                # cannot bypass the separate storage-auto-increase switch.
                signature = selection_signature(selection)
                directory = Path(grant["backing_path"]) / self._session
                path = directory / (uuid.uuid4().hex + suffix)
                reservation = _UnopenedDriveReservation(self, grant, path)
                self._unopened_reservations.add(reservation)
                try:
                    try:
                        reservation.quota = self.policy.shared_ledger.reserve_drive(self.policy.shared_resource_owner_id,
                            grant["pool_id"], promised, proposed_ceiling=proposed, selection_signature=signature,
                            auto_increase=selection["autoIncrease"] and self.settings["autoIncreaseStorage"],
                            free_bytes=int(usage.free), reserve_bytes=reserve)
                    except SharedQuotaPause as error:
                        failures.append(error.status)
                        continue
                    self._accepted_proposals[grant["pool_id"]] = (signature, proposed)
                    if grant["pool_id"] not in self._directories:
                        directory.mkdir(mode=0o700, exist_ok=False)
                        self._directories[grant["pool_id"]] = _directory_identity(directory)
                    elif not directory.exists():
                        directory.mkdir(mode=0o700, exist_ok=False)
                        self._directories[grant["pool_id"]] = _directory_identity(directory)
                    identity = self._directories[grant["pool_id"]]
                    if _directory_identity(directory) != identity:
                        raise ValueError("session spill directory was replaced")
                    reservation.directory_identity = identity
                    lease = reservation.placed = PlacedSpillLease(self, grant, directory, identity, path,
                        reservation.quota, promised)
                    lease.bind_path(path)
                    if cancelled is not None:
                        cancelled()
                    self._unopened_reservations.discard(reservation)
                    return lease
                except BaseException as error:
                    if reservation.quota is not None:
                        reservation.retiring = True
                        try:
                            reservation.close()
                        except BaseException as cleanup:
                            try:
                                if getattr(error, "retirement_owner", None) is None:
                                    error.retirement_owner = reservation
                                if getattr(error, "cleanup_retirement_owner", None) is None:
                                    error.cleanup_retirement_owner = reservation
                                if getattr(error, "cleanup_error", None) is None:
                                    error.cleanup_error = cleanup
                            except BaseException:
                                pass  # Never replace the active error just to attach retry metadata.
                    raise
                finally:
                    if reservation.quota is None:
                        self._unopened_reservations.discard(reservation)
            raise SharedQuotaPause(operation + " awaits a selected drive pool", {"drivePlacementFailures": failures, "sourceDiscarded": False})

    def extend_open(self, lease, byte_count, operation):
        """Same selected path/token, with a fresh atomic future-write charge."""
        if type(lease) is not PlacedSpillLease or lease.manager is not self or type(byte_count) is not int or byte_count < 0:
            raise ValueError("journal growth needs its actual placed backing and exact bytes")
        with self._lock:
            if not lease.allocated or not lease._held or not lease.owns_path(lease.path):
                raise ValueError("journal growth lost its actual open selected backing")
            choice = next(((grant, selection) for grant, selection in self._selected()
                if grant["pool_id"] == lease.grant["pool_id"]), None)
            if choice is None:
                raise SharedQuotaPause(operation + " awaits its original enabled selected drive", {"sourceDiscarded": False})
            grant, selection = choice; self.verify_grant(grant)
            usage = self.disk_usage(grant["path"])
            reserve = max(int(self.policy.configured_disk_reserve), self.policy._adaptive_disk_reserve(int(usage.total)))
            try: unit = max(4096, int(os.statvfs(grant["path"]).f_frsize))
            except (AttributeError, OSError): unit = 65536
            target = math.ceil(byte_count / unit) * unit
            observed = lease.path.stat()
            physical = int(observed.st_blocks) * 512 if hasattr(observed, "st_blocks") else observed.st_size
            # The ledger may retain an even larger historical charge, so this
            # is an upper bound, never fabricated measured usage. The atomic
            # extension below remains the authority for the exact delta.
            previous = max(lease.promised_bytes, lease.quota._promised, physical)
            proposed = self._proposed_ceiling(grant, selection, usage, reserve, max(0, target - previous))
            signature = selection_signature(selection)
            admitted = self.policy.shared_ledger.extend_open_drive_spill(lease.quota.token,
                self.policy.shared_resource_owner_id, grant["pool_id"], target,
                proposed_ceiling=proposed,
                selection_signature=signature,
                auto_increase=selection["autoIncrease"] and self.settings["autoIncreaseStorage"],
                free_bytes=int(usage.free), reserve_bytes=reserve)
            self._accepted_proposals[grant["pool_id"]] = (signature, proposed)
            lease.promised_bytes, lease.quota._promised = admitted, admitted
            return lease

    def require_fixed_extent(self, lease, capacity, identity, write_bytes=0):
        """Revalidate one paid selected-drive extent without admitting a new byte."""
        self._require_exact_extent(lease, capacity, identity, write_bytes)

    def require_preissued_extent(self, lease, capacity):
        """Recheck a named, still-unopened selected write already in the pending pool."""
        self._require_exact_extent(lease, capacity, None, 0)

    _EXTENT_GRANT_FIELDS = ("path", "backing_path", "device", "inode", "backing_device", "backing_inode", "physical_group")

    def _extent_evidence(self, lease, capacity, identity, choices):
        pending = identity is None
        if (type(lease) is not PlacedSpillLease or lease.manager is not self or lease.allocated is not (not pending)
                or lease._held is not (not pending) or lease.promised_bytes != capacity
                or lease.quota.ledger is not self.policy.shared_ledger):
            raise ValueError("fixed KV suffix requires its original paid selected backing")
        original = lease.grant
        expected = tuple(original[name] for name in self._EXTENT_GRANT_FIELDS)
        choice = next(((grant, selection) for grant, selection in choices if grant["pool_id"] == original["pool_id"]), None)
        if (choice is None or tuple(choice[0][name] for name in self._EXTENT_GRANT_FIELDS) != expected
                or not lease.owns_path(lease.path)):
            raise SharedQuotaPause("fixed KV tail lost its original selected drive", {})
        return expected, selection_signature(choice[1])

    def _require_extent_rows(self, db, lease, capacity, identity, expected, signature):
        original, ledger = lease.grant, lease.quota.ledger
        owner = self.policy.shared_resource_owner_id
        current = db.execute("SELECT p.path,p.backing_path,p.device,p.inode,p.backing_device,p.backing_inode,p.physical_group "
            "FROM drive_pools p JOIN drive_access a USING(pool_id) JOIN owners o ON o.owner=a.owner "
            "WHERE a.owner=? AND p.pool_id=?", (owner, original["pool_id"])).fetchone()
        if current != expected:
            raise SharedQuotaPause("fixed KV tail lost its original selected-drive authorization", {})
        limit = db.execute("SELECT signature FROM drive_limits WHERE owner=? AND pool_id=?",
            (owner, original["pool_id"])).fetchone()
        if limit != (signature,):
            raise SharedQuotaPause("fixed KV tail awaits its current selected-drive allocation", {})
        group = original["physical_group"]
        if identity is None:
            row = db.execute("SELECT owner,state,identity,path,held,pid,session,pool_id,pool_group,bytes,publication "
                "FROM leases WHERE token=? AND kind='spill'", (lease.quota.token,)).fetchone()
            expected_row = (owner, "pending", None, str(lease.path), 0, ledger.pid, ledger.session,
                original["pool_id"], group, capacity, None)
        else:
            row = db.execute("SELECT l.owner,l.state,l.identity,l.path,l.held,l.pid,l.session,l.pool_id,l.pool_group,f.bytes,f.physical,f.pool_group "
                "FROM leases l JOIN files f ON f.identity=l.identity WHERE l.token=? AND l.kind='spill'",
                (lease.quota.token,)).fetchone()
            expected_row = (owner, "allocated", identity, str(lease.path), 1, ledger.pid, ledger.session,
                original["pool_id"], group, capacity, capacity, group)
        if row != expected_row:
            raise ValueError("fixed KV tail lost its original selected-drive charge")
        return group

    @staticmethod
    def _require_extent_capacity(db, ledger, groups):
        global_status = ledger._status(db)
        if (global_status["physicalSpillUsageBytes"] + global_status["pendingSpillBytes"]
                > global_status["largestConfiguredPoolBytes"]):
            raise SharedQuotaPause("fixed KV tail exceeds the current shared spill allocation", global_status)
        drives = {group: ledger._drive_status(db, group) for group in groups}
        for drive in drives.values():
            if drive["chargedBytes"] + drive["pendingBytes"] > drive["largestConfiguredPoolBytes"]:
                raise SharedQuotaPause("fixed KV tail exceeds the current selected-drive allocation", drive)
        return drives

    @contextmanager
    def fixed_extent_snapshot(self, extents):
        """One read transaction through a caller's callback-free paired cursor publication."""
        with self._lock:
            choices = self._selected()
            prepared = [(lease, capacity, identity, *self._extent_evidence(lease, capacity, identity, choices))
                for lease, capacity, identity in extents]
            ledger = self.policy.shared_ledger
            with ledger._transaction() as db:
                groups = {self._require_extent_rows(db, *extent) for extent in prepared}
                self._require_extent_capacity(db, ledger, groups)
                yield

    def _require_exact_extent(self, lease, capacity, identity, write_bytes):
        if type(write_bytes) is not int or not 0 <= write_bytes <= capacity:
            raise ValueError("fixed KV suffix requires its original paid selected backing")
        with self._lock:
            expected, signature = self._extent_evidence(lease, capacity, identity, self._selected())
            ledger = lease.quota.ledger
            usage = self.disk_usage(lease.grant["path"]) if identity is None or write_bytes else None
            with ledger._transaction() as db:
                group = self._require_extent_rows(db, lease, capacity, identity, expected, signature)
                drive = self._require_extent_capacity(db, ledger, (group,))[group]
                if usage is not None:
                    reserve = max(int(self.policy.configured_disk_reserve), self.policy._adaptive_disk_reserve(int(usage.total)))
                    # A pending lease is already in pendingBytes. An allocated
                    # overwrite may still need transient filesystem space.
                    if int(usage.free) - drive["pendingBytes"] - drive["unmaterializedPromiseBytes"] - write_bytes <= reserve:
                        raise SharedQuotaPause("fixed KV tail awaits its selected drive free-space reserve", drive)


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
