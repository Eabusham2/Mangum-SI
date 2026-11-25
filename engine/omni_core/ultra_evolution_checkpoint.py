"""Exact CompleteState custody and file receipts for native evolution.

Selected Store2 generations, recursive current/original components, runtime
proofs and explicitly registered holdouts are preserved. No safetensor pair,
directory scan, CURRENT guess, pickle or unadmitted full weight copy supplies
native authority. Committed copied files remain recovery evidence on close.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct
import threading

from .ultra_private_parent import UltraPrivateParentSource, _open_immutable_parent_source, stage_private_parent_source
from .ultra_parent_rebind import _Stage, _file, _close_stage
from .ultra_host_activity_state import canonical
from .registered_geometry_holdouts import registered_geometry_snapshot_files, load_registered_geometry_holdouts

FORMAT = "omni-ultra-evolution-complete-checkpoint"
VERSION = 1
_KEY = object()


class UltraEvolutionCheckpointError(ValueError): pass


class _HeldHoldouts:
    def __init__(self, engine, resources, metadata):
        self.engine, self.resources, self._lease, self._files = Path(engine), resources, None, ()
        registered = metadata.get("geometry_holdout_registration") is not None
        development_registered = metadata.get("nap_development_registration") is not None
        manifest_size = _file(self.engine / "evaluation" / "geometry-holdouts.json")[0][2] if registered else 0
        if development_registered:
            manifest_size += _file(self.engine / "evaluation" / "nap-development.json")[0][2]
        # Admit complete retained manifest/declaration metadata BEFORE JSON
        # parsing, independent of the sizes of the streamed heldout payloads.
        self._lease = resources.hooks().acquire(131072 + manifest_size * 96,
            "Ultra retained native evolution holdout file custody")
        try:
            declared = registered_geometry_snapshot_files(self.engine) if registered else {}
            self.registration = load_registered_geometry_holdouts(self.engine) if registered else None
            if development_registered:
                from .nap_development import nap_development_snapshot_files
                development_files = nap_development_snapshot_files(self.engine)
                if declared.keys() & development_files.keys():
                    raise UltraEvolutionCheckpointError("Nap development cannot replace protected final evaluation files")
                declared.update(development_files)
            files = []
            for relative, path in declared.items():
                identity, digest = _file(path)
                files.append((relative, path, identity, digest))
            self._files = tuple(files)
            self.validate()
        except BaseException:
            self.close(); raise

    def validate(self):
        if self._lease is None: raise UltraEvolutionCheckpointError("native heldout file custody is closed")
        for _relative, path, identity, digest in self._files:
            if _file(path, expected=digest)[0] != identity:
                raise UltraEvolutionCheckpointError("native registered holdout changed during candidate lifetime")
        return True

    def close(self):
        if self._lease is not None:
            self._lease.release(); self._lease = None


class UltraEvolutionCheckpointSource:
    """One issued immutable selected source plus its exact heldout boundary."""
    def __init__(self, key, source, holdouts, *, transfer=None):
        if key is not _KEY or type(source) is not UltraPrivateParentSource:
            raise UltraEvolutionCheckpointError("native checkpoint custody must be issued by selected CompleteState staging")
        self._key, self.source, self.holdouts, self.transfer = key, source, holdouts, transfer
        self.engine, self.policy = source.engine, source.policy
        self.thread, self.closed = threading.get_ident(), False
        self._identity = (id(source), id(holdouts), id(self.policy), source.metadata_sha256, source.pointer,
            self.engine, source.parent_id, source.region_id)

    @classmethod
    def open(cls, engine, region_id, *, policy):
        source = holdouts = None
        try:
            source = _open_immutable_parent_source(engine, region_id, policy=policy)
            holdouts = _HeldHoldouts(source.engine, source._stage.resources, source.metadata)
            result = cls(_KEY, source, holdouts); result.validate()
            return result
        except BaseException as error:
            _retire_partial(error, (holdouts, source))
            raise

    @classmethod
    def stage(cls, engine, destination_storage, region_id, *, policy):
        """Copy selected files into a fresh private path, never the live tree."""
        copied = transfer = immutable = holdouts = source_holdouts = None
        try:
            copied = stage_private_parent_source(engine, destination_storage, region_id, policy=policy)
            transfer = _Stage(copied.source_engine, copied.engine, policy)
            source_holdouts = _HeldHoldouts(copied.source_engine, copied._stage.resources, copied.metadata)
            # Holdouts are independent explicit user-selected proofs, not
            # implicit learned Store leaves. Preserve those exact files too.
            for relative, path, _identity, digest in source_holdouts._files:
                if (copied.engine / relative).exists():
                    _file(copied.engine / relative, expected=digest)
                else: transfer.copy(path, relative, expected=digest)
            copied.validate(); transfer.validate_sources(); source_holdouts.validate()
            immutable = _open_immutable_parent_source(copied.engine, region_id, policy=policy)
            holdouts = _HeldHoldouts(immutable.engine, immutable._stage.resources, immutable.metadata)
            result = cls(_KEY, immutable, holdouts, transfer=transfer)
            result.validate()
            # Closing the temporary source releases its live-source guards;
            # the separately issued immutable destination remains authority.
            source_holdouts.close(); source_holdouts = None
            copied.close(); copied = None
            return result
        except BaseException as error:
            _retire_partial(error, (holdouts, immutable, transfer, source_holdouts, copied))
            raise

    def require(self):
        if (self._key is not _KEY or self.closed or self.thread != threading.get_ident()
                or type(self.source) is not UltraPrivateParentSource or type(self.holdouts) is not _HeldHoldouts
                or (id(self.source), id(self.holdouts), id(self.policy), self.source.metadata_sha256,
                    self.source.pointer, self.engine, self.source.parent_id, self.source.region_id) != self._identity
                or self.source.source_engine != self.source.engine):
            raise UltraEvolutionCheckpointError("native checkpoint source is closed or lost its exact immutable custody")
        self.source._require()

    def validate(self):
        self.require()
        self.source.validate(); self.holdouts.validate()
        return True

    def files(self):
        self.validate()
        seen = set()
        for relative, path, size, digest in self.source.snapshot_files():
            if relative in seen: raise UltraEvolutionCheckpointError("native selected checkpoint contains duplicate file addresses")
            seen.add(relative); yield relative, path, size, digest
        for relative, path, identity, digest in self.holdouts._files:
            if relative in seen:
                # A future catalog may explicitly include these same proofs;
                # one physical address is charged/hashed only once.
                if _file(self.engine / relative, expected=digest)[0][2] != identity[2]:
                    raise UltraEvolutionCheckpointError("native heldout/catalog alias has another file")
                continue
            seen.add(relative); yield relative, path, identity[2], digest

    def receipt(self):
        """Framed complete file identity, not a pretend learned L2 magnitude."""
        self.require()
        def count(source): return len(source._stage.sources) + sum(count(child) for child in source._nested_copies)
        maximum = count(self.source) + len(self.holdouts._files)
        size = 131072 + maximum * 8192
        lease = self.source._stage.resources.hooks().acquire(size, "Ultra exact evolution checkpoint file inventory")
        try:
            files = sorted(self.files(), key=lambda value: value[0])
            if len(files) > maximum: raise UltraEvolutionCheckpointError("native selected file inventory changed during admission")
            checksum, byte_count = hashlib.sha256(), 0
            for relative, _path, amount, digest in files:
                encoded = relative.encode("utf-8")
                checksum.update(struct.pack("<QQ", len(encoded), amount)); checksum.update(encoded); checksum.update(bytes.fromhex(digest))
                byte_count += amount
            value = {"format": FORMAT, "version": VERSION, "brainId": self.source.parent_id,
                "metadataSha256": self.source.metadata_sha256, "completeParent": self.source.metadata["ultra_state"],
                "filesSha256": checksum.hexdigest(), "fileCount": len(files), "physicalCheckpointBytes": byte_count,
                "holdoutBenchmarkSha256": None if self.holdouts.registration is None else self.holdouts.registration["benchmarkSha256"]}
            value["sha256"] = hashlib.sha256(canonical(value)).hexdigest()
            self.validate()
            return value
        finally: lease.release()

    def close(self):
        if self.closed: return
        self.require()
        try:
            self.holdouts.close()
            if self.transfer is not None:
                _close_stage(self.transfer); self.transfer = None
            self.source.close(); self.closed = True
        except BaseException as error:
            error.retirement_owner = self
            raise


class _PartialRetirement:
    def __init__(self, values): self.values = list(value for value in values if value is not None)
    def close(self):
        try:
            while self.values:
                value = self.values[0]
                value.close(); self.values.pop(0)
        except BaseException as error:
            error.retirement_owner = self
            raise


def _retire_partial(error, values):
    retirement = _PartialRetirement(values)
    try: retirement.close()
    except BaseException as cleanup:
        error.retirement_owner = retirement
        error.cleanup_error = cleanup


def validate_checkpoint_receipt(value):
    fields = {"format", "version", "brainId", "metadataSha256", "completeParent", "filesSha256", "fileCount",
        "physicalCheckpointBytes", "holdoutBenchmarkSha256", "sha256"}
    if (type(value) is not dict or set(value) != fields or value["format"] != FORMAT
            or type(value["version"]) is not int or value["version"] != VERSION
            or type(value["brainId"]) is not str or not value["brainId"]):
        raise UltraEvolutionCheckpointError("native evolution checkpoint receipt has another schema")
    for field in ("fileCount", "physicalCheckpointBytes"):
        if type(value[field]) is not int or not 0 <= value[field] <= (1 << 53) - 1:
            raise UltraEvolutionCheckpointError("native checkpoint file census is not an exact bounded integer")
    for field in ("metadataSha256", "filesSha256", "sha256", "holdoutBenchmarkSha256"):
        part = value[field]
        if field == "holdoutBenchmarkSha256" and part is None: continue
        if type(part) is not str or len(part) != 64 or any(char not in "0123456789abcdef" for char in part):
            raise UltraEvolutionCheckpointError("native evolution checkpoint receipt has an invalid checksum")
    from .ultra_state_store import StatePointer
    parent = value["completeParent"]
    if (type(parent) is not dict or set(parent) != {"format", "version", "pointer", "metadataSha256"}
            or parent["format"] != "omni-ultra-complete-brain-state" or type(parent["version"]) is not int
            or parent["version"] != 1 or type(parent["metadataSha256"]) is not str
            or len(parent["metadataSha256"]) != 64 or any(char not in "0123456789abcdef" for char in parent["metadataSha256"])
            or StatePointer.from_record(parent["pointer"]).owner_scope != "brain-ultra-complete:" + hashlib.sha256(value["brainId"].encode()).hexdigest()):
        raise UltraEvolutionCheckpointError("native evolution receipt has another complete-parent owner/header")
    if hashlib.sha256(canonical({key: part for key, part in value.items() if key != "sha256"})).hexdigest() != value["sha256"]:
        raise UltraEvolutionCheckpointError("native evolution checkpoint receipt changed")
    return value


__all__ = ["UltraEvolutionCheckpointError", "UltraEvolutionCheckpointSource", "validate_checkpoint_receipt"]
