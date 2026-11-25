"""Exact referenced original-execution proofs; never an origin-directory walk."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from .ultra_host_activity_state import canonical
from .ultra_identity_rebind import validate_rebind, _id
from .ultra_state_store import _json, _regular, _safe_ancestors

FIELD = "ultra_execution_identity_provenance"
FORMAT = "omni-ultra-execution-identity-provenance"
PROOF_FORMAT = "omni-ultra-original-execution-identity"
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_CHECKPOINT = re.compile(r"[a-f0-9]{32}\Z")
_FIELDS = {"path", "sha256", "sourceBrainId", "checkpointId", "manifestSha256", "diagnosticManifestSha256"}


def _sha(value): return type(value) is str and _SHA.fullmatch(value) is not None
def _digest(value): return hashlib.sha256(canonical(value)).hexdigest()


def proof_reference(proof):
    if (type(proof) is not dict or set(proof) != {"format", "version", "sourceBrainId", "checkpointId",
            "manifestSha256", "manifest", "diagnosticManifestSha256", "diagnosticManifest"}
            or proof["format"] != PROOF_FORMAT or type(proof["version"]) is not int or proof["version"] != 1
            or type(proof["checkpointId"]) is not str or _CHECKPOINT.fullmatch(proof["checkpointId"]) is None
            or not _sha(proof["manifestSha256"]) or not _sha(proof["diagnosticManifestSha256"])):
        raise ValueError("Ultra original execution proof has another closed schema")
    _id(proof["sourceBrainId"])
    from .ultra_execution_checkpoint import validate_ultra_manifest
    validate_ultra_manifest(proof["manifest"])
    manifest = proof["manifest"]
    diagnostic = proof["diagnosticManifest"]
    if (manifest["brainId"] != proof["sourceBrainId"] or manifest["checkpointId"] != proof["checkpointId"]
            or _digest(manifest) != proof["manifestSha256"] or _digest(diagnostic) != proof["diagnosticManifestSha256"]
            or type(diagnostic) is not dict or diagnostic.get("format") != "omni-ultra-core-delta-resume"
            or diagnostic.get("version") != 1 or diagnostic.get("bindingId") != manifest["bindingId"]
            or manifest["journal"]["manifestSha256"] != proof["diagnosticManifestSha256"]):
        raise ValueError("Ultra original execution proof changed its source manifest or diagnostic binding")
    sha = _digest(proof)
    return {"path": "origin/ultra-runtime-identities/" + sha + ".json", "sha256": sha,
        **{name: proof[name] for name in ("sourceBrainId", "checkpointId", "manifestSha256", "diagnosticManifestSha256")}}


def validate_provenance(metadata):
    value = metadata.get(FIELD)
    if value is None: return None
    lineage = validate_rebind(metadata.get("runtimeIdentityRebind"), brain_id=metadata["brain_id"])
    if (type(value) is not dict or set(value) != {"format", "version", "proofs"}
            or value["format"] != FORMAT or type(value["version"]) is not int or value["version"] != 1
            or type(value["proofs"]) is not list or not value["proofs"] or lineage is None):
        raise ValueError("Ultra execution identity provenance needs its exact runtime lineage")
    origins = {record["sourceBrainId"] for record in lineage["records"]}
    paths = set()
    for record in value["proofs"]:
        if (type(record) is not dict or set(record) != _FIELDS or not _sha(record["sha256"])
                or record["path"] != "origin/ultra-runtime-identities/" + record["sha256"] + ".json"
                or record["path"] in paths or record["sourceBrainId"] not in origins
                or type(record["checkpointId"]) is not str or _CHECKPOINT.fullmatch(record["checkpointId"]) is None
                or not _sha(record["manifestSha256"]) or not _sha(record["diagnosticManifestSha256"])):
            raise ValueError("Ultra execution provenance includes an unbound or repeated proof")
        paths.add(record["path"])
    return value


def append_proof(metadata, reference):
    prior = validate_provenance(metadata)
    proofs = [] if prior is None else list(prior["proofs"])
    if reference not in proofs: proofs.append(reference)
    result = {"format": FORMAT, "version": 1, "proofs": proofs}
    validate_provenance(dict(metadata, **{FIELD: result}))
    return result


class IdentityProofBoundary:
    """Admitted file identities remain checked through the caller's final CAS."""
    def __init__(self, engine, metadata, *, resources, retain=None):
        self.engine, self.metadata, self.resources = Path(engine), metadata, resources
        self.retain = retain
        self.files, self._lease, self._active = [], None, False

    @staticmethod
    def _identity(path):
        _safe_ancestors(path.parent)
        value = path.lstat(); _regular(value)
        return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns

    def __enter__(self):
        if self._active: raise RuntimeError("Ultra provenance boundary cannot be reentered")
        provenance = validate_provenance(self.metadata)
        records = [] if provenance is None else provenance["proofs"]
        self._lease = self.resources.reserve_ram(65536 + len(records) * 2048, "Ultra exact execution-provenance identities")
        try:
            for record in records:
                path = self.engine / record["path"]; before = self._identity(path)
                with self.resources.reserve_ram(before[2] * 40 + 65536, "Ultra original execution proof metadata"):
                    raw = path.read_bytes()
                    if hashlib.sha256(raw).hexdigest() != record["sha256"] or proof_reference(_json(raw, 128)) != record:
                        raise ValueError("Ultra original execution provenance differs from its referenced byte seal")
                if self._identity(path) != before: raise ValueError("Ultra original execution proof changed during verification")
                self.files.append((path, before))
            self._active = True
            self.validate()
            return self
        except BaseException:
            try: self.close()
            except BaseException as error:
                if self.retain is not None: self.retain(self, "close")
                error.retirement_owner = self
                raise
            raise

    def validate(self):
        if not self._active: raise RuntimeError("Ultra original execution proof boundary has expired")
        for path, identity in self.files:
            if self._identity(path) != identity: raise ValueError("Ultra original execution proof changed before parent publication")
        return True

    def close(self):
        self._active = False
        if self._lease is not None: self._lease.release(); self._lease = None
        self.files.clear()

    def __exit__(self, *_args):
        try: self.close()
        except BaseException as error:
            if self.retain is not None: self.retain(self, "close")
            error.retirement_owner = self
            raise


__all__ = ["FIELD", "proof_reference", "validate_provenance", "append_proof", "IdentityProofBoundary"]
