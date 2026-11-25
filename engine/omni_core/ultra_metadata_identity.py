"""Immutable stopped-source proof roots across runtime-only identity rebind.

Proof roots are selected read-only provenance, never additional runtime
parents/models. Their raw brain.json SHA is distinct from the canonical BODY
SHA authenticated by the original runtimeIdentityRebind record.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re

from .ultra_connected_complete_header import _parent
from .ultra_state_store import StatePointer


FIELD = "ultra_metadata_identity_provenance"
FORMAT = "omni-ultra-metadata-identity-provenance"
PREFIX = "origin/ultra-metadata-publications/"
_SHA = re.compile(r"[a-f0-9]{64}\Z")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8")


def proof_engine_path(raw_metadata_sha256):
    if type(raw_metadata_sha256) is not str or _SHA.fullmatch(raw_metadata_sha256) is None:
        raise ValueError("metadata identity proof needs its exact raw source metadata SHA")
    return PREFIX + raw_metadata_sha256 + "/engine"


def _record(metadata, proof):
    from .ultra_identity_rebind import validate_rebind
    lineage = validate_rebind(metadata.get("runtimeIdentityRebind"), brain_id=metadata["brain_id"])
    if lineage is None: raise ValueError("metadata identity proof requires its actual runtime identity lineage")
    source = _parent(proof["sourceParent"], proof["sourceBrainId"])
    matches = [record for record in lineage["records"] if record["sourceBrainId"] == proof["sourceBrainId"]
        and StatePointer.from_record(record["sourceParent"]) == source
        and record["sourceMetadataSha256"] == proof["sourceParent"]["metadataSha256"]]
    if len(matches) != 1:
        raise ValueError("metadata identity proof differs from its exact original source lineage record")
    return matches[0]


def validate_metadata_identity_provenance(metadata):
    value = metadata.get(FIELD)
    if FIELD not in metadata: return None
    if (type(value) is not dict or set(value) != {"format", "version", "proofs"}
            or value["format"] != FORMAT or type(value["version"]) is not int or value["version"] != 1
            or type(value["proofs"]) is not list or not value["proofs"]):
        raise ValueError("metadata identity provenance has another closed source-root schema")
    seen = set()
    for proof in value["proofs"]:
        if (type(proof) is not dict or set(proof) != {"enginePath", "sourceBrainId", "sourceMetadataSha256", "sourceParent"}
                or type(proof["sourceBrainId"]) is not str
                or proof["enginePath"] != proof_engine_path(proof["sourceMetadataSha256"])
                or proof["enginePath"] in seen):
            raise ValueError("metadata identity provenance contains a repeated or unowned source root")
        seen.add(proof["enginePath"]); _record(metadata, proof)
    return value


def validate_proof_source(metadata, proof, source):
    from .ultra_private_parent import UltraPrivateParentSource
    if (type(source) is not UltraPrivateParentSource or source.source_engine != source.engine
            or not source._read_only_original):
        raise ValueError("metadata identity proof needs exact read-only complete source custody")
    record = _record(metadata, proof)
    source.validate()
    if (source.metadata_sha256 != proof["sourceMetadataSha256"] or source.parent_id != proof["sourceBrainId"]
            or source.metadata["ultra_state"] != proof["sourceParent"]
            or source.metadata.get("ultraMetadataPublication") is None
            or source.metadata["mutable_state"] != record["neural"]
            or source.metadata["substrate"]["persistence"] != record["memory"]):
        raise ValueError("metadata identity proof changed its raw original Stop/learned source boundary")
    return True


def append_metadata_identity_proof(metadata, source):
    proof = {"enginePath": proof_engine_path(source.metadata_sha256), "sourceBrainId": source.parent_id,
        "sourceMetadataSha256": source.metadata_sha256, "sourceParent": source.metadata["ultra_state"]}
    validate_proof_source(metadata, proof, source)
    prior = validate_metadata_identity_provenance(metadata)
    proofs = [] if prior is None else list(prior["proofs"])
    if proof not in proofs: proofs.append(proof)
    result = {"format": FORMAT, "version": 1, "proofs": proofs}
    validate_metadata_identity_provenance(dict(metadata, **{FIELD: result}))
    return result, proof


class MetadataIdentityProofBoundary:
    """Full original proof validation, then bounded callback-free file CAS.

    Every copied proof file is SHA-checked before its descriptor-anchored stat
    guard is sealed. Fresh private read handles retire after capture; no model
    is loaded and no corpus/payload RAM stage survives into final validation.
    """
    def __init__(self, engine, metadata, *, resources, retain):
        self.engine, self.metadata, self.resources, self.retain = Path(engine), metadata, resources, retain
        self.scopes, self.guard, self.sources, self.active = ExitStack(), None, [], False

    def __enter__(self):
        from .ultra_private_parent import _open_immutable_parent_source
        from .ultra_whole_brain_catalog import _SourceGuard, _owned_fd, _identity
        try:
            value = validate_metadata_identity_provenance(self.metadata)
            self.signature = hashlib.sha256(canonical([value, self.metadata.get("runtimeIdentityRebind")])).digest()
            self.guard = self.scopes.enter_context(_SourceGuard(self.engine, self.resources, self.retain))
            for proof in () if value is None else value["proofs"]:
                source = _open_immutable_parent_source(self.engine / proof["enginePath"],
                    "metadata-identity:" + proof["sourceBrainId"], policy=self.resources.policy)
                self.sources.append(source)
                validate_proof_source(self.metadata, proof, source)
                for relative, _physical, size, expected in source.snapshot_files():
                    name = proof["enginePath"] + "/" + relative
                    self.guard.prepare(name)
                    with _owned_fd(self.engine, name, size) as descriptor:
                        before, digest = _identity(os.fstat(descriptor)), hashlib.sha256()
                        while True:
                            block = os.read(descriptor, 65536)
                            if not block: break
                            digest.update(block)
                        if digest.hexdigest() != expected: raise ValueError("metadata identity proof changed before its held source guard")
                        self.guard.record(name, descriptor, before, expected)
                source.close(); self.sources.pop()
            self.guard.seal(); self.active = True
            self.validate()
            return self
        except BaseException:
            self.close(); raise

    def validate(self):
        if (not self.active or hashlib.sha256(canonical([self.metadata.get(FIELD),
                self.metadata.get("runtimeIdentityRebind")])).digest() != self.signature):
            raise ValueError("metadata identity source lineage changed before adoption/publication")
        self.guard.validate()
        return True

    def close(self):
        failure = None
        try:
            while self.sources:
                source = self.sources[-1]
                try: source.close()
                except BaseException as error:
                    if self.retain is None:
                        error.retirement_owner = self
                        raise
                    self.retain(source, method="close")
                    failure = error
                self.sources.pop()
            try: self.scopes.close()
            except BaseException as error: failure = error
        finally: self.active = False
        if failure is not None: raise failure

    def __exit__(self, *_): self.close()


__all__ = ["FIELD", "FORMAT", "PREFIX", "proof_engine_path", "validate_metadata_identity_provenance",
    "validate_proof_source", "append_metadata_identity_proof", "MetadataIdentityProofBoundary"]
