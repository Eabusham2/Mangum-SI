"""Closed provenance for runtime-only Ultra identity commits.

The chain records actual verified source parents. It does not rename learned
owners, historical authors, actions, messages or observations in raw evidence.
Only explicit runtime-bound fields may be rebound by the staging protocol.
"""
from __future__ import annotations

import hashlib
import re

from .ultra_host_activity_state import canonical
from .ultra_state_store import StatePointer


FORMAT = "omni-ultra-runtime-identity-rebind"
VERSION = 1
_FIELDS = {"sourceBrainId", "brainId", "sourceParent", "sourceMetadataSha256", "neural", "memory", "previousSha256"}
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_HASH = re.compile(r"[a-f0-9]{64}\Z")


def _id(value):
    if type(value) is not str or _ID.fullmatch(value) is None:
        raise ValueError("Ultra runtime identity must be a bounded brain identifier")
    return value


def _sha(value): return hashlib.sha256(canonical(value)).hexdigest()


def validate_rebind(value, *, brain_id):
    if value is None: return None
    if (type(value) is not dict or set(value) != {"format", "version", "records", "headSha256"}
            or value["format"] != FORMAT or type(value["version"]) is not int or value["version"] != VERSION
            or type(value["records"]) is not list or not value["records"]):
        raise ValueError("Ultra runtime identity lineage has another closed schema")
    previous, prior_brain = None, None
    from .ultra_complete_state import component_pointer, NEURAL_COMPONENT, MEMORY_COMPONENT
    for record in value["records"]:
        if (type(record) is not dict or set(record) != _FIELDS or record["previousSha256"] != previous
                or record["sourceBrainId"] == record["brainId"]
                or prior_brain is not None and record["sourceBrainId"] != prior_brain
                or type(record["sourceMetadataSha256"]) is not str or _HASH.fullmatch(record["sourceMetadataSha256"]) is None):
            raise ValueError("Ultra runtime lineage does not authenticate its exact source sequence")
        _id(record["sourceBrainId"]); prior_brain = _id(record["brainId"])
        pointer = StatePointer.from_record(record["sourceParent"])
        if pointer.owner_scope != "brain-ultra-complete:" + hashlib.sha256(record["sourceBrainId"].encode()).hexdigest():
            raise ValueError("Ultra runtime lineage source parent has another allocation identity")
        neural, memory = component_pointer(record["neural"], NEURAL_COMPONENT), component_pointer(record["memory"], MEMORY_COMPONENT)
        if neural.revision != memory.revision or neural.revision > pointer.revision:
            raise ValueError("Ultra runtime lineage changes its source learned frontier")
        previous = _sha(record)
    if prior_brain != _id(brain_id) or value["headSha256"] != previous:
        raise ValueError("Ultra runtime lineage does not terminate at this exact runtime owner")
    return value


def append_rebind(metadata, source_parent, new_brain_id):
    source_id = _id(metadata["brain_id"]); _id(new_brain_id)
    prior = validate_rebind(metadata.get("runtimeIdentityRebind"), brain_id=source_id)
    if source_id == new_brain_id: raise ValueError("identity rebind needs a distinct runtime owner")
    record = {"sourceBrainId": source_id, "brainId": new_brain_id, "sourceParent": source_parent.record(),
        "sourceMetadataSha256": _sha(metadata), "neural": metadata["mutable_state"],
        "memory": metadata["substrate"]["persistence"], "previousSha256": None if prior is None else prior["headSha256"]}
    result = {"format": FORMAT, "version": VERSION, "records": ([] if prior is None else list(prior["records"])) + [record],
        "headSha256": _sha(record)}
    return validate_rebind(result, brain_id=new_brain_id)


def validate_child_revision(metadata, *, parent_revision, neural, memory):
    if neural.revision == memory.revision == parent_revision: return
    if metadata.get("ultraMetadataPublication") is not None:
        from .ultra_metadata_publication import validate_metadata_publication
        receipt = validate_metadata_publication(metadata["ultraMetadataPublication"],
            brain_id=metadata["brain_id"], parent_revision=parent_revision)
        source = StatePointer.from_record(receipt["sourceParent"]["pointer"])
        if neural.revision != memory.revision or neural.revision > source.revision:
            raise ValueError("metadata-only Ultra children exceed their exact previous host frontier")
        # The complete loader/file-only source reader must authenticate every
        # prior host and its closed Stop delta before any component adoption.
        return
    lineage = validate_rebind(metadata.get("runtimeIdentityRebind"), brain_id=metadata["brain_id"])
    if lineage is None: raise ValueError("older Ultra children need their exact runtime-only rebind receipt")
    head = lineage["records"][-1]
    original = StatePointer.from_record(head["sourceParent"])
    from .ultra_complete_state import component_pointer, NEURAL_COMPONENT, MEMORY_COMPONENT
    if (parent_revision != original.revision + 1 or neural != component_pointer(head["neural"], NEURAL_COMPONENT)
            or memory != component_pointer(head["memory"], MEMORY_COMPONENT)):
        raise ValueError("Ultra parent/children are not the exact retained runtime-only identity commit")


def origin_in_lineage(metadata, origin_brain_id):
    if origin_brain_id == metadata["brain_id"]: return True
    lineage = validate_rebind(metadata.get("runtimeIdentityRebind"), brain_id=metadata["brain_id"])
    return lineage is not None and any(record["sourceBrainId"] == origin_brain_id for record in lineage["records"])


__all__ = ["append_rebind", "validate_rebind", "validate_child_revision", "origin_in_lineage"]
