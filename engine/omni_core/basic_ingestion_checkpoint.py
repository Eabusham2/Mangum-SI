"""Bind Basic learning cursors to their one actual saved MSS generation.

There are no independent legacy vector/index shards in Basic. Both v3 source
descriptors refer explicitly to the same real MSS manifest containing their
canonical bytes and structure. This module writes no store or model.
"""
from __future__ import annotations

import copy
import hashlib
import json

from .basic_whole_brain_catalog import basic_catalog_data_digest
from .ingestion_schedule_v3 import make_checkpoint_binding_v3, checkpoint_binding_sha256


FORMAT = "omni-basic-ingestion-joint-generation"


def _sha(value):
    return type(value) is str and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _current_source(brain, pointer):
    from .basic_learning import basic_domain_for_brain
    from .basic_native_state import basic_domain_state_record
    domain = basic_domain_for_brain(brain)
    if domain is None or domain.source_id != brain.brain_id or type(pointer) is not dict:
        raise ValueError("Basic ingestion needs its actual brain and unified MSS pointer")
    if not _sha(pointer.get("activeGeneration")) or not _sha(pointer.get("contentSha256")):
        raise ValueError("Basic ingestion has no exact saved state generation")
    generation = brain.state_store._generation(pointer)
    record = generation.get("metadata", {}).get("basicNativeDomain")
    if (generation.get("brainId") != brain.brain_id or type(record) is not dict
            or record.get("format") != "omni-basic-native-domain-state" or record.get("version") != 1
            or record.get("sourceId") != brain.brain_id):
        raise ValueError("Basic ingestion generation omits its actual native domain")
    current = basic_domain_state_record(domain)
    if basic_catalog_data_digest(current) != basic_catalog_data_digest(record):
        raise ValueError("Basic ingestion cursor does not describe the actual saved domain")
    checksum = brain.parameter_checksum()
    if generation.get("metadata", {}).get("parameterChecksum") != checksum:
        raise ValueError("Basic ingestion generation learned-parameter checksum differs")
    return record, checksum


def _v3_binding(checkpoint, pointer, record, checksum):
    memory = record["memory"]
    vector_rows, aliases = memory["neuronVectorRows"], memory["assemblyAliases"]
    if any(type(count) is not int or count < 0 for count in (vector_rows, aliases)):
        raise ValueError("Basic ingestion memory row/index extent is invalid")
    # These name the actual common backing manifest, not invented separate
    # vector/index files or a mutable local cache generation.
    vector = {"generationId": pointer["activeGeneration"], "contentSha256": pointer["contentSha256"], "recordCount": vector_rows}
    index = {"generationId": pointer["activeGeneration"], "contentSha256": pointer["contentSha256"],
        "recordCount": aliases, "highWaterSequence": aliases}
    cursor = {"committedRecords": checkpoint["committedRecords"], "recordPrefixSha256": checkpoint["recordPrefixSha256"]}
    if checkpoint.get("activeRecordWindowSha256"):
        cursor["activeRecordWindowSha256"] = checkpoint["activeRecordWindowSha256"]
    coverage = {key: checkpoint[key] for key in ("visitedRecords", "processedRecords", "rejectedRecords", "processedBytes")}
    coverage.update(expectedRecords=checkpoint.get("expectedRecords"), sourceStreamExhausted=False,
        sourceContentReverifiedSha256=None)
    return make_checkpoint_binding_v3(schedule=checkpoint["learningSchedule"],
        schedule_sha256_value=checkpoint["learningScheduleSha256"], neural_state_sha256=checksum,
        checkpoint_sequence=checkpoint["commitSequence"], cursor=cursor, coverage=coverage,
        vector_generation=vector, index_generation=index)


def _legacy_cursor_binding(pointer, checksum, replay, workspace):
    # Keep the existing v1 cursor schema, explicitly labelling the unified
    # backing. "substrateContentSha256" identifies the REAL common manifest
    # containing that substrate; it is not a fabricated legacy shard hash.
    return {"format": "omni-ingestion-generation-binding", "formatVersion": 1,
        "representation": "basic-native-unified-mss",
        "mutableStateActiveGeneration": pointer["activeGeneration"], "mutableStateContentSha256": pointer["contentSha256"],
        "substrateContentSha256": pointer["contentSha256"],
        "replayCount": replay["count"], "replayHighWaterId": replay["highWaterId"], "replayContentSha256": replay["contentSha256"],
        "workspacePageCount": workspace["count"], "workspacePageHighWaterId": workspace["highWaterId"],
        "workspacePageContentSha256": workspace["contentSha256"], "workspacePagesLearningReadable": False,
        "neuralStateChecksum": checksum}


def _workspace(brain):
    if brain._fresh_attention_paged_clear_pending:
        from .offload import PagedWorkingMemory
        return PagedWorkingMemory.empty_checkpoint()
    return brain.paged_working_memory.checkpoint()


def _joint(brain, pointer, record, checksum, replay, workspace):
    return {"format": FORMAT, "version": 1, "brainId": brain.brain_id, "state": dict(pointer),
        "domainSha256": basic_catalog_data_digest(record), "parameterChecksum": checksum,
        "replay": dict(replay), "workspace": dict(workspace),
        "sources": {key: {"commitSequence": value["commitSequence"], "cursorSha256": basic_catalog_data_digest(value)}
            for key, value in brain.ingestion_checkpoints.items()}}


def bind_basic_ingestion(brain, pointer):
    if not brain.ingestion_checkpoints:
        brain.ingestion_joint_generation = None
        return
    record, checksum = _current_source(brain, pointer)
    replay, workspace = brain.replay.checkpoint(), _workspace(brain)
    for checkpoint in brain.ingestion_checkpoints.values():
        if checkpoint.get("neuralStateChecksum") != checksum:
            raise ValueError("Basic learning cursor is ahead of or behind the saved learned state")
        if checkpoint.get("formatVersion") == 3:
            binding = _v3_binding(checkpoint, pointer, record, checksum)
            checkpoint["pagedCheckpointBinding"] = binding
            checkpoint["pagedCheckpointBindingSha256"] = checkpoint_binding_sha256(binding)
        else:
            binding = _legacy_cursor_binding(pointer, checksum, replay, workspace)
            checkpoint["committedGeneration"] = binding
            checkpoint["committedGenerationSha256"] = _json_sha(binding)
    brain.ingestion_joint_generation = _joint(brain, pointer, record, checksum, replay, workspace)


def validate_saved_basic_ingestion(brain, metadata, pointer):
    """Observe actual restored state; parsed cursor DATA alone cannot resume."""
    from .brain import AdaptiveBrain
    # Reuse the full existing parser/source/schedule/coverage validation, not
    # a weaker Basic-only interpretation of records or exact-byte windows.
    cursors = AdaptiveBrain._validated_ingestion_checkpoints(metadata.get("ingestion_checkpoints"))
    if (metadata.get("brain_id") != brain.brain_id or metadata.get("mutable_state") != pointer
            or basic_catalog_data_digest(cursors) != basic_catalog_data_digest(brain.ingestion_checkpoints)):
        raise ValueError("Basic resume changed its actual root/cursor identity")
    if not cursors:
        if metadata.get("ingestion_joint_generation") is not None:
            raise ValueError("Basic joint generation has no active learning cursor")
        return None
    record, checksum = _current_source(brain, pointer)
    if basic_catalog_data_digest(metadata.get("basicNativeDomain")) != basic_catalog_data_digest(record):
        raise ValueError("Basic learning source differs between root metadata and MSS")
    replay, workspace = brain.replay.checkpoint(), _workspace(brain)
    expected = _joint(brain, pointer, record, checksum, replay, workspace)
    actual = metadata.get("ingestion_joint_generation")
    if basic_catalog_data_digest(actual) != basic_catalog_data_digest(expected):
        raise ValueError("Basic saved learning cursor/history differs from its unified generation")
    for checkpoint in cursors.values():
        if checkpoint.get("neuralStateChecksum") != checksum:
            raise ValueError("Basic resume learned state differs from its committed cursor")
        if checkpoint.get("formatVersion") == 3:
            binding = _v3_binding(checkpoint, pointer, record, checksum)
            if (basic_catalog_data_digest(binding) != basic_catalog_data_digest(checkpoint["pagedCheckpointBinding"])
                    or checkpoint_binding_sha256(binding) != checkpoint["pagedCheckpointBindingSha256"]):
                raise ValueError("Basic v3 cursor does not match the actual shared MSS source")
        else:
            binding = _legacy_cursor_binding(pointer, checksum, replay, workspace)
            if binding != checkpoint.get("committedGeneration") or _json_sha(binding) != checkpoint.get("committedGenerationSha256"):
                raise ValueError("Basic cursor does not match its actual saved state/history")
    return copy.deepcopy(actual)


def validate_current_basic_ingestion(brain):
    """Resume observes brain.json's committed selection, not an in-RAM claim."""
    from .whole_brain_catalog import InspectionScratch, read_owned_json
    with InspectionScratch(brain.resource_policy.reserve_ram) as scratch:
        metadata, _sha256 = read_owned_json(brain.engine_path, "brain.json", admit=scratch.admit)
        return validate_saved_basic_ingestion(brain, metadata, dict(brain.mutable_state_manifest))


__all__ = ["bind_basic_ingestion", "validate_saved_basic_ingestion", "validate_current_basic_ingestion", "FORMAT"]
