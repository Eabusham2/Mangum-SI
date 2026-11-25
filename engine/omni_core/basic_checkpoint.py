"""Checkpoint acknowledgement for the actual saved Basic MSS, not native16."""
from __future__ import annotations

import re


def basic_checkpoint_binding(metadata, generation):
    from .basic_whole_brain_catalog import basic_catalog_data_digest
    return {"format": "omni-basic-neural-checkpoint-binding", "version": 1,
        "stateGeneration": metadata["mutable_state"]["activeGeneration"],
        "generationManifestSha256": metadata["mutable_state"]["generationManifestSha256"],
        "domainSha256": basic_catalog_data_digest(metadata["basicNativeDomain"]),
        "birthSha256": basic_catalog_data_digest(metadata["basicBirth"])}


def committed_basic_checkpoint_receipt(brain, operation_id, created_at):
    from .basic_brain_restore import prepare_basic_origin_read
    from .basic_learning import basic_domain_for_brain
    from .basic_native_state import basic_domain_state_record
    domain = basic_domain_for_brain(brain)
    if domain is None or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", operation_id):
        raise TypeError("Basic checkpoint requires the actual current native domain and operation")
    source = prepare_basic_origin_read(brain, brain.engine_path)
    try:
        if source.record != basic_domain_state_record(domain):
            raise RuntimeError("Basic checkpoint differs from its real current canonical/RNG/activity frontier")
        checksum = brain.parameter_checksum()
        if checksum != source.generation["metadata"].get("parameterChecksum"):
            raise RuntimeError("Basic checkpoint raw canonical checksum differs from its saved MSS")
        source.require()
        return {"format": "omni-neural-checkpoint", "formatVersion": 3,
            "brainId": brain.brain_id, "operationId": operation_id, "committed": True,
            "createdAt": created_at, "parameterChecksum": checksum,
            "metadataSha256": source.handles[0][3],
            "basicState": basic_checkpoint_binding(source.metadata, source.generation),
            "reusedCommittedParent": False, "newGenerationCreated": True, "snapshotCreated": False}
    finally:
        source.close()
