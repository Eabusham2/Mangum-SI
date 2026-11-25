"""Receipt for an actual complete native commit, never legacy packed aliases."""
from __future__ import annotations

import hashlib
import re

from .ultra_complete_state import (UltraCompleteState, validate_parent,
    component_pointer, NEURAL_COMPONENT, MEMORY_COMPONENT)
from .whole_brain_catalog import read_owned_json
from .ultra_whole_brain_catalog import _Scratch


class UltraCheckpointAcknowledgementError(RuntimeError):
    def __init__(self, error, *, receipt=None):
        self.committed, self.operation_error, self.receipt = True, error, receipt
        self.retirement_owner = getattr(error, "retirement_owner", None)
        super().__init__("native complete parent was committed; checkpoint acknowledgement needs retryable cleanup/verification")


def committed_checkpoint_receipt(brain, operation_id, created_at):
    from .ultra_connected_complete import UltraConnectedCompleteState
    owner = brain.__dict__.get("_ultra_complete_state_owner")
    if type(owner) not in (UltraCompleteState, UltraConnectedCompleteState) or owner.brain is not brain or owner.last_receipt is None:
        raise RuntimeError("native checkpoint lacks its actual complete commit owner")
    if owner.last_receipt.get("committed") is not True:
        raise RuntimeError("native checkpoint has no actual complete commit acknowledgement")
    result = None
    try:
        with _Scratch(owner.resources, owner._retain) as scratch:
            metadata, metadata_sha = read_owned_json(brain.engine_path, "brain.json", admit=scratch.admit)
            parent, _body = validate_parent(metadata, brain.brain_id)
            receipt = owner.last_receipt
            if (receipt.get("pointer") != metadata["ultra_state"]
                    or receipt.get("format") != "omni-ultra-complete-brain-state-receipt"
                    or type(receipt.get("version")) is not int
                    or receipt["version"] != (2 if type(owner) is UltraConnectedCompleteState else 1)
                    or not re.fullmatch(r"[a-f0-9]{64}", str(receipt.get("parameterChecksum", "")))):
                raise RuntimeError("native checkpoint differs from its complete commit receipt")
            neural = component_pointer(metadata.get("mutable_state"), NEURAL_COMPONENT)
            memory = component_pointer((metadata.get("substrate") or {}).get("persistence"), MEMORY_COMPONENT)
            if type(owner) is UltraConnectedCompleteState:
                from .ultra_connected_complete_header import FIELD, validate_connected_complete_header
                validate_connected_complete_header(metadata.get(FIELD), metadata=metadata)
            if parent.owner_scope != "brain-ultra-complete:" + hashlib.sha256(brain.brain_id.encode()).hexdigest():
                raise RuntimeError("native checkpoint parent belongs to another brain")
            result = {"format": "omni-neural-checkpoint", "formatVersion": 2, "brainId": brain.brain_id,
                "operationId": operation_id, "committed": True, "createdAt": created_at,
                "parameterChecksum": receipt["parameterChecksum"], "metadataSha256": metadata_sha,
                "nativeState": {"format": "omni-ultra-neural-checkpoint-binding", "version": 1,
                    "completeParent": {"format": metadata["ultra_state"]["format"], "version": 1,
                        "pointer": parent.record(), "metadataSha256": metadata["ultra_state"]["metadataSha256"]},
                    "neural": neural.record(), "memory": memory.record()},
                "reusedCommittedParent": receipt.get("reusedCommittedParent") is True,
                "newGenerationCreated": receipt.get("reusedCommittedParent") is not True, "snapshotCreated": False}
        return result
    except BaseException as error:
        # The save already crossed its global CAS. A metadata/RCC cleanup
        # fault must not relabel that parent as an uncommitted operation.
        raise UltraCheckpointAcknowledgementError(error, receipt=result) from error
