from hashlib import sha256

import pytest

from tests.engine.test_mini_connected_file_media import _load_no_spill
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import RpcFault, Worker


def test_connected_teach_retains_literal_context_and_learning_in_one_cold_receipt(selected_minis):
    storage, policy, _, _, before = selected_minis
    root = storage / "engine" / "brain.json"
    fact, request = " é ", "one-explicit-fact"
    worker = Worker()
    try:
        brain = _load_no_spill(worker, storage, policy, before[root])
        weights = brain.parameter_checksum()
        revisions = tuple(region.decoder.language_head.owner.revision for region in brain.decoder.regions)
        original = list(brain.recent_token_context)
        message_count = brain.conversation.summary()["messageCount"]
        with pytest.raises(RpcFault) as refused:
            rpc(worker, storage, "teach_fact", text="x" * 501, requestId=request)
        assert refused.value.data["reason"] == "too-long"
        assert sha256(root.read_bytes()).hexdigest() == before[root]
        assert brain.parameter_checksum() == weights and brain.recent_token_context == original

        result = rpc(worker, storage, "teach_fact", text=fact, requestId=request)
        receipt = result["teachFactReceipt"]
        assert receipt["format"] == "omni-teach-fact-receipt" and receipt["committed"] is True
        assert receipt["characters"] == 3 and receipt["tokenCount"] == 6
        assert receipt["context"] == {"beforeTokens": len(original), "afterTokens": len(original) + 6,
                                      "capacityTokens": brain.config.max_seq_len}
        assert receipt["learning"] == {"policy": "experience", "parameterSteps": 1}
        recent = [*original, brain.tokenizer.human_id, *(brain.tokenizer.byte_offset + byte for byte in b" \xc3\xa9 "),
                  brain.tokenizer.eos_id]
        assert brain.recent_token_context == recent
        assert brain.conversation.summary()["messageCount"] == message_count
        assert tuple(region.decoder.language_head.owner.revision for region in brain.decoder.regions) == tuple(
            revision + 1 for revision in revisions)
        learned, selected = brain.parameter_checksum(), sha256(root.read_bytes()).hexdigest()
        assert selected != before[root] and result["selectedRootSha256"] == selected and learned != weights

        rpc(worker, storage, "unload")
        brain = _load_no_spill(worker, storage, policy, selected)
        assert brain.recent_token_context == recent and brain.parameter_checksum() == learned
        retry = rpc(worker, storage, "teach_fact", text=fact, requestId=request)
        assert retry["teachFactReceipt"] == receipt and retry["selectedRootSha256"] == selected
        with pytest.raises(RpcFault, match="different fact"):
            rpc(worker, storage, "teach_fact", text="new fact", requestId=request)
        assert sha256(root.read_bytes()).hexdigest() == selected and brain.parameter_checksum() == learned
        assert all(sha256(path.read_bytes()).hexdigest() == digest for path, digest in before.items() if path != root)
    finally:
        worker.shutdown({}, None)
