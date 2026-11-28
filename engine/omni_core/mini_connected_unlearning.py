"""Same-owner source/context exclusion, not native factor erasure."""

from .mini_connected_application import _ATTENTION, _SOURCE_FENCE
from .mini_connected_application_state import verify_mini_connected_source_exclusions
from .mini_connected_fresh_attention import start_mini_connected_fresh_attention
from .mini_connected_learning import _mounted_graph
from .mini_connected_sources import _check
from .unlearning_fence import _sha, canonical_sha256, marker_for, read_source_fence
from .unlearning_ledger import apply_redactions, assert_native_selections_applied, record_learning_exclusions
from .unlearning_private import require_private_source_cleanup
from .unlearning_replay import validate_replay_cutoff
from .unlearning_sources import _owner


def apply_mini_connected_source_cleanup(worker, brain, params, *, cancelled):
    """Publish the actual selection, context reset and private fence in one Root."""
    brain_id, request_id = _owner(brain, params, {"brainId", "requestId", "fenceSha256"})
    mount, _ = _mounted_graph(brain)
    if worker is not mount.request.worker or brain_id.startswith("sidechat-"):
        raise ValueError("Connected Mini forgetting needs the original managed owner, not a temporary fork")
    payer = brain.resource_policy
    fence = read_source_fence(brain_id, policy=payer, expected_file_sha256=_sha(params["fenceSha256"]))
    if fence is None:
        raise ValueError("Connected Mini forgetting has no installation-owned source fence")
    marker = marker_for(fence)
    if require_private_source_cleanup(brain, marker) != fence:
        raise ValueError("Connected Mini forgetting lost its original private apply selection")
    mount.require_checkpoint_authority(worker, brain, request_id, _source_cleanup=marker)
    root = mount.checkpoint.selected_root
    before = brain.parameter_checksum()
    cutoff = fence["cutoffs"].get("nativeReplay")
    physical = len(brain.replay)
    if cutoff is None and physical:
        raise ValueError("Connected Mini old replay needs its exact physical source cutoff")
    if cutoff is not None:
        validate_replay_cutoff(brain.replay, cutoff)
    changed = suppressed = removed = 0

    def receipt(boundary):
        after = brain.parameter_checksum()
        if (before != after or len(brain.replay) != physical or boundary["parameterChecksum"] != after
                or boundary["operationId"] != request_id or brain.current_context.get("tokenCount") != 0
                or brain.current_context.get("freshAttentionEpoch") != boundary["epoch"]):
            raise RuntimeError("Connected Mini source-only cleanup changed learned state or lost its canonical attention boundary")
        return {"format": "omni-native-unlearning-source-cleanup", "version": 1, "brainId": brain_id, "requestId": request_id,
                **marker, "committed": True, "parameterChecksumBefore": before, "parameterChecksumAfter": after,
                "redactedRecords": changed, "suppressedRecords": suppressed, "pendingLearningRemoved": removed,
                "oldReplayIneligible": cutoff["count"] if cutoff else 0, "physicalReplayRowsPreserved": physical,
                "unknownReplayState": fence["unknownReplayState"], "freshAttentionEpoch": boundary["epoch"],
                "contextTokensAfter": 0, "selectedRootSha256": mount.root_sha256, "scope": "native-source-exclusion-and-attention",
                "factorErasureProven": False, "persistentCopiesDeleted": False}

    if root.get(_SOURCE_FENCE) == marker and brain.unlearningSourceFence == marker:
        boundary = root.get(_ATTENTION)
        if boundary is None or boundary.get("operationId") != request_id:
            raise ValueError("Connected Mini source exclusion retry is not its original attention checkpoint")
        verify_mini_connected_source_exclusions(brain.engine_path, root, fence["selected"], policy=payer)
        assert_native_selections_applied(brain.conversation, fence["selected"])
        return receipt(boundary)
    if fence["state"] != "committing" or fence["nativeClean"] or root.get(_SOURCE_FENCE) != brain.unlearningSourceFence:
        raise ValueError("Connected Mini source cleanup cannot overwrite or recover an unrelated native Root")

    selected = fence["selected"]
    native = [row for row in selected if row["store"].startswith("native-")]
    heading = fence["cutoffs"].get("nativeConversation")
    ledger = brain.conversation
    head = ledger.summary()
    if heading is None or (heading["headSequence"], heading["headSha256"]) != (head["headSequence"], head["headSha256"]):
        raise ValueError("Connected Mini original native conversation changed after the exact reviewed source census")
    consent = fence["chatConsent"]
    if consent == "accepted":
        if any(row["store"] == "native-message" and not row.get("eligibilityOnly") for row in native) and "suffixStartSequence" not in heading:
            raise ValueError("Connected Mini chat cleanup needs the actual consented native suffix")
        for row in native:
            if "replacementSha256" in row or row.get("eligibilityOnly"):
                continue
            old = ledger.connection.execute("SELECT retained FROM unlearning_learning_exclusions WHERE selection_sha256=?",
                (canonical_sha256(row),)).fetchone()
            if old != (1,):
                raise ValueError("Connected Mini source cleanup lacks the original approved replacement hash")
    approved = [row for row in native if "replacementSha256" in row]
    # Existing cumulative exclusions may include older approved redactions.
    # They are idempotent, even when this operation declined physical cleanup.
    payload = sum(int(row[0]) for item in native if (row := ledger.connection.execute(
        "SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?", (item["id"],)).fetchone()) is not None)
    amount = 131072 + 20 * payload + 8192 * len(selected) + 4096 * len(brain.pending_chat_slow_learning)
    _check(cancelled)
    began = False
    try:
        with payer.reserve_ram(amount, "Connected Mini authorized native ledger and queue exclusions"):
            # Register all legally selected sources before any raw text can
            # reenter automatic learning, including retained-chat-only rows.
            if require_private_source_cleanup(brain, marker) != fence or ledger.summary() != head:
                raise ValueError("Connected Mini source cleanup selection changed during admission")
            _check(cancelled)
            began = True
            record_learning_exclusions(ledger, selected, revision=fence["revision"], retained=consent == "declined")
            if approved:
                result = apply_redactions(ledger, approved, revision=fence["revision"], cutoff=heading)
                changed, suppressed = result["redactedRecords"], result["suppressedRecords"]
            assert_native_selections_applied(ledger, selected)
            ids = {row[key] for row in selected for key in ("id", "logicalId")}
            turns = {row["turnId"] for row in selected if "turnId" in row}
            excluded_hashes = {row[0] for row in ledger.connection.execute(
                "SELECT source_text_sha256 FROM unlearning_learning_exclusions WHERE source_text_sha256 IS NOT NULL")}
            app_source_hashes = excluded_hashes | {row["sha256"] for row in selected} | {
                span["textSha256"] for row in selected for span in row.get("spans", ())}

            def excluded(row):
                turn = row.get("turnId")
                if isinstance(turn, str) and row.get("evidenceRole") == "brain" and turn.endswith(":self"):
                    turn = turn[:-5]
                app = row.get("inputProvenance")
                return (turn in turns or row.get("inputSha256") in excluded_hashes
                    or isinstance(app, dict) and any(app.get(key) in app_source_hashes for key in ("recordSha256", "dataSha256"))
                    or any(kind + ":" + str(row.get(key, "")) in ids for kind, key in (("message", "humanMessageId"),
                        ("message", "brainMessageId"), ("trace", "traceId"))))

            pending = brain.pending_chat_slow_learning
            brain.pending_chat_slow_learning = [row for row in pending if not excluded(row)]
            removed = len(pending) - len(brain.pending_chat_slow_learning)
            brain.accepted_chat_inputs = [row for row in brain.accepted_chat_inputs if not excluded(row)]
            brain.completed_chat_turns = [row for row in brain.completed_chat_turns if not excluded(row)]
            # Drop only stale original materializations from the process
            # buffers now that their exact immutable ledger rows are owned.
            # Unrelated rows, retained text, physical replay and parameters
            # are never moved or overwritten by this filter.
            brain.messages = [row for row in brain.messages if ("message:" + str(row.get("id", "")) not in ids
                and row.get("turn_id", row.get("turnId")) not in turns)]
            brain.traces = [row for row in brain.traces if ("trace:" + str(row.get("id", "")) not in ids
                and row.get("turn_id", row.get("turnId")) not in turns)]
            _check(cancelled)
            if require_private_source_cleanup(brain, marker) != fence:
                raise ValueError("Connected Mini private source selection changed before attention publication")
            brain.unlearningSourceFence = marker
            cleared = start_mini_connected_fresh_attention(worker, brain, request_id, mount.root_sha256,
                                                         cancelled, _source_cleanup=marker)
            observed = mount.checkpoint.selected_root
            if (cleared.get("committed") is not True or cleared.get("pagedCleanupPending") is not False
                    or observed.get(_SOURCE_FENCE) != marker or observed.get(_ATTENTION) != cleared.get("boundary")):
                raise RuntimeError("Connected Mini source exclusion did not finish its selected attention checkpoint")
            verify_mini_connected_source_exclusions(brain.engine_path, observed, selected, policy=payer)
            return receipt(observed[_ATTENTION])
    except BaseException:
        if began:
            # Old published bytes are still intact before CAS. A partially
            # edited warm SQLite/attention owner must never serve new work.
            mount.retiring = True
        raise
