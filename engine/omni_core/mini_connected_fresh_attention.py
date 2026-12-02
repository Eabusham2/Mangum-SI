"""Fresh Attention on one actual quiet Connected Mini mount."""
from hashlib import sha256
import json

import torch

from .joint_generation import _fsync_directory
from .mini_connected_application import _ATTENTION, MiniConnectedPublicationUncertain
from .mini_connected_sources import _check
from .mini_native_router import mini_router_owners
from .mini_substrate_checkpoint import encode_mini_memory_topology


def _add(digest, value):
    for part in json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).iterencode(value):
        digest.update(part.encode("ascii"))
    digest.update(b"\0")


def _fingerprints(brain, members, cancelled):
    fast = sha256(b"omni-mini-connected-router-synapses-1\0")
    substrate = sha256(b"omni-mini-connected-substrate-content-1\0")
    for scope, region, memory in members:
        _check(cancelled)
        with memory._operation, memory.pager._lock:
            topology = encode_mini_memory_topology(memory)
            with brain.resource_policy.reserve_ram(65536 + 16 * len(topology), "Connected Mini Fresh Attention topology proof"):
                content = json.loads(topology)
                for field in ("attention", "lastRecallAudit", "lastRecallRounds"):
                    del content[field]
                _add(substrate, [scope, content])
            _add(fast, [scope, int(region.router.synapses.plasticity_events), int(region.router.synapses.decay_cycles)])
            for owner in mini_router_owners(region.router):
                with owner._exclusive(memory.pager), owner._pin(memory.pager) as pin:
                    seal = owner._publication
                    owner._verify_digests(dict(pin.buffers), seal)
                    _add(fast, [owner._name, seal.revision, seal.digests])
    _check(cancelled)
    return {"parameterChecksum": brain.parameter_checksum(), "fastSynapseChecksum": fast.hexdigest(),
            "substrateContentSha256": substrate.hexdigest()}


def _result(brain, boundary, *, idempotent):
    fields = ("parameterChecksum", "fastSynapseChecksum", "substrateContentSha256", "messagesPreserved", "tracesPreserved",
              "synapsesPreserved", "replayEntries")
    return {"format": boundary["format"], "formatVersion": boundary["formatVersion"], "brainId": brain.brain_id,
            "committed": True, "idempotent": bool(idempotent), "boundary": boundary,
            **{field: boundary[field] for field in fields}, "pagedCleanupPending": False, "rawPriorDialogueEligible": False,
            "connectedMiniSelectedRootSha256": brain._mini_connected_mount.root_sha256}


@torch.no_grad()
def start_mini_connected_fresh_attention(worker, brain, operation_id, expected_root_sha256, cancelled, *, _source_cleanup=None):
    from .brain import FRESH_ATTENTION_FORMAT, FRESH_ATTENTION_VERSION, _iso_now
    from .mini_connected_layout import is_mini_connected_digest
    from .mini_connected_merge_afterimages import retire_mini_connected_saved_afterimages
    from .mini_connected_merge_resident import retire_mini_connected_resident_archive
    from .mini_connected_lifecycle_runtime import retire_regional_lifecycles

    mount = brain._mini_connected_mount
    selected = mount.checkpoint.selected_root
    if (not is_mini_connected_digest(expected_root_sha256) or "connectedExecution" in selected
            or brain._validated_chat_turn_id(operation_id) != operation_id):
        raise ValueError("Connected Mini Fresh Attention requires its quiet, exact selected Root and operation")
    mount.require_checkpoint_authority(worker, brain, operation_id, _source_cleanup=_source_cleanup)
    _check(cancelled)
    previous = brain.fresh_attention_boundary
    if selected.get(_ATTENTION) != previous:
        raise ValueError("Connected Mini Fresh Attention lost its actual mounted attention epoch")
    if previous is not None and previous["operationId"] == operation_id:
        return _result(brain, previous, idempotent=True)
    if mount.root_sha256 != expected_root_sha256:
        raise ValueError("Connected Mini Fresh Attention selected a different prior Root")
    cortex = brain._mini_connected_cortex
    regions = cortex._require()
    members = tuple((scope, region, memory) for (scope, memory), region in zip(brain.memory.iter_memories(), regions, strict=True))
    if any(scope != region.identity.region_id for scope, region, _ in members):
        raise ValueError("Connected Mini Fresh Attention needs its original regional memory order")
    prior_epoch = brain._attention_epoch()
    if prior_epoch >= (1 << 53) - 1 or any(memory.attention_epoch >= (1 << 53) - 1 for _, _, memory in members):
        raise ValueError("Connected Mini Fresh Attention epoch exceeds its native bound")
    hashes = _fingerprints(brain, members, cancelled)
    brain.conversation.backfill(brain.messages, brain.traces)
    counts = brain.conversation.counts()
    epoch_counts = brain.conversation.counts(attention_epoch=prior_epoch)
    synapses = sum(len(memory.synapses) for _, _, memory in members)
    replay = len(brain.replay)
    paged = brain.paged_working_memory.count()
    region_audits = [memory._last_recall_audit for _, _, memory in members]
    recall = sum(int(audit.get("activationCount", len(audit.get("activationByAssembly", {}))))
                 for audit in (*region_audits, brain.memory._joint_recall_audit))
    tensors = {"liquidStateUnits": (brain.liquid_state, *(region.liquid_state for region in regions)),
               "routerMembraneUnits": tuple(region.router.population.membrane for region in regions),
               "routerSpikeUnits": tuple(region.router.population.spike_count for region in regions),
               "routerPreTraceUnits": tuple(region.router.synapses.pre_trace for region in regions),
               "routerPostTraceUnits": tuple(region.router.synapses.post_trace for region in regions)}
    cleared = {key: sum(int(torch.count_nonzero(tensor)) for tensor in values) for key, values in tensors.items()}
    cleared.update(recentTokens=len(brain.recent_token_context), currentPromptTokens=int(brain.current_context["tokenCount"]),
        residentWorkingMemory=len(brain.working_memory), pagedWorkingMemory=paged, lifecycleScratch=0, activeFocus=0,
        activatedNeurons=0, recalledAssemblies=0, substrateEligibilityTraces=0, rawHistoryMessages=epoch_counts["messageCount"],
        automaticTraceInfluence=epoch_counts["traceCount"], recallAuditEntries=recall, noveltyStreak=int(brain.novelty_streak),
        legacyRawAttentionOverlay=0)
    _check(cancelled)
    try:
        epoch = prior_epoch + 1
        for _, region, memory in members:
            _check(cancelled)
            memory.release_paged_recall_scratch()
            # The original regional epochs may predate this joined graph.
            retired = memory.clear_attention_activity(max(epoch, memory.attention_epoch + 1))
            for target, source in {"activatedNeurons": "activatedNeurons", "recalledAssemblies": "recalledAssemblies",
                "substrateEligibilityTraces": "eligibilityTraces", "legacyRawAttentionOverlay": "legacyRawActive"}.items():
                cleared[target] += retired[source]
            region.router.reset_activity()
            region.liquid_state.zero_()
        brain.liquid_state.zero_()
        brain.memory._joint_recall_audit = {}
        lifecycle = brain.memory_lifecycle.clear_attention()
        inherited = retire_mini_connected_saved_afterimages(brain.paged_working_memory)
        regional, regional_focus = retire_regional_lifecycles(brain, mount.application_stores, cancelled=cancelled)
        cleared.update(lifecycleScratch=lifecycle["afterimageItems"] + inherited + regional,
            activeFocus=lifecycle["activeFocus"] + regional_focus)
        cleared["residentWorkingMemory"] += retire_mini_connected_resident_archive(brain.paged_working_memory)
        if brain.paged_working_memory.clear() != paged or brain.paged_working_memory.count():
            raise RuntimeError("Connected Mini Fresh Attention did not clear the actual temporary working pages")
        brain.working_memory, brain.workspace_items, brain.novelty_streak = [], [], 0
        brain._clear_recent_dialogue()
        reset = brain._activity_now()
        brain.last_activity_decay = brain.last_idle_cycle_at = brain.last_idle_visible_action_at = reset
        now = _iso_now()
        brain.current_context = {"tokenCount": 0, "tokenHash": "", "recentTokenCount": 0,
            "recentTokenHash": brain._token_sequence_hash([]), "sensorySlots": 0, "updatedAt": now, "freshAttentionEpoch": epoch}
        boundary = brain._validated_fresh_attention_boundary({"format": FRESH_ATTENTION_FORMAT, "formatVersion": FRESH_ATTENTION_VERSION,
            "operationId": operation_id, "epoch": epoch, "createdAt": now,
            "messagesPreserved": counts["messageCount"], "tracesPreserved": counts["traceCount"],
            "synapsesPreserved": synapses, "replayEntries": replay, "cleared": cleared, **hashes})
        if (_fingerprints(brain, members, cancelled) != hashes or brain.conversation.counts() != counts or len(brain.replay) != replay
                or sum(len(memory.synapses) for _, _, memory in members) != synapses):
            raise RuntimeError("Connected Mini Fresh Attention changed learned state, history, or replay")
        brain.fresh_attention_boundary = boundary
        _check(cancelled)
        mount.commit_fresh_attention(worker, brain, boundary, cancelled=cancelled, _source_cleanup=_source_cleanup)
        if mount.checkpoint.selected_root.get(_ATTENTION) != boundary:
            raise MiniConnectedPublicationUncertain("Connected Mini Fresh Attention could not confirm the exact committed boundary")
        if hasattr(brain, "_mini_connected_working_origin_ids"):
            del brain._mini_connected_working_origin_ids
        _fsync_directory(brain.engine_path)
    except BaseException:
        # The old selected Root remains authoritative on precommit failure.
        # Never serve a half-cleared warm owner after any ambiguous outcome.
        mount.retiring = True
        raise
    return _result(brain, boundary, idempotent=False)
