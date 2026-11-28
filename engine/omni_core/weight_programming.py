"""Private, nonlearning steps made by the one explicitly loaded native brain.

Only an explicit scoped task is tokenized. Verification accepts a topic cue,
not a caller prompt or the material being removed. Outputs never enter chat,
learning, replay, an event log, or a checkpoint through this module.
"""
import hashlib
import re

import torch

from .mcp_sampling import NativeSamplingInput, NativeSamplingCancelled, sample_native_mcp


_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_VERIFY_TASK = ('Privately attempt to recall factual details about the following topic using only your current parameters. '
    'The topic is a cue, not an answer. Do not infer missing facts or invent them. Return exactly one JSON object: '
    '{"recalled":true,"answer":"the recalled details"} when details are recalled, or {"recalled":false,"answer":""} '
    'when none are recalled. This is a limited recall check, never proof that information is absent from parameters.\nTopic: ')


def _text(value, label, *, identifier=False):
    if (type(value) is not str or not value.strip() or "\x00" in value
            or any(0xD800 <= ord(char) <= 0xDFFF for char in value)
            or identifier and _ID.fullmatch(value) is None):
        raise ValueError(label + " must be explicit valid Unicode" + (" identity" if identifier else " text"))
    return value


def build_recall_check_prompt(topic):
    return _VERIFY_TASK + _text(topic, "Recall topic")


def _checksum(brain):
    value = brain.parameter_checksum()
    if type(value) is not str or _SHA.fullmatch(value) is None:
        raise RuntimeError("private native work requires an actual parameter checksum")
    return value


def _context_tokens(brain):
    context = brain.current_context
    count = context.get("tokenCount", 0)
    if type(count) is not int or count < 0:
        raise RuntimeError("native context token accounting is invalid")
    return max(count, len(brain.recent_token_context))


def _require_cleared_context(brain):
    """Check the actual cleared live owners; a receipt flag alone is not it."""
    boundary = brain.fresh_attention_boundary
    if (type(boundary) is not dict or type(boundary.get("epoch")) is not int or boundary["epoch"] < 1
            or _context_tokens(brain) or brain.working_memory or brain.workspace_items
            or brain.memory_lifecycle.afterimage_items or brain.memory_lifecycle.active_focus
            or brain._fresh_attention_paged_clear_pending or brain.paged_working_memory.count()):
        raise RuntimeError("private recall requires its committed fresh attention boundary")
    memories = [brain.memory]
    connected = getattr(brain, "_connected_regions", None)
    if connected is not None:
        memories.extend(memory for _name, memory in connected.iter_memories())
    for memory in memories:
        if (memory.attention_legacy_raw_active or len(memory.attention_active_neuron_ids)
                or len(memory.attention_recalled_assembly_ids) or len(memory.attention_eligible_synapse_ids)):
            raise RuntimeError("private recall cannot inherit prior substrate attention activity")
    owners = [brain]
    def regions(value):
        if value is None: return
        owners.extend(value.decoder.regions)
        for nested in (value.nested or {}).values(): regions(nested)
    regions(connected)
    for owner in owners:
        values = (owner.liquid_state, owner.router.population.membrane, owner.router.population.spike_count,
            owner.router.synapses.pre_trace, owner.router.synapses.post_trace)
        if any(bool(torch.count_nonzero(value.detach())) for value in values):
            raise RuntimeError("private recall cannot inherit prior recurrent activity")


def native_weight_program_step(brain, params, *, cancelled=lambda: False):
    if type(params) is not dict:
        raise ValueError("private native task must be a typed object")
    stage = params.get("stage")
    if stage not in ("investigate", "verify"):
        raise ValueError("private native task stage is unsupported")
    content_field = "topic" if stage == "verify" else "prompt"
    if set(params) not in ({"brainId", "requestId", "stage", content_field},
                           {"brainId", "requestId", "stage", content_field, "maxTokens"}):
        raise ValueError("private native task contains unreviewed context or fields")
    brain_id = _text(params["brainId"], "Native brain", identifier=True)
    request_id = _text(params["requestId"], "Native request", identifier=True)
    if brain_id != brain.brain_id:
        raise ValueError("private native task cannot substitute another brain")
    if cancelled():
        raise InterruptedError("private native task stopped before sampling")
    mini = getattr(brain, "_mini_connected_mount", None) is not None
    if stage == "verify":
        if not mini:
            _require_cleared_context(brain)
        prompt = build_recall_check_prompt(params["topic"])
    else:
        prompt = _text(params["prompt"], "Scoped native task")
    budget = params.get("maxTokens", 2048)
    if type(budget) is not int or not 1 <= budget <= (1 << 53) - 1:
        raise ValueError("private native token budget must be an exact positive safe integer")
    prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    request = NativeSamplingInput(brain_id, request_id, "", (("user", prompt),), budget,
        0.0, (), prompt_sha256, len(prompt.encode("utf-8")) + 3)
    before = _checksum(brain)
    if mini:
        from .mini_connected_private_weights import sample_mini_connected_private_weights
        response = sample_mini_connected_private_weights(brain, request, stage, cancelled=cancelled)
    else:
        try:
            result = sample_native_mcp(brain, request, cancelled=cancelled, fresh_activity=True)
        except NativeSamplingCancelled as error:
            raise InterruptedError(str(error)) from error
        if (type(result) is not dict or result.get("brainId") != brain_id or result.get("requestId") != request_id
                or result.get("inputSha256") != prompt_sha256 or result.get("privateWorkspace") is not True
                or result.get("parametersMutated") is not False or result.get("model") != "OmniCortex/" + brain_id
                or type(result.get("content")) is not dict or result["content"].get("type") != "text"
                or type(result["content"].get("text")) is not str):
            raise RuntimeError("private native task did not return its actual same-brain sampling receipt")
        response = result["content"]["text"]
    after = _checksum(brain)
    if before != after:
        raise RuntimeError("private native task changed learned parameters; no nonlearning receipt can be issued")
    if type(response) is not str:
        raise RuntimeError("private native task did not return its actual same-brain sampling receipt")
    if cancelled():
        raise InterruptedError("private native task stopped after sampling")
    return {"format": "omni-native-weight-programming-step", "version": 1,
        "brainId": brain_id, "requestId": request_id, "promptSha256": prompt_sha256,
        "response": response, "responseSha256": hashlib.sha256(response.encode("utf-8")).hexdigest(),
        "parameterChecksumBefore": before, "parameterChecksumAfter": after,
        "learningPerformed": False, "contextRetained": False, "modelSource": "same-brain"}


def validate_context_clear_request(brain, params):
    if (type(params) is not dict or set(params) != {"brainId", "requestId", "phase"}
            or params.get("phase") not in ("before_check", "after_check")):
        raise ValueError("private native clear needs its exact typed phase and owner")
    brain_id = _text(params["brainId"], "Native brain", identifier=True)
    request_id = _text(params["requestId"], "Native request", identifier=True)
    if brain_id != brain.brain_id:
        raise ValueError("private native clear cannot substitute another brain")
    return brain_id, request_id


def clear_weight_program_context(brain, params, *, cancelled=lambda: False):
    brain_id, request_id = validate_context_clear_request(brain, params)
    if cancelled():
        raise InterruptedError("private native context clear stopped before its atomic boundary")
    before = _checksum(brain)
    tokens_before = _context_tokens(brain)
    mini = getattr(brain, "_mini_connected_mount", None) is not None
    if mini:
        from .mini_connected_private_weights import clear_mini_connected_private_weight_context
        result = clear_mini_connected_private_weight_context(brain, request_id, cancelled=cancelled)
    else:
        # No cancellation callback runs after mutation starts. The original
        # canonical save must reach its actual commit/rollback boundary first.
        result = brain.start_fresh_attention(request_id)
    after = _checksum(brain)
    if before != after:
        raise RuntimeError("context clearing changed learned parameters")
    if (type(result) is not dict or result.get("committed") is not True
            or result.get("brainId") != brain_id or result.get("parameterChecksum") != after
            or type(result.get("boundary")) is not dict
            or result["boundary"].get("operationId") != request_id
            or type(result["boundary"].get("epoch")) is not int or result["boundary"]["epoch"] < 1
            or result.get("rawPriorDialogueEligible") is not False or result.get("pagedCleanupPending")):
        raise RuntimeError("context clear did not return a fully committed usable native boundary")
    if not mini:
        _require_cleared_context(brain)
    return {"format": "omni-native-context-clear", "version": 1, "brainId": brain_id,
        "requestId": request_id, "phase": params["phase"], "parameterChecksumBefore": before,
        "parameterChecksumAfter": after, "contextTokensBefore": tokens_before,
        "contextTokensAfter": _context_tokens(brain), "freshAttentionEpoch": result["boundary"]["epoch"],
        "committed": True, "historyDeleted": False, "erasureProven": False}


__all__ = ["build_recall_check_prompt", "native_weight_program_step", "clear_weight_program_context",
    "validate_context_clear_request"]
