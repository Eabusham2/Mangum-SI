"""Existing experience objectives on the SAME actual Basic packed Step.

This is not a Basic source/operation issuer. The caller must already own the
early whole-operation Step and its original Root rollback. There are no
floating learned parameters, legacy optimizer, per-contact strength/anchors,
process RNG, or late standalone learning fallback here. Full Brain execution
has not qualified this source-only integration.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import basic_tables as T
from .basic_activity import activity_binding, indices_binding, indices_digest
from .basic_learning import (_current_brain_operation, basic_domain_for_brain,
    basic_packed_online_step, require_basic_learning_step)
from .basic_packed_owner import _BasicOutputStorage, _Fence
from .training_randomness import _RANDOM, learning_randn_like


_KEY = object()
_METRICS = ("loss", "language_loss", "idea_loss", "temporal_loss", "workspace_loss", "stability_loss")


class _ObjectiveStorage(_BasicOutputStorage):
    """Real output/RAM custody, not a forecast substituted for escrow."""
    def __init__(self, key, step):
        if key is not _KEY:
            raise TypeError("Basic objective storage has no external issuer")
        require_basic_learning_step(step)
        owner = next(iter(step.owners.values()))
        super().__init__(owner)  # Actual owner retains it BEFORE any quota callback.
        self.policy, self.grant_field = step.policy, "lease"
        T._RAM_OWNERS.add(self)

    def retry_cleanup(self):
        pending = T._RAM_PENDING.get(self)
        if pending is not None:
            source = self.owner._active_source
            if not self.owner._releasing_outputs or source is None or source._operation != "cleanup":
                raise RuntimeError("Basic objective admission retires only in actual owner cleanup")
            pending.close()
        return super().retry_cleanup()

    def output(self, value):
        if type(value) is not torch.Tensor or value.device.type != "cpu" or value.dtype != torch.float32:
            raise ValueError("Basic objective produced foreign/non-F32 activity")
        self.bind(value)
        return value


def basic_objective_output_pending(value):
    """Closed cleanup-only join for the existing Basic output owner."""
    return type(value) is _ObjectiveStorage and value in T._RAM_PENDING


def _scalar(value, name):
    if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.dtype != torch.float32
            or value.numel() != 1 or not bool(torch.isfinite(value))):
        raise RuntimeError("non-finite/foreign Basic experience objective: " + name)
    return float(value.detach().item())


def _workspace_methods(brain,step):
    from .model import GlobalWorkspace
    workspace=brain.decoder.global_workspace;ordered=GlobalWorkspace._ordered_summary
    if step.domain._connected_rng_bank is not None:
        from .connected_regions import _JoinedWorkspace
        from .basic_connected_plan import require_basic_connected_forest
        roots=require_basic_connected_forest(step.domain)
        if(roots["decoder"]is not brain.decoder or type(workspace)is not _JoinedWorkspace
                or step.domain._nodes.get("decoder.global_workspace")is not workspace):
            raise RuntimeError("Basic connected objective lost its actual joined regional workspace")
        ordered=_JoinedWorkspace.summarize
    elif type(workspace)is not GlobalWorkspace:
        raise RuntimeError("Basic objective requires its actual original workspace class")
    return(brain.decoder,workspace,brain.decoder.embedding,ordered,
        GlobalWorkspace._summary_chunk,GlobalWorkspace._attend,GlobalWorkspace._latent_rows)


def _admit_workspace(brain, step, operation, vector, width):
    methods=_workspace_methods(brain,step)
    dimensions = int(brain.config.idea_dim)
    amount = 262144 + 4 * (int(vector.numel()) + dimensions * 128
        + width * (int(brain.config.vocab_size) * 8 + 128))
    if not 0 < amount <= (1 << 53) - 1:
        raise ValueError("Basic experience workspace exceeds exact bounded geometry")
    promise = _ObjectiveStorage(_KEY, step)
    try:
        sources = (vector, brain.liquid_state)
        before = tuple((activity_binding(value), step.activity_digest(value)) for value in sources)
        fence = _Fence(sources)
        fence.enter()
        try:
            step._admitting = True
            try: T._reserve(promise, amount, "Basic original objective workspace")
            finally: step._admitting = False
        finally:
            fence.close()
        operation.require()
        if methods!=_workspace_methods(brain,step):
            raise RuntimeError("Basic objective changed its actual workspace/source methods during admission")
        if tuple((activity_binding(value), step.activity_digest(value)) for value in sources) != before:
            raise RuntimeError("Basic objective activity changed during actual workspace admission")
        if step.working_pager is not brain.working_attention_pager:
            raise RuntimeError("Basic objective lost its actual working-activity pager")
        promise.workspace_source = methods
        return promise
    except BaseException:
        promise.close()  # Actual owner retains unresolved admission for cleanup.
        raise


def _auxiliary_zero(decoded, promise):
    auxiliary = decoded["action_logits"]
    if (type(auxiliary) is not torch.Tensor or auxiliary.device.type != "cpu"
            or auxiliary.dtype != torch.float32 or not bool(torch.isfinite(auxiliary).all())):
        raise RuntimeError("Basic objective auxiliary action head is non-finite/foreign")
    if auxiliary.numel()<1:raise RuntimeError("Basic objective auxiliary action head is empty")
    return promise.output(auxiliary.reshape(-1)[0]*0.0)


def _control_zero(controls, promise):
    names = ("retention", "threshold_offset", "noise_scale", "ponder_scale")
    if type(controls) is not dict or set(controls) != set(names):
        raise RuntimeError("Basic temporal controls changed their actual returned source")
    result = None
    for name in names:
        value = controls[name]
        if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.dtype != torch.float32
                or not bool(torch.isfinite(value).all())):
            raise RuntimeError("Basic temporal control is non-finite/foreign: " + name)
        if value.numel()<1:raise RuntimeError("Basic temporal control is empty: "+name)
        zero = promise.output(value.reshape(-1)[0]*0.0)
        result = zero if result is None else promise.output(result + zero)
    return result


def _workspace_summary(brain, step, promise, ids):
    decoder, workspace, embedding, ordered, summary_chunk, attend, latent_rows = promise.workspace_source
    def require_methods():
        if promise.workspace_source!=_workspace_methods(brain,step):
            raise RuntimeError("Basic objective lost its actual ordered workspace/source methods")
    require_methods()
    before = indices_binding(ids), indices_digest(ids, step._window, step._window_address)
    maximum = decoder.maximum_forward_tokens(int(ids.shape[0]))
    if ids.shape[1] > maximum:
        step.working_pager._pause("Basic complete-input objective requires its bounded original window",
            maximumForwardTokens=maximum)
    fence = _Fence((ids,))
    fence.enter()
    try:
        step._admitting = True
        try:
            step.working_pager.admit_compute(decoder._forward_window_bytes(int(ids.shape[0]), int(ids.shape[1])),
                "Basic actual ordered whole-input objective", device=ids.device)
        finally: step._admitting = False
    finally:
        fence.close()
    require_methods()
    if (indices_binding(ids), indices_digest(ids, step._window, step._window_address)) != before:
        raise RuntimeError("Basic objective token source changed during workspace admission")
    # Same actual summary byte/order/math as encode_whole, WITHOUT the legacy
    # parameter-based checkpoint recomputation. This does not claim that
    # checkpoint memory benefit or fix other callers of generic summarize.
    return ordered(workspace, embedding(ids), None)


def _objectives(brain, step, operation, promise, ids, vector, *, loss_scale=1.0, clip=True):
    """Drop all forward graph locals BEFORE the packed-prefix cleanup."""
    if (type(loss_scale) not in (int, float) or not math.isfinite(loss_scale) or not 0 < loss_scale <= 1
            or type(clip) is not bool):
        raise ValueError("Basic objective normalization needs its actual finite source-row weight")
    pager = step.working_pager
    with torch.enable_grad(), pager.activate(), pager.saved_activation_hooks():
        idea = promise.output(brain._idea_model_vector(vector))
        if _RANDOM.get() is not step._random:
            raise RuntimeError("Basic experience cannot borrow process/foreign objective randomness")
        noise = promise.output(learning_randn_like(idea) * 0.06)
        reconstructed = promise.output(brain.idea_adapter(promise.output(idea + noise)))
        idea_loss = promise.output(F.mse_loss(reconstructed, idea.detach()))
        temporal, controls = brain.liquid(idea, state=brain.liquid_state.detach(), elapsed=1.0)
        controls_zero = _control_zero(controls, promise)
        temporal_loss = promise.output(F.mse_loss(temporal, idea.detach()))
        whole = _workspace_summary(brain, step, promise, ids)
        workspace_loss = promise.output(F.mse_loss(
            promise.output(F.normalize(whole, dim=-1)),
            promise.output(F.normalize(idea.detach(), dim=-1))))
        from .basic_shared_ttt import capture_window, finish_window
        with capture_window(brain) as shared_write:
            decoded = brain.decoder(ids, memory_bias=reconstructed, labels=ids)
        language = decoded["loss"]
        # The actual decoder forward also emits this named auxiliary head.
        # Its genuine zero adjoint drains that captured binding, without an
        # extra action objective or a synthetic backward-completion flag.
        auxiliary_zero = _auxiliary_zero(decoded, promise)
        loss = promise.output(language + 0.2 * idea_loss + 0.05 * temporal_loss + 0.1 * workspace_loss
            + auxiliary_zero + controls_zero)
        measured = {"loss": _scalar(loss, "loss"), "language_loss": _scalar(language, "language"),
            "idea_loss": _scalar(idea_loss, "idea"), "temporal_loss": _scalar(temporal_loss, "temporal"),
            "workspace_loss": _scalar(workspace_loss, "workspace"), "stability_loss": 0.0}
        operation.require()
        backward = loss if loss_scale == 1 else promise.output(loss * float(loss_scale))
        backward.backward()  # Actual native adjoints and SAME flat128 derivative journal.
        if clip: step.clip_grad_norm(float(brain.config.grad_clip))
        finish_window(brain, shared_write, decoded, ids)
    return measured


def _window(brain, domain, operation, ids, vector):
    """One bounded original token row; the borrowed context owns prefix CAS."""
    from .brain import AdaptiveBrain
    operation.require()
    if operation.domain is not domain or operation.sealed:
        raise RuntimeError("Basic experience lost its actual early operation")
    with basic_packed_online_step(tuple(AdaptiveBrain._trainable_modules(brain))) as step:
        if step is not operation.step:
            raise RuntimeError("Basic experience cannot create or substitute a late learning Step")
        promise = _admit_workspace(brain, step, operation, vector, int(ids.shape[1]))
        try:
            return _objectives(brain, step, operation, promise, ids, vector)
        finally:
            # Weak storage witnesses, including failed graphs retained by an
            # error, keep the actual quota until original owner cleanup ACK.
            promise.close()


def optimize_experience(brain, text, vector, steps, *, learning_rate=None,
                        commit_stability=True, window_source=None):
    """Keep the original per-window objectives/order without native16 state."""
    from .brain import AdaptiveBrain
    domain = basic_domain_for_brain(brain)
    if domain is None:
        raise RuntimeError("Basic experience requires its genuine complete packed domain")
    operation = _current_brain_operation(brain, domain)
    if operation is None:
        raise RuntimeError("Basic experience requires the SAME early whole-operation Step")
    operation.require()
    if (type(steps) is not int or type(commit_stability) is not bool
            or window_source is not None and not callable(window_source)):
        raise ValueError("Basic experience requires exact passes and source-window policy")
    if learning_rate is not None and (type(learning_rate) not in (int, float) or not math.isfinite(learning_rate)
            or float(learning_rate) != operation.step.rate):
        raise ValueError("Basic experience cannot replace its actual original operation learning rate")
    if (type(vector) is not torch.Tensor or vector.device.type != "cpu" or vector.dtype != torch.float32
            or vector.requires_grad or not vector.is_contiguous() or vector.numel() != int(brain.config.vsa_dim)
            or vector.ndim not in (1, 2) or vector.ndim == 2 and vector.shape[0] != 1):
        raise ValueError("Basic experience needs its exact CPU F32 source idea vector")
    activity_binding(brain.liquid_state)
    # Native learning is carried by the actual Step, not module.train(True).
    # Keep all legacy dropout/global-RNG training branches disabled.
    brain.decoder.eval(); brain.memory_bridge.eval(); brain.idea_adapter.eval(); brain.liquid.eval()
    limit = min(int(brain.config.max_seq_len), int(brain._runtime_training_max_seq_len))
    if limit < 2:
        raise ValueError("Basic experience has no actual causal training window")
    totals, count = dict.fromkeys(_METRICS, 0.0), 0
    for _pass in range(max(1, steps)):
        windows = (window_source() if window_source is not None else brain.tokenizer.window_tensors(
            text, torch.device("cpu"), max_length=limit, add_bos=True, add_eos=True))
        for ids in windows:
            AdaptiveBrain._check_neural_learning_boundary(brain, "experience-learning")
            if (type(ids) is not torch.Tensor or ids.device.type != "cpu" or ids.dtype != torch.long
                    or ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] > limit):
                raise ValueError("Basic experience source is not its bounded original single token row")
            if ids.shape[1] < 2: continue
            measured = _window(brain, domain, operation, ids, vector)
            for key in _METRICS: totals[key] += measured[key]
            count += 1
            brain.counters["training_steps"] += 1  # Only AFTER the real prefix context returned.
    # Basic intentionally has no strengthened/per-contact slow anchors. A
    # requested stability commit never creates those forbidden learned states.
    return {key: value / count if count else 0.0 for key, value in totals.items()}


def _utf8_chunks(text):
    """At most 1,024 characters / 4,096 UTF8 bytes, never a full source copy."""
    for start in range(0, len(text), 1024):
        yield text[start:start + 1024].encode("utf-8")


def _utf8_size(text, step):
    # This bounded reader's <=8KiB transient source DATA uses the existing
    # prepaid Step window, not another long-lived corpus allocation.
    step._reserve(ram_bytes=16384)
    count = 0
    for block in _utf8_chunks(text):
        step.working_pager.check_cancelled()
        count += len(block)
        if count > (1 << 53) - 2: raise ValueError("Basic reply target count exceeds exact integer arithmetic")
    return count


def _utf8_tail(text, count):
    tail = bytearray()
    for block in _utf8_chunks(text):
        tail.extend(block)
        if len(tail) > count: del tail[:len(tail) - count]
    return tail


def _exact_reply_windows(tokenizer, human, response, limit):
    """Same role-bounded causal exact-byte policy; bounded source storage."""
    shared = max(2, limit - 5)
    response_budget = max(1, shared // 2)
    human_budget = max(0, shared - response_budget)
    human_context = _utf8_tail(human, human_budget)
    if len(human_context) < human_budget:
        response_budget = max(1, shared - len(human_context))
    pending, previous = bytearray(), None
    def window(target, final):
        prefix = [] if previous is None else [previous]
        ids = [tokenizer.bos_id, tokenizer.human_id,
            *(value + tokenizer.byte_offset for value in human_context), tokenizer.brain_id,
            *prefix, *(value + tokenizer.byte_offset for value in target),
            *([tokenizer.eos_id] if final else [])]
        return ids, 3 + len(human_context) + len(prefix), len(target) + int(final)
    for block in _utf8_chunks(response):
        for value in block:
            if len(pending) == response_budget:
                yield window(pending, False)
                previous = pending[-1] + tokenizer.byte_offset
                pending.clear()
            pending.append(value)
    if not pending: raise ValueError("exact Basic reply must be non-empty")
    yield window(pending, True)


def _single_reply_window(tokenizer, human, response, limit, human_bytes, response_bytes):
    # Preserve the existing non-exact physical suffix policy. Neither whole
    # input is converted into an unbounded list of token IDs first.
    if human_bytes + response_bytes + 4 <= limit:
        human_context, targets = _utf8_tail(human, human_bytes), _utf8_tail(response, response_bytes)
    else:
        # Four role/EOS tokens plus at least one human byte must still fit.
        # At the supported eight-token minimum, the legacy half-window rule
        # alone selected four reply bytes and produced a nine-token window.
        targets = _utf8_tail(response, min(max(1, limit // 2), limit - 5))
        human_context = _utf8_tail(human, max(1, limit - len(targets) - 4))
    ids = [tokenizer.bos_id, tokenizer.human_id, *(value + tokenizer.byte_offset for value in human_context),
        tokenizer.brain_id, *(value + tokenizer.byte_offset for value in targets), tokenizer.eos_id]
    yield ids, 3 + len(human_context), len(targets) + 1


def _reply_objective(brain, step, operation, promise, vector, window, weight):
    ids_list, target_start, _target_count = window
    with torch.enable_grad(), step.working_pager.activate(), step.working_pager.saved_activation_hooks():
        ids = torch.tensor([ids_list], dtype=torch.long, device="cpu"); promise.bind(ids)
        labels = ids.clone(); promise.bind(labels)
        labels[:, :target_start] = brain.tokenizer.pad_id
        idea = promise.output(brain._idea_model_vector(vector))
        adapted = promise.output(brain.idea_adapter(idea))
        decoded = brain.decoder(ids, memory_bias=adapted, labels=labels)
        language = decoded["loss"]
        measured = _scalar(language, "reply language")
        objective = promise.output(language * weight + _auxiliary_zero(decoded, promise))
        _scalar(objective, "weighted reply")
        operation.require()
        objective.backward()
    return measured


def _reply_pass(brain, step, operation, human, response, vector, limit, exact):
    """All Python byte/window buffers die before the original prefix exits."""
    stream_promise = _admit_workspace(brain, step, operation, vector, limit)
    windows = None
    try:
        human_bytes, response_bytes = _utf8_size(human, step), _utf8_size(response, step)
        if exact and not response_bytes: raise ValueError("exact Basic reply must be non-empty")
        target_tokens = response_bytes + 1
        windows = (_exact_reply_windows(brain.tokenizer, human, response, limit) if exact else
            _single_reply_window(brain.tokenizer, human, response, limit, human_bytes, response_bytes))
        visited, window_count, weighted = 0, 0, 0.0
        while window_count == 0 or exact and visited < target_tokens:
            promise = _admit_workspace(brain, step, operation, vector, limit)
            try:
                window = next(windows, None)
                if window is None: raise RuntimeError("Basic reply ended before its original target coverage")
                ids, target_start, targets = window
                if not 0 < target_start < len(ids) <= limit or targets != len(ids) - target_start:
                    raise ValueError("Basic reply window changed its exact masked target coverage")
                from .brain import AdaptiveBrain
                AdaptiveBrain._check_neural_learning_boundary(brain, "dialogue-learning")
                measured = _reply_objective(brain, step, operation, promise, vector, window,
                    targets / target_tokens if exact else 1.0)
                weighted += measured * (targets if exact else 1)
                visited += targets; window_count += 1
            finally: promise.close()
            # Real completed native inputs only: keep the SAME SQL derivative
            # journal, trial RNG, Step and global clipping/publication boundary.
            step.retire_completed_derivative_inputs()
        if exact and visited != target_tokens:
            raise RuntimeError("Basic exact reply did not visit every original response byte and final EOS")
        step.clip_grad_norm(float(brain.config.grad_clip))
        return weighted / target_tokens if exact else weighted, window_count, target_tokens
    finally:
        if windows is not None: windows.close()
        stream_promise.close()


def optimize_dialogue_pair(brain, human, response, vector, *, steps=1, commit_stability=True,
                          exact_response_windows=False, exact_training_sequence_tokens=None,
                          exact_target_window_policy=None):
    from .brain import AdaptiveBrain, LOCAL_TYPED_TARGET_WINDOW_POLICY
    domain = basic_domain_for_brain(brain)
    operation = None if domain is None else _current_brain_operation(brain, domain)
    if operation is None: raise RuntimeError("Basic reply needs the SAME actual early whole-operation Step")
    operation.require()
    if (type(steps) is not int or type(commit_stability) is not bool or type(exact_response_windows) is not bool
            or type(human) is not str or type(response) is not str):
        raise ValueError("Basic reply has another source/pass policy")
    if (type(vector) is not torch.Tensor or vector.device.type != "cpu" or vector.dtype != torch.float32
            or vector.requires_grad or not vector.is_contiguous() or vector.numel() != int(brain.config.vsa_dim)
            or vector.ndim not in (1, 2) or vector.ndim == 2 and vector.shape[0] != 1):
        raise ValueError("Basic reply needs its exact CPU F32 source idea vector")
    brain.decoder.eval(); brain.memory_bridge.eval(); brain.idea_adapter.eval()
    if exact_response_windows:
        if (exact_target_window_policy != LOCAL_TYPED_TARGET_WINDOW_POLICY
                or type(exact_training_sequence_tokens) is not int):
            raise ValueError("Basic exact reply policy/context is not schedule-frozen")
        limit = max(8, min(int(brain.config.max_seq_len), exact_training_sequence_tokens))
    else:
        limit = min(int(brain.config.max_seq_len), int(brain._runtime_training_max_seq_len))
    if limit < 8: raise ValueError("Basic reply has no bounded role/response training window")
    total_loss, passes, target_windows, target_tokens = 0.0, max(1, steps), 0, 0
    for _pass in range(passes):
        with basic_packed_online_step(tuple(AdaptiveBrain._trainable_modules(brain))) as step:
            if step is not operation.step: raise RuntimeError("Basic reply cannot substitute a late Step")
            measured, window_count, target_tokens = _reply_pass(brain, step, operation, human, response,
                vector, limit, exact_response_windows)
        brain.counters["training_steps"] += 1
        total_loss += measured
        target_windows = window_count
    if not exact_response_windows: return {"loss": total_loss / passes}
    return {"loss": total_loss / passes, "language_loss": total_loss / passes, "target_tokens": target_tokens,
        "target_windows": target_windows, "optimizer_steps": passes, "target_window_policy": LOCAL_TYPED_TARGET_WINDOW_POLICY,
        "logical_token_weighted_objective": True, "_stability_parameter_names": ()}


__all__ = ["optimize_experience", "optimize_dialogue_pair", "basic_objective_output_pending"]
