"""Supervised assistant-byte QAT on the live Mini factor owners."""
from __future__ import annotations

from contextlib import closing, nullcontext
import math

import torch

from .mini_curriculum_heads import _boundary, _host, _iteration, _parameters, _publish
from .mini_native_linear import mini_owner_learning


def _ordinary_window(tokenizer, human, response, limit):
    # Characters are at least one UTF-8 byte. No prefix outside these suffixes
    # could fit even before the four framing tokens are added.
    human_bytes = human[-limit:].encode("utf-8")
    response_bytes = response[-limit:].encode("utf-8")
    if len(human_bytes) + len(response_bytes) + 4 > limit:
        response_bytes = response_bytes[-min(limit // 2, limit - 5):]
        human_bytes = human_bytes[-(limit - len(response_bytes) - 4):]
    row = [tokenizer.bos_id, tokenizer.human_id,
           *(value + tokenizer.byte_offset for value in human_bytes), tokenizer.brain_id,
           *(value + tokenizer.byte_offset for value in response_bytes), tokenizer.eos_id]
    return row, 3 + len(human_bytes), len(response_bytes) + 1


def _backward_window(brain, vector, window, weight):
    ids_list, target_start, _ = window
    working = brain.working_attention_pager
    maximum = brain.decoder.maximum_forward_tokens(1)
    if len(ids_list) > maximum:
        working._pause("Mini dialogue window exceeds its live compute reservation; targets were not truncated",
                       requestedTokens=len(ids_list), maximumForwardTokens=maximum)
    # Release this window's QAT graph grants after backward, keeping only the
    # accumulated derivatives on the same staged masters for the next window.
    with _iteration(brain.memory_bridge), working.activate(), working.saved_activation_hooks():
        ids = torch.tensor([ids_list], dtype=torch.long, device="cpu")
        labels = ids.clone()
        labels[:, :target_start] = brain.tokenizer.pad_id
        adapted = brain.idea_adapter(brain._idea_model_vector(vector))
        loss = brain.decoder(ids, memory_bias=adapted, labels=labels)["loss"]
        measured = float(loss.detach())
        if not math.isfinite(measured):
            raise RuntimeError("non-finite Mini dialogue loss")
        (loss * weight).backward()
    return measured


def _stage_gradients(updates, rate, clip):
    parameters = tuple(value for value in _parameters(updates) if value.grad is not None)
    if not parameters:
        raise RuntimeError("Mini dialogue produced no connected gradients")
    torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True)
    changed = set()
    with torch.no_grad():
        for value in parameters:
            if bool(torch.count_nonzero(value.grad)):
                value.add_(value.grad, alpha=-rate)
                changed.add(id(value))
        _publish(updates, changed)


def optimize_dialogue_pair(brain, human, response, vector, *, steps=1, commit_stability=True,
                           exact_response_windows=False, exact_training_sequence_tokens=None,
                           exact_target_window_policy=None):
    """Apply one token-weighted native learning publication per logical pass."""
    from .brain import AdaptiveBrain, LOCAL_TYPED_TARGET_WINDOW_POLICY

    host = _host(brain)
    if brain.working_attention_pager is not brain.decoder.working_attention_pager:
        raise RuntimeError("Mini dialogue needs its original working-attention pager")
    if (type(steps) is not int or type(commit_stability) is not bool or type(exact_response_windows) is not bool
            or type(human) is not str or type(response) is not str):
        raise ValueError("Mini dialogue has another source/pass policy")
    if (type(vector) is not torch.Tensor or vector.device.type != "cpu" or vector.dtype != torch.float32
            or vector.requires_grad or not vector.is_contiguous() or vector.numel() != brain.config.vsa_dim
            or vector.ndim not in (1, 2) or vector.ndim == 2 and vector.shape[0] != 1):
        raise ValueError("Mini dialogue needs its exact CPU F32 source idea vector")
    rate, clip = float(brain.config.learning_rate), float(brain.config.grad_clip)
    if not math.isfinite(rate) or rate <= 0 or not math.isfinite(clip) or clip <= 0:
        raise ValueError("Mini dialogue needs a positive finite learning rate and gradient clip")
    if exact_response_windows:
        if (exact_target_window_policy != LOCAL_TYPED_TARGET_WINDOW_POLICY
                or type(exact_training_sequence_tokens) is not int):
            raise ValueError("Mini exact dialogue policy/context is not schedule-frozen")
        if not response:
            raise ValueError("Mini exact dialogue response must be non-empty")
        limit = max(8, min(brain.config.max_seq_len, exact_training_sequence_tokens))
    else:
        limit = min(brain.config.max_seq_len, brain._runtime_training_max_seq_len)
    if limit < 8:
        raise ValueError("Mini dialogue has no bounded role/response training window")

    roots = brain.decoder, brain.memory_bridge, brain.idea_adapter
    modes = tuple((module, module.training) for root in roots for module in root.modules())
    owners = tuple(owner for owner in host.forest.owners() if owner._name == "memory_bridge"
                   or owner._name.startswith(("decoder.", "idea_adapter.")))
    # The canonical exact builder keeps both UTF-8 sources while yielding
    # window rows. Charge that bounded source copy, plus one live row, before
    # encoding either string (ordinary dialogue needs only bounded suffixes).
    source_bytes = 4 * (len(human) + len(response))
    scratch = 32768 + 256 * min(limit, source_bytes + 5) + 4 * vector.numel()
    if exact_response_windows:
        scratch += source_bytes

    total_loss, passes = 0.0, max(1, steps)
    _boundary(brain, "Mini dialogue learning")
    try:
        for root in roots:
            root.eval()
        with host.memory.policy.reserve_ram(scratch, "Mini dialogue source and labels"), \
                torch.inference_mode(False), torch.enable_grad():
            if vector.is_inference():
                vector = vector.clone()
            if exact_response_windows:
                target_tokens = len(response.encode("utf-8")) + 1
            else:
                ordinary = _ordinary_window(brain.tokenizer, human, response, limit)
                target_tokens = ordinary[2]
            for _ in range(passes):
                _boundary(brain, "Mini dialogue pass")
                revisions = tuple((owner, owner.revision) for owner in owners)
                if exact_response_windows:
                    source = closing(AdaptiveBrain._local_exact_dialogue_windows(
                        brain, human, response, training_sequence_tokens=limit))
                else:
                    source = nullcontext((ordinary,))
                with mini_owner_learning(brain.core_pager, revisions) as updates, source as windows:
                    weighted_sum, visited, target_windows = 0.0, 0, 0
                    for window in windows:
                        _boundary(brain, "Mini dialogue target window")
                        row, start, count = window
                        final = visited + count == target_tokens
                        if (not 0 < start < len(row) <= limit or count != len(row) - start
                                or visited + count > target_tokens or (row[-1] == brain.tokenizer.eos_id) != final):
                            raise RuntimeError("Mini dialogue target window changed its masked byte coverage")
                        measured = _backward_window(brain, vector, window, count / target_tokens)
                        weighted_sum += measured * count
                        visited += count
                        target_windows += 1
                    if visited != target_tokens:
                        raise RuntimeError("Mini dialogue did not visit all assistant bytes and final EOS")
                    _boundary(brain, "Mini dialogue gradient publication")
                    _stage_gradients(updates, rate, clip)
                    _boundary(brain, "Mini dialogue gradient publication")
                brain.counters["training_steps"] += 1
                total_loss += weighted_sum / target_tokens
    finally:
        for module, training in modes:
            module.training = training
    loss = total_loss / passes
    if not exact_response_windows:
        return {"loss": loss}
    # Mini retains native masters, not a second copy of packed slow anchors.
    return {"loss": loss, "language_loss": loss, "target_tokens": target_tokens,
            "target_windows": target_windows, "optimizer_steps": passes,
            "target_window_policy": LOCAL_TYPED_TARGET_WINDOW_POLICY, "logical_token_weighted_objective": True,
            "_stability_parameter_names": ()}


__all__ = ["optimize_dialogue_pair"]
