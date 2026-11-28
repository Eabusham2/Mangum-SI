"""Learning on the private leased Mini graph; only its caller selects the reply Root."""
from __future__ import annotations

from contextlib import ExitStack, closing, contextmanager
from contextvars import ContextVar
from hashlib import sha256
import math
import threading
from types import MappingProxyType

import torch

from .mini_curriculum_heads import _iteration
from .mini_dialogue_learning import _stage_gradients
from .mini_experience_learning import train_mini_text_window
from .mini_native_linear import _LEARNING
from .mini_paged_owner import mini_group_update


_ROUTER_READ = ContextVar("mini_joined_reply_frozen_router_read", default=None)
_TEXT_METRICS = ("loss", "language_loss", "idea_loss", "temporal_loss", "workspace_loss", "stability_loss")


def read_joined_mini_recurrence(region, previous, *, router=None):
    """Freeze only the original already-detached sparse recurrence during joined QAT."""
    from .mini_native_router import MiniSparseSynapses, mini_router_populations

    scope = _ROUTER_READ.get()
    selected = region.router if router is None else router
    if (scope is None or not any(region is item for item in scope[0]) or _LEARNING.get() is not scope[1]
            or scope[1][2] != threading.get_ident() or type(selected.synapses) is not MiniSparseSynapses
            or router is not None and not any(router is child for child in mini_router_populations(region.router))
            or type(previous) is not torch.Tensor or previous.requires_grad or previous.device.type != "cpu"
            or previous.dtype is not torch.float32 or previous.ndim != 2
            or previous.shape[1] != selected.neurons or previous.shape[0] < 1):
        raise RuntimeError("Mini sparse recurrence requires no_grad outside an issued joined reply")
    token = _LEARNING.set(None)
    try:
        with torch.no_grad():
            return torch.stack([selected.synapses(row) for row in previous])
    finally:
        _LEARNING.reset(token)


def _mounted_graph(brain):
    from .brain import AdaptiveBrain
    from .mini_connected_adoption import _Mount
    from .mini_connected_cortex import MiniConnectedCortex
    from .mini_connected_decoder import require_mini_connected_hosts
    from .offload import ResourcePolicy

    mount = getattr(brain, "_mini_connected_mount", None)
    cortex = getattr(brain, "_mini_connected_cortex", None)
    if type(brain) is not AdaptiveBrain or type(mount) is not _Mount or type(cortex) is not MiniConnectedCortex:
        raise ValueError("Connected Mini learning requires its original leased controller")
    request = mount.request
    if (mount.retiring or mount.checkpoint is None or request.thread != threading.get_ident()
            or request.worker.brains.get(brain.brain_id) is not brain or mount.checkpoint.decoder is not brain.decoder
            or cortex._decoder() is not brain.decoder or cortex._links() is not mount.checkpoint.links
            or type(brain.resource_policy) is not ResourcePolicy or brain.resource_policy is not request.plan.policy
            or brain.working_attention_pager is not brain.decoder.working_attention_pager
            or brain.memory is not brain.decoder.mini_memory):
        raise ValueError("Connected Mini learning cannot borrow or reuse a retired Worker mount")
    mount.require_owner()
    cortex._require()
    return mount, require_mini_connected_hosts(brain.decoder, mount.checkpoint.links, cortex._descriptor)


def _text_objective(brain, hosts, human, cue, limit, steps, stopped, boundary, source_sha, *,
                    replay_ids=None, learning_rate=None, replay_scope=None):
    totals = dict.fromkeys(_TEXT_METRICS, 0.)
    regions, vectors = tuple(brain.decoder.regions), cue.split(brain._mini_connected_cortex.vsa_widths)
    if len(regions) != len(hosts) or len(regions) != len(vectors):
        raise ValueError("Connected Mini text objective needs exact regional cues and hosts")
    windows = 0
    for pass_index in range(steps):
        rows = ((replay_ids,) if replay_ids is not None else
                brain.tokenizer.window_tensors(human, brain.device, max_length=limit, add_bos=True, add_eos=True))
        for ids in rows:
            if ids.shape[1] < 2:
                continue
            indices = range(len(regions)) if replay_scope is None else replay_scope.indices
            for index in indices:
                region, host, vector = regions[index], hosts[index], vectors[index]
                boundary("Connected Mini text learning")
                # Already-published revisions survive reload, unlike a
                # session-local counter. Never borrow another region's RNG.
                revision = region.decoder.language_head.owner.revision
                original_index = index if replay_scope is None else index - replay_scope.seed_index_offset
                identity = f"{region.config.seed}:{original_index}:{pass_index}:{windows}:{revision}:".encode("ascii")
                seed = int.from_bytes(sha256(b"mini-connected-text-v1\0" + identity + source_sha).digest()[:8], "little")
                measured = train_mini_text_window(host, ids, vector, seed=seed, learning_rate=learning_rate,
                                                  liquid_state=region.liquid_state, cancelled=stopped)
                for key in totals:
                    totals[key] += measured[key]
            windows += 1
    if not windows:
        raise RuntimeError("Connected Mini text did not visit its owned source")
    region_count = len(hosts) if replay_scope is None else len(replay_scope.indices)
    return {key: value / (windows * region_count) for key, value in totals.items()}, windows


@contextmanager
def _joined_qat(brain, hosts, links):
    from .mini_connected_links import _BANKS, _require_link_bank_graph

    if _LEARNING.get() is not None or _ROUTER_READ.get() is not None or not torch.is_grad_enabled():
        raise RuntimeError("Connected Mini needs a fresh joined learning scope")
    binding = _BANKS[links]
    with binding.pager._lock:
        link_owners = _require_link_bank_graph(links, binding)
    groups = [(binding.pager, tuple(owner for owner in link_owners if owner._name.startswith((
        "decoder.regions.", "decoder.workspace_exchange.", "decoder.cortical_exchange."))))]
    for host in hosts:
        groups.append((host.memory.pager, tuple(owner for owner in host.owners() if
            owner._name in ("memory_bridge", "router.input_projection", "router.output_projection")
            or owner._name.startswith("router.growth.") and owner._name.endswith((".input_projection", ".output_projection"))
            or owner._name.startswith(("decoder.", "idea_adapter.", "liquid.")))))
    transactions = {}
    with ExitStack() as publications:
        # Stage the original pagers; no new native providers or copied graph.
        for pager, owners in groups:
            if pager.shared_resource_policy is not brain.resource_policy or any(owner in transactions for owner in owners):
                raise RuntimeError("Connected Mini learning changed its original owner/pager cohort")
            updates = publications.enter_context(mini_group_update(pager, tuple((owner, owner.revision) for owner in owners)))
            transactions.update(zip(owners, updates, strict=True))
        with ExitStack() as reservations:
            frame = (MappingProxyType(transactions), reservations, threading.get_ident())
            learning = _LEARNING.set(frame)
            recurrence = _ROUTER_READ.set((tuple(brain.decoder.regions), frame))
            try:
                # Router/liquid dependencies have their real QAT readout;
                # the pair objective doesn't publish changes to those owners.
                yield tuple(update for owner, update in transactions.items()
                            if not owner._name.startswith(("router.", "liquid.")))
            finally:
                _ROUTER_READ.reset(recurrence)
                _LEARNING.reset(learning)


def _pair_objective(brain, hosts, links, human, response, cue, limit, boundary):
    from .brain import LOCAL_TYPED_TARGET_WINDOW_POLICY

    decoder, working, tokenizer = brain.decoder, brain.working_attention_pager, brain.tokenizer
    total_tokens = len(response.encode("utf-8")) + 1
    vectors = cue.split(brain._mini_connected_cortex.vsa_widths)
    weighted_loss, visited, windows = 0., 0, 0
    with _joined_qat(brain, hosts, links) as updates, closing(brain._local_exact_dialogue_windows(
            human, response, training_sequence_tokens=limit)) as source:
        for row, start, count in source:
            boundary("Connected Mini dialogue learning")
            final = visited + count == total_tokens
            if (not 0 < start < len(row) <= limit or count != len(row) - start
                    or visited + count > total_tokens or (row[-1] == tokenizer.eos_id) != final):
                raise RuntimeError("Connected Mini dialogue lost its exact response byte window")
            maximum = decoder.maximum_forward_tokens(1)
            if len(row) > maximum:
                working._pause("Connected Mini dialogue window exceeds its live compute reservation",
                               requestedTokens=len(row), maximumForwardTokens=maximum)
            with _iteration(decoder.regions[0].memory_bridge), working.activate(), working.saved_activation_hooks():
                ids = torch.tensor([row], dtype=torch.long, device="cpu")
                labels = ids.clone()
                labels[:, :start] = tokenizer.pad_id
                adapted = torch.cat([region.idea_adapter(torch.tanh(region.memory_bridge(vector.reshape(1, -1))))
                                     for region, vector in zip(decoder.regions, vectors, strict=True)], -1)
                loss = decoder(ids, memory_bias=adapted, labels=labels)["loss"]
                measured = float(loss.detach())
                if not math.isfinite(measured):
                    raise RuntimeError("Connected Mini dialogue produced a nonfinite loss")
                (loss * (count / total_tokens)).backward()
            weighted_loss += measured * count
            visited += count
            windows += 1
        if visited != total_tokens:
            raise RuntimeError("Connected Mini dialogue omitted observed assistant bytes or EOS")
        boundary("Connected Mini dialogue gradient publication")
        _stage_gradients(updates, float(brain.config.learning_rate), float(brain.config.grad_clip))
        boundary("Connected Mini dialogue gradient publication")
    value = weighted_loss / visited
    return {"loss": value, "language_loss": value, "target_tokens": visited, "target_windows": windows,
            "optimizer_steps": 1, "target_window_policy": LOCAL_TYPED_TARGET_WINDOW_POLICY,
            "logical_token_weighted_objective": True}


def learn_mini_connected_reply(brain, human, response, cue, *, steps, cancelled=None):
    """Mutate the original warm graph; caller must retire it on failure and own its single Save."""
    from .unlearning_fence import reject_source

    mount, hosts = _mounted_graph(brain)
    if (type(human) is not str or not human or human != human.strip() or "\0" in human
            or response is not None and (type(response) is not str or not response.strip())
            or type(steps) is not int or steps < 1 or cancelled is not None and not callable(cancelled)
            or type(cue) is not torch.Tensor or cue.dtype is not torch.float32 or cue.device.type != "cpu"
            or cue.requires_grad or not cue.is_contiguous() or tuple(cue.shape) != (brain.memory.dimensions,)):
        raise ValueError("Connected Mini learning requires the admitted text, optional observed reply and exact CPU cue")

    def stopped():
        return mount.request.worker._cooperative_cancel.is_set() or (cancelled is not None and cancelled())

    def boundary(label):
        if stopped():
            raise InterruptedError(label + " stopped before connected publication")
        brain._check_neural_learning_boundary(label)

    limit = min(brain.config.max_seq_len, brain._runtime_training_max_seq_len,
                *(region.decoder.config.max_seq_len for region in brain.decoder.regions))
    if limit < 8 or any(not math.isfinite(value) or value <= 0 for value in
                        (float(brain.config.learning_rate), float(brain.config.grad_clip))):
        raise ValueError("Connected Mini learning has no live bounded window or finite optimizer settings")
    boundary("Connected Mini reply learning")
    scratch = 65536 + 8 * (len(human) + (len(response) if response is not None else 0)) + 256 * limit + 16 * cue.numel()
    with (brain.resource_policy.reserve_ram(scratch, "Connected Mini observed learning source"),
          torch.inference_mode(False), torch.enable_grad()):
        if not bool(torch.isfinite(cue).all()):
            raise ValueError("Connected Mini learning cue must be finite")
        if cue.is_inference():
            cue = cue.clone()
        source_sha = sha256(human.encode("utf-8")).digest()
        hashes = (source_sha.hex(),) if response is None else (source_sha.hex(), sha256(response.encode("utf-8")).hexdigest())
        reject_source(brain, hashes=hashes)
        training, windows = _text_objective(brain, hosts, human, cue, limit, steps, stopped, boundary, source_sha)
        pair = None if response is None else _pair_objective(
            brain, hosts, mount.checkpoint.links, human, response, cue, limit, boundary)
        boundary("Connected Mini reply learning")
    brain.counters["training_steps"] += windows + int(pair is not None)
    return training, pair


def _replay_publications(hosts):
    return tuple((owner, owner._publication.digests) for host in hosts for owner in host.forest.owners()
                 if owner._name == "memory_bridge" or owner._name.startswith(("decoder.", "idea_adapter.", "liquid.")))


def learn_mini_connected_replay_window(brain, ids, cue, *, replay_strength, cancelled=None, replay_scope=None):
    """Learn a single authenticated overlap row; the caller owns its queue and Root."""
    mount, hosts = _mounted_graph(brain)
    regional = tuple(brain.decoder.regions)
    if replay_scope is None:
        targets = tuple(range(len(regional)))
        limit = min(brain.config.max_seq_len, brain._runtime_training_max_seq_len,
                    *(region.decoder.config.max_seq_len for region in regional))
        original_rate = brain.config.learning_rate
    else:
        from .mini_connected_inherited_replay import InheritedMiniReplayScope, inherited_scope_settings
        if (type(replay_scope) is not InheritedMiniReplayScope or replay_scope != inherited_scope_settings(
                brain._mini_connected_cortex._descriptor, replay_scope.graph_id, tuple(region.config for region in regional))):
            raise ValueError("Connected Mini replay cannot borrow another retained group")
        targets, original_rate = replay_scope.indices, replay_scope.learning_rate
        limit = min(replay_scope.context_tokens, *(regional[index].decoder.config.max_seq_len for index in targets))
    if (type(ids) is not torch.Tensor or ids.device.type != "cpu" or ids.dtype is not torch.long
            or ids.ndim != 2 or ids.shape[0] != 1 or not 2 <= ids.shape[1] <= limit or not ids.is_contiguous()
            or type(cue) is not torch.Tensor or cue.dtype is not torch.float32 or cue.device.type != "cpu"
            or cue.requires_grad or not cue.is_contiguous() or tuple(cue.shape) != (brain.memory.dimensions,)
            or type(replay_strength) not in (int, float) or not .02 <= replay_strength <= 1.
            or cancelled is not None and not callable(cancelled)):
        raise ValueError("Connected Mini replay needs one admitted CPU byte window, cue and queued strength")
    rate = float(original_rate) * float(replay_strength)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Connected Mini replay needs its positive finite scaled learning rate")

    def stopped():
        return mount.request.worker._cooperative_cancel.is_set() or (cancelled is not None and cancelled())

    def boundary(_label):
        if stopped():
            raise InterruptedError("Connected Mini replay learning stopped before connected publication")
        brain._check_neural_learning_boundary("Connected Mini replay learning")

    boundary("replay admission")
    token_count = ids.shape[1]
    for index in targets:
        region = regional[index]
        maximum = region.decoder.maximum_forward_tokens(1)
        if token_count > maximum:
            region.decoder.working_attention_pager._pause(
                "Connected Mini replay window exceeds its live compute reservation",
                requestedTokens=token_count, maximumForwardTokens=maximum)
    with (brain.resource_policy.reserve_ram(65536 + 256 * token_count + 16 * cue.numel(),
                                            "Connected Mini original replay window"),
          torch.inference_mode(False), torch.enable_grad()):
        tokenizer = brain.tokenizer
        row = ids[0].tolist()
        if (not bool(torch.isfinite(cue).all()) or any(
                not tokenizer.byte_offset <= token < tokenizer.byte_offset + 256
                and not (index == 0 and token == tokenizer.bos_id)
                and not (index == token_count - 1 and token == tokenizer.eos_id)
                for index, token in enumerate(row))):
            raise ValueError("Connected Mini replay received a nonfinite cue or a non-replay token")
        if cue.is_inference():
            cue = cue.clone()
        if ids.is_inference():
            ids = ids.clone()
        source = sha256(b"mini-connected-exact-replay-window-v1\0")
        source.update(memoryview(ids.numpy()).cast("B"))
        selected_hosts = tuple(hosts[index] for index in targets)
        before = _replay_publications(selected_hosts)
        training, windows = _text_objective(brain, hosts, None, cue, limit, 1, stopped, boundary, source.digest(),
                                            replay_ids=ids, learning_rate=rate, replay_scope=replay_scope)
        boundary("replay publication")
        after = _replay_publications(selected_hosts)
    if windows != 1 or tuple(owner for owner, _ in before) != tuple(owner for owner, _ in after):
        raise RuntimeError("Connected Mini replay changed its exact window or original owner set")
    applied = before != after
    if applied:
        brain.counters["training_steps"] += 1
    return {**training, "applied": applied, "replayTargetsVisited": token_count - 1}
