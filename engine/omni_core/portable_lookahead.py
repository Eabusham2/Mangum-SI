"""Owned, weight-free cached target verification for Basic and Ultra.

The native target still computes each proposed prefix, and the caller alone
samples and commits. A partial or mismatched prefix is never delivered.
"""
from contextlib import nullcontext
import sys
from traceback import clear_frames


_FIELDS = ("last_region_activity", "last_expert_activation", "last_expert_execution",
           "last_generation_layer_loop")


def _decoder_modes(decoder, window, *, ultra):
    from . import exact_prefix_reuse as pure

    if not ultra or window.device.type == "cpu":
        return pure._modes_clear()
    # Accelerator Ultra already owns a dispatch/factory pair for every real
    # generation slice. A plain Torch stack isn't the same execution law.
    import threading
    import torch
    from torch.overrides import _get_current_function_mode_stack
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
    from .ultra_device_activity import UltraDeviceActivity, _Factories, current_device_activity
    from .ultra_native_factory import UltraRegistryDomain

    domain = vars(decoder).get("_ultra_native_registry_domain")
    current = current_device_activity()
    if (type(domain) is not UltraRegistryDomain or type(current) is not UltraDeviceActivity
            or current.thread != threading.get_ident() or current._phase is not None):
        return False
    adapter = domain._device_adapter
    from .ultra_native_device import UltraNativeDeviceAdapter
    if (type(adapter) is not UltraNativeDeviceAdapter or adapter.result is not domain.lifetime
            or not adapter.prepared or adapter._closed or adapter._phase is not None
            or adapter._prepared_registry_revision != domain.mutation_revision
            or current.allocator is not adapter.allocator
            or not any(module is decoder for module in domain.lifetime.module.modules())
            or not current.allocator.owns_storage(window)):
        return False
    dispatch, functions = _get_current_dispatch_mode_stack(), _get_current_function_mode_stack()
    return (len(dispatch) == 1 and dispatch[0] is current and len(functions) == 1
        and type(functions[0]) is _Factories and functions[0].activity is current
        and pure.canonical_pure_type(UltraDeviceActivity, "__torch_dispatch__")
        and pure.canonical_pure_type(_Factories, "__torch_function__")
        and not torch._C._are_functorch_transforms_active())


def _cache_stamp(cache):
    from .standard_regional_tensor_read import _binding
    from .working_attention_paging import PagedTensorSequence, SavedActivityTensor
    from .connected_regions import _ConnectedInferenceCache

    def witness(value):
        if type(value) in (PagedTensorSequence, SavedActivityTensor):
            return (id(value), value._closed, getattr(value, "_close_pending", False),
                    tuple(value.pages), tuple(getattr(value, "ends", ())))
        return None if value is None else _binding(value)

    if type(cache) is _ConnectedInferenceCache:
        if any(child is not None for child in cache.nested):
            raise ValueError("Mini private lookahead cannot borrow a nested regional cache")
        return (cache.length, cache.signature, tuple(witness(value) for value in cache.hidden_sum),
            tuple(tuple(witness(value) for value in row) for row in cache.temporal),
            tuple(tuple(tuple(witness(part) for part in (row.queries, row.mass, row.weighted_values)) for row in group)
                  for group in cache.workspace),
            tuple(tuple(None if row is None else (witness(row.key), witness(row.value)) for row in group)
                  for group in cache.attention), tuple(cache.nested))
    return (cache.length, cache.signature, tuple(witness(part) for part in
        (cache.hidden_sum, cache.memory_hidden, cache.neural_state)),
        tuple(tuple(witness(part) for part in (row.queries, row.mass, row.weighted_values)) for row in cache.workspace),
        tuple((witness(row.key), witness(row.value)) for row in cache.attention))


def _connected_mini_source(decoder):
    module = sys.modules.get(__package__ + ".mini_connected_decoder")
    if module is None or type(decoder) is not module.MiniConnectedDecoder:
        return None
    binding = module._REGIONAL_HOSTS.get(decoder)
    if binding is None or decoder.mini_descriptor_sha256 != binding[0] or decoder.training:
        return None
    descriptor, links, _ = binding
    hosts = module.require_mini_connected_hosts(decoder, links, {"sha256": descriptor})
    bank = module._BANKS.get(links)
    if (bank is None or bank.pager is not decoder.native_core_pager
            or decoder.workspace_exchange is not links.workspace_exchange or decoder.cortical_exchange is not links.cortical_exchange
            or decoder.action_argument_head.transition.exchange is not links.argument_exchange
            or any(region.recall_projection is not recall for region, recall in zip(decoder.regions, links.recall, strict=True))):
        return None
    with bank.pager._lock:
        owners = (*module._require_link_bank_graph(links, bank), *(owner for host in hosts for owner in host.owners()))
    pagers = (bank.pager, *(host.memory.pager for host in hosts))
    working = (decoder._working_pager(), *(region.decoder._working_pager() for region in decoder.regions))
    if (not 0 < len(owners) <= 4096 or len(set(owners)) != len(owners)
            or any(owner._active_update is not None or owner._publication is None or owner._poisoned for owner in owners)
            or any(pager._closed or pager.shared_resource_policy is not bank.pager.shared_resource_policy for pager in pagers)
            or any(pager is None or pager._closed or pager.resource_policy is not bank.pager.shared_resource_policy for pager in working)):
        return None
    return (descriptor, id(links), tuple(id(host) for host in hosts),
        tuple((id(owner), owner._publication) for owner in owners),
        tuple((id(pager), pager.mutation_revision) for pager in pagers),
        tuple((id(pager), pager.page_tokens, pager.resident_budget_bytes, pager.scratch_budget_bytes, pager.device_tile_budget_bytes)
              for pager in working))


def byte_proposal(window, boundary, remaining):
    from .heuristic_draft import mixed_lookup_paths
    from .native_draft_lookup import NATIVE_VOCABULARY, _walk_text_lookup, lookup_competitors, text_lookup_frontier

    if remaining is not None and remaining < 3 or boundary is None:
        return ()
    frontier = text_lookup_frontier(boundary)
    if frontier is None:
        return ()
    ids = tuple(window[0, -64:].tolist())
    choices = lookup_competitors(ids, vocabulary=NATIVE_VOCABULARY, depth=2)
    for hints in (mixed_lookup_paths(ids, choices, depth=2), choices):
        for hint in hints:
            if len(hint) == 2 and all(3 <= value <= 258 for value in hint):
                if _walk_text_lookup((hint,), frontier, remaining) == hint:
                    return hint
    return ()


class _PreparedRow:
    def __init__(self):
        self.frame = self.adapter = self.fork = self.request = self.lease = None
        self.window = self.logits = self.cache = self.state = self.metadata = None

    def close(self):
        if self.request is not None:
            self.request.close()
            self.request = None
        if self.fork is not None:
            self.fork.close()
            self.fork = None
        if self.cache is not None:
            self.cache.close()
        self.window = self.logits = self.cache = self.state = self.metadata = None
        if self.adapter is not None:
            self.adapter.close()
            self.adapter = None
        if self.frame is not None:
            self.frame.close_ultra_activity()
            self.frame = None
        if self.lease is not None:
            self.lease.release()
            self.lease = None


class NativeLookaheadRound:
    def __init__(self, decoder, window, cue, cache, proposal, stopped, *, reserve, ultra=False):
        import time
        import torch
        from . import exact_prefix_reuse as pure
        from .acceleration import acceleration_enabled
        from .cached_activity_snapshot import fork_decoder_cache
        from .cached_operation_snapshot import fork_operation_cache
        from .connected_regions import _ConnectedInferenceCache
        from .generation_forward import NativeForwardRequest
        from .generation_invocation import GenerationInvocation, GenerationMetadataOwner, current_generation_invocation
        from .model import _AttentionInferenceCache, _DecoderInferenceCache, _WorkspaceInferenceChunk
        from .native_core_paging import suppress_router_transmission_observation
        from .working_attention_paging import PagedTensorSequence, SavedActivityTensor

        connected_source = (_connected_mini_source(decoder) if type(cache) is _ConnectedInferenceCache
            and not ultra and type(window) is torch.Tensor and window.device.type == "cpu" else None)
        if (type(proposal) is not tuple or len(proposal) not in (1, 2)
                or any(type(token) is not int or not 3 <= token <= 258 for token in proposal)
                or (type(cache) is not _DecoderInferenceCache and connected_source is None) or type(window) is not torch.Tensor
                or window.dtype != torch.long or tuple(window.shape) != (1, cache.length)
                or cache.length + len(proposal) > decoder.config.max_seq_len or decoder.training
                or (ultra and window.device.type != "cpu" and not _decoder_modes(decoder, window, ultra=True))):
            raise ValueError("lookahead requires an exact cached literal-byte frontier")
        self.decoder, self.cue, self.cache, self.connected_source = decoder, cue, cache, connected_source
        self.signature = decoder._generation_signature(cue)
        if self.signature is None or self.signature != cache.signature:
            raise ValueError("lookahead lost the exact learned owner")
        self.frame, self.stopped = current_generation_invocation(), stopped
        self.ultra = ultra
        self.rows, self.next = [], 0
        self.stamp, self.controls = _cache_stamp(cache), pure._execution()
        self.code = None  # A live timing offer binds the original canonical graph.
        pager = decoder._working_pager()

        def tensor(value):
            size = value.numel() * value.element_size()
            lease = reserve(size, "lookahead private cache statistic")
            try:
                if value.device.type != "cpu":
                    pager.resource_policy.require_device(value.device, size, "lookahead cache device copy")
                result = value.detach().clone()
                lease.mark_allocated(size)
                return result, lease
            except BaseException:
                lease.release()
                raise

        try:
            # Mini's optional source reuse owns only the preparation of two
            # target rows. It does not grant a live offer or outlive this block.
            mini = sys.modules.get(__package__ + ".mini_lookahead_source")
            source_scope = (mini.mini_lookahead_projection_sources(decoder, stopped) if mini is not None
                and not ultra and len(proposal) == 2 and window.device.type == "cpu" and cache.length <= 64 else nullcontext())
            with source_scope as sources:
                self._mini_source_reuse = sources is not None
                parent = None
                for token in proposal:
                    if stopped(): raise InterruptedError("lookahead stopped before its private child")
                    if not self.source_current(): raise ValueError("lookahead lost its retained Mini source")
                    row = _PreparedRow()
                    self.rows.append(row)
                    if ultra:
                        from .ultra_lookahead import UltraLookaheadFrame
                        row.adapter = UltraLookaheadFrame(decoder, parent=parent)
                        frame = row.adapter.frame
                    else:
                        row.frame = frame = GenerationInvocation((name, owner) for name, owner in decoder.named_modules()
                            if isinstance(owner, GenerationMetadataOwner))
                    clone_options = dict(
                        activity=lambda value: value.fork() if type(value) in (PagedTensorSequence, SavedActivityTensor) else None,
                        tensor=tensor, workspace=_WorkspaceInferenceChunk, attention=_AttentionInferenceCache,
                        reserve_metadata=lambda size: reserve(size, "lookahead cache containers"))
                    if connected_source is None:
                        row.fork = fork_decoder_cache(cache, decoder=_DecoderInferenceCache, **clone_options)
                    elif acceleration_enabled():
                        from .mini_connected_cache_admission import fork_mini_connected_lookahead_cache
                        row.fork = fork_mini_connected_lookahead_cache(cache, reserve)
                    else:
                        row.fork = fork_operation_cache(cache,
                            kind=lambda node: "connected" if type(node) is _ConnectedInferenceCache and all(
                                value is None for value in node.nested) else None,
                            ordinary=_DecoderInferenceCache, connected=_ConnectedInferenceCache, **clone_options)
                    row.fork.cache.signature = self.signature
                    size = (window.numel() + 1) * window.element_size()
                    row.lease = reserve(size, "lookahead private byte prefix")
                    if window.device.type != "cpu":
                        pager.resource_policy.require_device(window.device, size + 8, "lookahead prefix device copy")
                    row.window = torch.cat((window, window.new_full((1, 1), token)), dim=1)
                    row.lease.mark_allocated(size)
                    with frame.activate(), suppress_router_transmission_observation():
                        if row.adapter is not None:
                            row.adapter.prepare(row.window)
                            row.fork.cache._ultra_cortical_activity = row.adapter.activity
                        row.request = NativeForwardRequest(decoder, row.window, cue, row.fork.cache, use_cache=True)
                        start = time.perf_counter_ns()
                        if sources is None:
                            row.request.run(stopped)
                        else:
                            with sources.row(frame):
                                row.request.run(stopped)
                        row.logits, result, row.state = row.request.take()
                        row.forward_ns = time.perf_counter_ns() - start
                        if result is not None:
                            row.fork.cache = result
                        if (result is None or result.signature != self.signature or result.length != row.window.shape[1]):
                            raise ValueError("private lookahead did not append exactly one target row")
                        if not self.source_current(): raise ValueError("lookahead lost its retained Mini source")
                        if row.adapter is not None:
                            row.adapter.bind(row.window, result, row.state)
                        row.metadata = {name: frame.state_for(decoder)[name] for name in _FIELDS
                                        if name in frame.state_for(decoder)}
                    row.request.close()
                    row.request = None
                    cache, window, parent = result, row.window, row.adapter
        except BaseException as error:
            clear_frames(error.__traceback__)
            try: self.close()
            except BaseException as cleanup:
                error.retirement_owner = self
                raise error from cleanup
            raise

    def source_current(self):
        if self.connected_source is None:
            return True
        try:
            return self.connected_source == _connected_mini_source(self.decoder)
        except ValueError as error:
            if getattr(error, "retirement_owner", None) is not None:
                raise
            return False

    def take(self, window, previous_cache):
        import torch
        from . import exact_prefix_reuse as pure
        from .generation_invocation import current_generation_invocation

        if (self.next >= len(self.rows) or self.stopped() or previous_cache is not self.cache
                or current_generation_invocation() is not self.frame or not self.source_current() or _cache_stamp(previous_cache) != self.stamp
                or not pure._global_hooks_clear() or not _decoder_modes(self.decoder, window, ultra=self.ultra)
                or pure._autocast_active()
                or pure._execution() != self.controls
                or self.code is not None and pure._code(self.decoder,
                    device_modes=lambda: _decoder_modes(self.decoder, window, ultra=self.ultra)) != self.code
                or self.decoder._generation_signature(self.cue) != self.signature):
            return None
        row = self.rows[self.next]
        if window.device != row.window.device or not torch.equal(window, row.window):
            return None
        row.cache = row.fork.take()  # Settle the exact grant before publishing the selected row.
        if (self.stopped() or not self.source_current() or self.decoder._generation_signature(self.cue) != self.signature
                or _cache_stamp(previous_cache) != self.stamp
                or not _decoder_modes(self.decoder, window, ultra=self.ultra)
                or self.code is not None and pure._code(self.decoder,
                    device_modes=lambda: _decoder_modes(self.decoder, window, ultra=self.ultra)) != self.code
                or not torch.equal(window, row.window)):
            return None
        stamp = _cache_stamp(row.cache)
        if row.adapter is not None:
            row.adapter.deliver(window, row.cache, row.state)
        for name, value in row.metadata.items():
            setattr(self.decoder, name, value)
        result = row.logits, row.cache, row.state
        self.cache, row.cache, self.next = row.cache, None, self.next + 1
        self.stamp = stamp
        return result

    def close(self):
        while self.rows:
            self.rows[-1].close()
            self.rows.pop()
        self.cache = None


def maybe_native_lookahead(decoder, window, cue, cache, pick, boundary, remaining, *, ultra):
    """One reviewed probe: two staged rows must cost less than one serial row.

    The one-row reference means even a rejected second byte cannot erase a
    timing win. Readouts are checked before timing evidence may be used; the
    production sampler still selects every emitted byte itself.
    """
    import time
    import torch
    from . import exact_prefix_reuse as pure
    from .basic_generation import basic_generation_domain
    from .cooperative_projection import _OPTIONAL, _device, _sync
    from .offload import NeuralStateResourcePause
    from .reply_execution_planner import ReplyExecutionPlanner, current_reply_planner
    from .ultra_temporal import UltraTemporalPause
    from .working_attention_paging import WorkingAttentionCancelled

    def modes():
        return _decoder_modes(decoder, window, ultra=ultra)

    if (cache is None or cache.length != window.shape[1] or window.shape[0] != 1
            or window.shape[1] > 64 or window.shape[1] + 2 > decoder.config.max_seq_len
            or boundary is None or window.device.type not in {"cpu", "mps", "cuda", *_OPTIONAL}
            or not pure._global_hooks_clear() or not modes()
            or pure._autocast_active()):
        return None
    planner = current_reply_planner(decoder)
    if type(planner) is not ReplyExecutionPlanner or not planner.private_allowed():
        return None
    if not ultra:
        domain = basic_generation_domain(decoder)
        if domain is None or domain._connected_rng_bank is not None or domain._learning_step is not None:
            return None
    pager = decoder._working_pager()
    if pager is None:
        return None
    controller = planner.controller
    review = controller._authority_revision
    if getattr(controller, "_portable_lookahead_review", None) == review:
        return None
    draft = byte_proposal(window, boundary, remaining)
    if not draft or int(pick.item()) != draft[0]:
        return None
    code = pure._code(decoder, device_modes=modes)
    if code is None:
        return None
    with controller._lock:
        if controller._authority_revision != review or getattr(controller, "_portable_lookahead_review", None) == review:
            return None
        controller._portable_lookahead_review = review

    def build(proposal):
        return NativeLookaheadRound(decoder, window, cue, cache, proposal, planner.private_stopped,
            reserve=pager.resource_policy.reserve_ram, ultra=ultra)

    def measure(proposal):
        device = _device(window.device)
        if device != "cpu": _sync(device)
        start = time.perf_counter_ns()
        candidate = build(proposal)
        try:
            row = candidate.rows[0]
            fence_started = time.perf_counter_ns()
            if device != "cpu": _sync(device)
            reference_ns = row.forward_ns + time.perf_counter_ns() - fence_started
            proof_started = time.perf_counter_ns()
            proof = tuple(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
                          for value in (row.logits, row.state))
            overhead = time.perf_counter_ns() - proof_started
        finally:
            candidate.close()
        elapsed = reference_ns if len(proposal) == 1 else time.perf_counter_ns() - start - overhead
        return elapsed, proof, candidate._mini_source_reuse

    try:
        shared_sources = None
        for _ in range(2):
            before, first, _reference_mode = measure(draft[:1])
            staged, checked, mode = measure(draft)
            after, last, _reference_mode = measure(draft[:1])
            if first != checked or first != last or not 0 < 100 * staged < 95 * min(before, after):
                return None
            if shared_sources is not None and mode is not shared_sources:
                return None
            shared_sources = mode
        if (planner.private_allowed() and controller._authority_revision == review
                and pure._code(decoder, device_modes=modes) == code):
            prepared = build(draft)
            if prepared._mini_source_reuse is not shared_sources:
                # A declined grant must not inherit a different variant's win.
                prepared.close()
                return None
            prepared.code = code
            return prepared
        return None
    except (ValueError, NeuralStateResourcePause, UltraTemporalPause, WorkingAttentionCancelled, InterruptedError) as error:
        if getattr(error, "retirement_owner", None) is not None:
            raise
        return None
