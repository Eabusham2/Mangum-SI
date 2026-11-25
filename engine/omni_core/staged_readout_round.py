"""Genuine standalone Standard proposal-prefix readouts, not a new decoder.

The Standard generation owner may select only measured complete-operation
winners. The round never
samples, invokes a world callback, decides to accept a draft, or grants a copied
trial authority. Each delivered target still needs the original loop's
record_forward/commit before the unchanged native sampler is called.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import threading
from types import MappingProxyType
import weakref


_STAGED_METADATA = ("last_region_activity", "last_expert_activation", "last_expert_execution",
    "last_generation_layer_loop", "last_generation_neural_state")
_MEASURED_LOOKUP = "_native_measured_standard_lookup"
_SHARED_LOOKUP = "_native_standard_lookup_plan"


def _withdraw_lookup_profile(decoder, profile):
    attrs = vars(decoder)
    if attrs.get(_MEASURED_LOOKUP) is profile: attrs.pop(_MEASURED_LOOKUP)


class _PromiseRelease:
    def __init__(self, promise): self.promise = promise
    def release(self): self.promise.close()


class _Stage:
    def __init__(self, *, private):
        self.private = private
        self.request = self.capture = None
        self.frame = self.unattached_activity = None
        self.cache_fork = self.window_promise = None
        self.row = self.cache = self.state = self.logits = self.selected_root = None
        self.metadata = None
        self.qkv_frontend = None
        self.delivered = False


class _NextCacheKeep:
    """Encode one owned child; only the original owner can keep the result."""

    def __init__(self, owner, stage, events):
        self.owner, self.stage, self.events = owner, stage, events
        self.cancel, self.failure = threading.Event(), None
        self.thread = threading.Thread(target=self._run, name="omni-standard-next-keep")
        self.stack = None
        self.stack_bytes = 0
        self.started = self.reported = False

    def admit(self):
        from .staged_readout import retained_readout_promise
        self.stack_bytes = max(8 * 1024 * 1024, threading.stack_size())
        self.stack = retained_readout_promise(self.owner.runtime, self.stack_bytes,
            "Standard overlapped decode worker stack")

    def _stopped(self):
        return self.cancel.is_set() or any(event.is_set() for event in self.events)

    def _run(self):
        import torch
        from .staged_readout import _graph_signature
        try:
            with torch.no_grad(), self.stage.request.invocation.activate():
                if self._stopped(): return
                if _graph_signature(self.stage.request.decoder) != self.owner.graph:
                    raise ValueError("asynchronous keep has different native execution controls")
                self.owner._append(self.stage.request, self.stage, stopped=self._stopped)
                if not self._stopped():
                    self.stage.logits = self.stage.row.finish()
        except BaseException as error:
            self.failure = error

    def start(self):
        if self.owner.stopped():
            self.cancel.set()
            return
        if self.stack is None or threading.stack_size() > self.stack_bytes:
            self.failure = RuntimeError("asynchronous keep lost its original worker stack budget")
            return
        try:
            self.thread.start()
        except (OSError, RuntimeError) as error:
            self.failure = error
        else:
            self.started = True

    def _report(self, error):
        # The round remains the worker/stack owner until its own close
        # acknowledges. An inner cleanup owner is still named by the cause.
        if self.owner.stopped() and not isinstance(error, InterruptedError):
            stop = InterruptedError("asynchronous keep stopped during retirement")
            stop.cleanup_error = error
            error = stop
        if getattr(error, "staged_retirement_owner", None) is None:
            error.staged_retirement_owner = self.owner
        return error

    def join(self, *, keep):
        if not keep:
            self.cancel.set()
        if self.started:
            self.thread.join()
            self.started = False
        if self.stack is not None:
            try:
                self.stack.close()
            except BaseException as cleanup:
                if isinstance(self.failure, InterruptedError):
                    self.failure.cleanup_error = cleanup
                    raise self._report(self.failure) from cleanup
                reported = self._report(cleanup)
                if reported is cleanup:
                    raise
                raise reported from cleanup
            self.stack = None
        failure = self.failure
        if failure is not None and not self.reported:
            from .standard_regional import StandardRegionalCleanupError
            if (isinstance(failure, StandardRegionalCleanupError) or any(getattr(failure, field, None) is not None
                    for field in ("retirement_owner", "staged_retirement_owner", "cleanup_retirement_owner",
                        "prefill_retirement_owner", "cleanup_error", "staged_cleanup_error"))):
                self.reported = True
                raise self._report(failure)
        return keep and not self._stopped() and self.failure is None and self.stage.logits is not None


def _proposal_tree(tokens, parents, vocabulary, window, limit, *, all_bytes=False):
    """Compile TensorFold-style draft parents into ordered native row edges."""
    from .native_draft_lookup import MAX_COMPETITORS, MAX_DEPTH
    if (type(tokens) is not tuple or type(parents) is not tuple or len(tokens) != len(parents)
            or not 1 <= len(tokens) <= (256 if all_bytes else MAX_COMPETITORS * MAX_DEPTH)):
        raise ValueError("staged Standard tree needs bounded draft nodes and parents")
    if all_bytes and (any(type(token) is not int or not 3 <= token <= 258 for token in tokens)
            or len(set(tokens)) != len(tokens) or any(parent != -1 for parent in parents)):
        raise ValueError("all-byte benchmark requires one layer of distinct literal bytes")
    # A -1 parent is the actual root window, not a synthetic draft token.
    # Repeated sibling tokens cannot win after the first child (TensorFold's
    # acceptPath rule). Never build their unused successors or their subtrees.
    depth, mapped = [0], []
    rows, children = [], [{}]
    for index, (token, parent) in enumerate(zip(tokens, parents)):
        if (type(token) is not int or not 0 <= token < vocabulary
                or type(parent) is not int or not -1 <= parent < index):
            raise ValueError("staged Standard tree needs valid parent-before-child token nodes")
        previous = 0 if parent < 0 else mapped[parent]
        if previous is None or token in children[previous]:
            mapped.append(None)
            continue
        length = depth[previous] + 1
        if length > MAX_DEPTH or window + length > limit:
            raise ValueError("staged Standard tree cannot exceed its original proposal-prefix window")
        row = len(rows) + 1
        children[previous][token] = row
        rows.append((previous, token))
        children.append({})
        depth.append(length)
        mapped.append(row)
    return tuple(rows), tuple(MappingProxyType(group) for group in children)


def _sibling_groups(children):
    """Group real children by parent, reindexing only the private batch arm."""
    order, groups, mapped = [0], [], {0: 0}
    for parent in order:
        edges = children[parent]
        if edges:
            groups.append((mapped[parent], tuple(edges)))
            for child in edges.values():
                mapped[child] = len(order)
                order.append(child)
    return groups, tuple(MappingProxyType({token: mapped[child] for token, child in children[row].items()})
                         for row in order)


def _shared_lookup_tree(paths):
    """One verified row per distinct proposal prefix, in original offer order."""
    tokens, parents, edges = [], [], {}
    for path in paths:
        parent = -1
        for token in path:
            edge = parent, token
            row = edges.get(edge)
            if row is None:
                row = edges[edge] = len(tokens)
                tokens.append(token)
                parents.append(parent)
            parent = row
    return tuple(tokens), tuple(parents)


def _tree_profile_depth(parents):
    from .native_draft_lookup import MAX_COMPETITORS, MAX_DEPTH
    if type(parents) is not tuple or not 2 <= len(parents) <= MAX_COMPETITORS * MAX_DEPTH:
        return 0
    levels = []
    for index, parent in enumerate(parents):
        if type(parent) is not int or not -1 <= parent < index:
            return 0
        levels.append(1 if parent < 0 else levels[parent] + 1)
    depth = max(levels)
    return depth if depth < len(parents) and depth <= MAX_DEPTH else 0


def _expected_draws(rates, terminal=False):
    expected = reach = 1.
    for index, rate in enumerate(rates):
        if rate is None or terminal and index == len(rates) - 1:
            break
        reach *= rate
        expected += reach
    return expected


class _SharedLookupPlan:
    """RCC-owned proposal data only, borrowed by exact Auto legs and one live request."""

    def __init__(self, request, source, auto, review, revision, frontier, remaining, context):
        from .standard_regional_tensor_read import _binding
        self.origin, self.source, self.auto = weakref.ref(request), weakref.ref(source), weakref.ref(auto)
        self.review, self.revision, self.thread = id(review), revision, threading.get_ident()
        self.frontier, self.remaining, self.context = frontier, remaining, context
        self.bindings = _binding(request.window), None if request.cue is None else _binding(request.cue)
        self.offers, self.promise, self.profile = (), None, None
        self.profile_revision, self.spent = None, False

    def borrow(self, request, *, frontier, remaining, context, arm, depth, pricing):
        from .standard_regional_generation import ACTIVITY_FIELD
        from .standard_regional_tensor_read import _binding
        origin, source, auto = self.origin(), self.source(), self.auto()
        if (self.spent or self.promise is None or origin is None or source is None or auto is None
                or threading.get_ident() != self.thread or origin.closed or origin.running or origin.done
                or auto._closed or auto._cancel.is_set() or id(auto._review) != self.review
                or auto._authority_revision != self.revision
                or request.decoder is not origin.decoder or request.window is not origin.window
                or request.cue is not origin.cue or request.signature != origin.signature or request.cache is not None
                or (frontier, remaining, context) != (self.frontier, self.remaining, self.context)
                or self.bindings != (_binding(request.window), None if request.cue is None else _binding(request.cue))):
            return None
        root = origin.invocation.state_for(origin.decoder).get(ACTIVITY_FIELD)
        if root is None or root.closed or root.source is not source or root.pending is not None or root.cycle:
            return None
        if pricing is None:
            if self.profile is not None or not auto._active or request.invocation is origin.invocation: return None
        elif (request is not origin or pricing is not self.profile
                or pricing._revision != self.profile_revision):
            return None
        return next(((tokens, parents) for count, tokens, parents in self.offers
            if count == depth and ("chain" if parents is None else "tree") == arm), None)

    def close(self):
        if self.promise is not None:
            self.promise.close()
            self.promise = None
        request = self.origin()
        if request is not None and self.profile is not None and not self.spent:
            _withdraw_lookup_profile(request.decoder, self.profile)
        self.offers, self.profile, self.spent = (), None, True

    def __reduce__(self): raise TypeError("shared proposal plans cannot outlive their request")


class StandardLookupPricing:
    """Private calibration for one Standard owner, geometry and drafter context.

    Only a research caller that compared real serial and staged completions
    can record a bracket. Do not retain prompt IDs, live state, or forecasts.
    Like TensorFold's lanes/depth.zig, discount deeper hits by the probability
    of reaching them and require a margin over original plain decode. Omni
    has no qualified unmeasured depths, so there is no speculative probe here.
    """

    __slots__ = ("_owner", "_signature", "_width", "_device", "_context", "_thread",
        "_rates", "_costs", "_tree_prices", "_held_depth", "_retained", "_live_sampling",
        "_revision", "_shared_only", "_async_one", "_fitted_gpu_costs", "_batched_qkv", "_batched_graph")

    def __init__(self, request, *, drafter_context_tokens=None, live_sampling=None, asynchronous=False):
        """Bind live evidence to (temperature, top-k, noise, seed, printable-only)."""
        from math import isfinite
        from .generation_forward import NativeForwardRequest
        from .native_draft_lookup import MAX_DEPTH, MAX_WINDOW
        if type(request) is not NativeForwardRequest or type(asynchronous) is not bool:
            raise TypeError("staged pricing requires a real native request")
        if drafter_context_tokens is not None and (type(drafter_context_tokens) is not int
                or not 3 <= drafter_context_tokens <= MAX_WINDOW):
            raise ValueError("staged pricing needs a bounded drafter context")
        if live_sampling is not None and (type(live_sampling) is not tuple or len(live_sampling) != 5
                or type(live_sampling[0]) is not float or not isfinite(live_sampling[0])
                or type(live_sampling[1]) is not int
                or type(live_sampling[2]) is not float or not isfinite(live_sampling[2])
                or type(live_sampling[3]) is not int or type(live_sampling[4]) is not bool):
            raise ValueError("staged live pricing needs its measured sampler")
        self._owner = weakref.ref(request.decoder)
        self._signature, self._width = request.signature, request.window.shape[1]
        self._device, self._context = request.window.device, drafter_context_tokens
        self._retained, self._live_sampling, self._revision = request.cache is not None, live_sampling, 0
        self._thread = threading.get_ident()
        # Changing lookup depth can change the strongest full-copy path.
        # Do not use deeper trials as acceptance evidence for shorter ones.
        self._rates = tuple([None] * depth for depth in range(1, MAX_DEPTH + 1))
        self._costs = [None] * MAX_DEPTH
        self._tree_prices = [None] * MAX_DEPTH
        self._held_depth = 0
        self._shared_only = False
        self._async_one = asynchronous
        self._fitted_gpu_costs = {}
        self._batched_qkv = False
        self._batched_graph = None

    def _matches(self, request):
        return (threading.get_ident() == self._thread and self._owner() is request.decoder
            and request.signature == self._signature and request.window.shape[1] == self._width
            and request.window.device == self._device and (request.cache is not None) == self._retained)

    def record_verified(self, request, *, depth, accepted, plain_before_ns, staged_ns, plain_after_ns,
                        drafter_context_tokens=None, verifier="chain", verifier_shape=None, asynchronous=False):
        """Observe a checked, nonterminal round through correction/bonus and retirement.

        The two original plain legs must each cover the same accepted+1
        actual draws, checked including the final corrective/bonus draw.
        Interrupted/divergent-without-correction trials are not observations.
        The measured lookup suffix must also match this profile's suffix.
        Trees are priced separately by their exact shared parent structure.
        """
        from .generation_forward import NativeForwardRequest
        from .native_draft_lookup import MAX_WINDOW
        if (type(request) is not NativeForwardRequest
                or type(depth) is not int or not 1 <= depth <= len(self._rates)
                or type(accepted) is not int or not 0 <= accepted <= depth
                or type(verifier) is not str or verifier not in ("chain", "tree")
                or type(asynchronous) is not bool or asynchronous and (depth != 1 or verifier != "chain")
                or verifier == "chain" and verifier_shape is not None
                or verifier == "tree" and _tree_profile_depth(verifier_shape) != depth
                or drafter_context_tokens is not None and (type(drafter_context_tokens) is not int
                    or not 3 <= drafter_context_tokens <= MAX_WINDOW)
                or any(type(ns) is not int or not 0 < ns <= (1 << 63) - 1
                    for ns in (plain_before_ns, staged_ns, plain_after_ns))):
            raise ValueError("staged pricing needs bounded complete round observations")
        if (drafter_context_tokens != self._context or asynchronous != self._async_one
                or not self._matches(request) or not request.owner_unchanged()):
            return False
        # Update only depths that the actual target attempted. A failure at
        # depth one is not evidence about conditional acceptance at depth two.
        at = depth - 1
        if verifier == "tree":
            tree = self._tree_prices[at]
            rates, price = (tree[1:] if tree is not None and tree[0] == verifier_shape else ([None] * depth, None))
        else:
            rates, price = self._rates[at], self._costs[at]
        for at in range(min(accepted + 1, depth)):
            hit = float(at < accepted)
            rate = rates[at]
            rates[at] = hit if rate is None else rate + .15 * (hit - rate)
        plain_ns = min(plain_before_ns, plain_after_ns)
        plain = plain_ns / (accepted + 1)
        won = 100 * plain_ns > 105 * staged_ns
        if price is None:
            price = plain, float(staged_ns), int(won)
        else:
            before, cost, wins = price
            # Withdrawal is immediate on a losing observation. Require two
            # new actual wins before offering that depth again.
            price = (before + .2 * (plain - before),
                cost + .2 * (staged_ns - cost), min(wins + 1, 2) if won else 0)
        if verifier == "tree":
            self._tree_prices[depth - 1] = verifier_shape, rates, price
        else:
            self._costs[depth - 1] = price
        self._revision += 1
        if self._live_sampling is not None and self._select_verifier(request, len(self._rates)) is not None:
            # Invocation-local requests are never retained by this profile.
            # A later loss withdraws this same object's depth immediately.
            setattr(request.decoder, _MEASURED_LOOKUP, self)
        return True

    def _affordable_depth(self, request, limit, *, terminal=False):
        if not self._matches(request):
            return 0
        best, margin, held_gain = 0, 1.05, 0.
        for at in range(limit):
            price = self._costs[at]
            if price is None or price[2] < 2:
                continue
            relative_gain = _expected_draws(self._rates[at], terminal and at + 1 == limit) * price[0] / price[1]
            if at + 1 == self._held_depth and relative_gain > 1.05:
                held_gain = relative_gain
            if relative_gain > margin:
                best, margin = at + 1, relative_gain
        # TensorFold bestRows: a competing draft must beat the held depth by
        # a margin, but an ineligible or losing hold cannot delay plain decode.
        if held_gain and margin < held_gain * 1.05:
            return self._held_depth
        return best

    def _select_verifier(self, request, limit, verifier=None):
        if not self._matches(request):
            return None
        chain = self._affordable_depth(request, limit) if verifier != "tree" else 0
        best, latency = None, float("inf")
        if chain:
            best = "chain", chain, None
            latency = self._costs[chain - 1][1] / _expected_draws(self._rates[chain - 1])
        if verifier != "chain":
            for index in range(limit):
                tree = self._tree_prices[index]
                if tree is None:
                    continue
                shape, rates, (plain, cost, wins) = tree
                per_draw = cost / _expected_draws(rates)
                # A tree must first beat serial target decode. Do not trade
                # away a qualified chain on a noisy tie between verifiers.
                if wins >= 2 and per_draw * 1.05 < min(plain, latency):
                    best, latency = ("tree", index + 1, shape), per_draw
        return best


class StandardReadoutRound:
    """Issuer-owned speculative states with an exact accepted-prefix handoff."""

    @staticmethod
    def _matches_retained_root(request, activity):
        from .model import _DecoderInferenceCache
        cache, root, source = request.cache, activity.history._root, activity.source
        return (type(cache) is _DecoderInferenceCache and root is not None and source is not None
                and root.exact_binding is None and root.cycle == activity.cycle
                and cache.signature == request.signature and cache.length + 1 == request.window.shape[1]
                and root.source_frontier == cache.length and root.cue_sha == source.cue_sha
                and root.records == source.records[:-1])

    def _retained_cache_proof(self):
        from types import SimpleNamespace
        from .connected_prefix_bank import StageOps
        from .model import _AttentionInferenceCache, _WorkspaceInferenceChunk
        from .standard_regional_tensor_read import standard_source_read_fence
        from .staged_readout import retained_readout_promise
        cache = self._initial_cache

        @contextmanager
        def reserve_ram(size, purpose):
            promise = retained_readout_promise(self.runtime, size, purpose)
            try:
                yield
            finally:
                promise.close()

        # Use the same byte/immutable-page proof as exact prefix reuse, with
        # the original Standard scope paying for it. The retained cache is
        # never passed to a draft forward or taken from the caller.
        scope = SimpleNamespace(policy=SimpleNamespace(reserve_ram=reserve_ram),
            pager=self.original.decoder._working_pager())
        def bindings():
            if (type(cache.workspace) is not list or type(cache.attention) is not list
                    or any(type(chunk) is not _WorkspaceInferenceChunk for chunk in cache.workspace)
                    or any(type(layer) is not _AttentionInferenceCache for layer in cache.attention)):
                raise ValueError("staged retained cache has an unknown original layout")
            return (cache.length, cache.signature, id(cache.workspace), id(cache.attention),
                tuple((id(chunk), id(chunk.queries), id(chunk.mass), id(chunk.weighted_values))
                    for chunk in cache.workspace),
                tuple((id(layer), id(layer.key), id(layer.value)) for layer in cache.attention),
                tuple(map(id, (cache.hidden_sum, cache.memory_hidden, cache.neural_state))))

        structure = bindings()
        statistics = (cache.hidden_sum, cache.memory_hidden, cache.neural_state)
        with standard_source_read_fence(value for value in statistics if value is not None):
            stats = tuple(self.runtime.source_digest(value) for value in statistics)
            proof = StageOps.proof(scope, cache)
            if (stats != tuple(self.runtime.source_digest(value) for value in statistics)
                    or bindings() != structure):
                raise ValueError("staged original cached sufficient statistics changed during proof")
        return structure, stats, proof

    @classmethod
    def from_tree(cls, request, tokens, parents, *, stop_event, batched_qkv=False, _benchmark_all_bytes=False):
        """Research entry for multiple proposals from the same true prefix.

        Draft parents are zero-based, or -1 for the original request. The
        caller still commits the delivered target, samples on its original
        frontier, and asks only for that resulting full prefix. A missing
        child is a correction/ordinary fallback boundary, not acceptance of
        a different draft. Close the round to retire all private siblings.
        """
        from .generation_forward import NativeForwardRequest
        if (type(request) is not NativeForwardRequest or type(stop_event) is not threading.Event
                or type(parents) is not tuple):
            raise ValueError("staged Standard tree requires its bounded parents and original Stop")
        return cls(request, tokens, stop_event.is_set, _draft_parents=parents,
                   _batched_qkv=batched_qkv, _benchmark_all_bytes=_benchmark_all_bytes)

    @classmethod
    def from_lookup(cls, request, *, depth, stop_event, stop_after_eos=False,
                    text_boundary=None, remaining_tokens=None, pricing=None, drafter_context_tokens=None,
                    verifier=None, _shared_plan=None, asynchronous=None, _async_cancel=None, batched_qkv=None):
        """Offer a current-source chain or shared tree, never accept it.

        The caller must still commit each actual target, sample once, and
        discard the remaining round on a mismatch. Only callers that end on
        an accepted native text EOS may set ``stop_after_eos``; raw callers
        can still request a readout after the EOS proposal. A native text
        caller may supply its actual output boundary (not a prompt scan) and
        finite remaining budget to prune impossible proposals. If the chain
        fills that caller-owned budget, the round still verifies its last
        draw but does not prepare a successor that the caller cannot consume.
        None means unbounded native sampling, which uses four per draw.
        Optional private pricing grants only a measured useful draft depth;
        zero leaves the original request untouched for ordinary verification.
        A tree never inherits a chain's cost grant. Without pricing the
        explicit verifier selects a research arm, defaulting to the chain.
        Overlapped one-step keep has its own measured profile and is never
        added to a qualified synchronous verifier implicitly.
        An explicit drafter context limits only the lookup suffix. Source
        validation, capacity and the verifier still use the full target.
        """
        import torch
        from .generation_forward import NativeForwardRequest
        from .generation_invocation import current_generation_invocation
        from .native_draft_lookup import (MAX_DEPTH, MAX_WINDOW, NATIVE_VOCABULARY, _walk_text_lookup,
            lookup_competitors, text_lookup_frontier)
        from .reply_execution_planner import ReplyControlFlags
        from .standard_regional_generation import ACTIVITY_FIELD, StandardGenerationActivity
        from .standard_regional_tensor_read import standard_source_read_fence
        from .staged_readout import STAGED_HOME_TYPES, _graph_signature, retained_readout_promise
        if (type(request) is not NativeForwardRequest
                or stop_event is not None and type(stop_event) not in (threading.Event, ReplyControlFlags)
                or type(depth) is not int or not 1 <= depth <= MAX_DEPTH or type(stop_after_eos) is not bool
                or verifier is not None and (type(verifier) is not str or verifier not in ("chain", "tree"))
                or batched_qkv is not None and type(batched_qkv) is not bool
                or asynchronous is not None and type(asynchronous) is not bool
                or _async_cancel is not None and type(_async_cancel) is not threading.Event
                or pricing is not None and type(pricing) is not StandardLookupPricing
                or _shared_plan is not None and (type(_shared_plan) is not _SharedLookupPlan or pricing is not None)
                or drafter_context_tokens is not None and (type(drafter_context_tokens) is not int
                    or not 3 <= drafter_context_tokens <= MAX_WINDOW)
                or remaining_tokens is not None and (text_boundary is None or type(remaining_tokens) is not int
                    or remaining_tokens < 1)):
            raise ValueError("staged lookup needs its original request and bounded depth/Stop")
        if type(stop_event) is ReplyControlFlags:
            quiet = stop_event.session.self_wait_requested
            if (stop_event.brain.decoder is not request.decoder or not stop_event.current()
                    or type(quiet) is not threading.Event):
                return None
            def stopped():
                return (stop_event.is_set() or stop_event.session.self_wait_requested is not quiet
                        or quiet.is_set() or _async_cancel is not None and _async_cancel.is_set())
        else:
            stopped = (lambda: False) if stop_event is None else stop_event.is_set
        arm, priced_shape = verifier or "chain", None
        if pricing is not None:
            if asynchronous is None:
                asynchronous = pricing._async_one
            elif asynchronous != pricing._async_one:
                return None
            if drafter_context_tokens is None:
                drafter_context_tokens = pricing._context
            elif drafter_context_tokens != pricing._context:
                return None  # Another proposer window has no qualified cost/acceptance profile.
        frame, decoder, window, cue = request.invocation, request.decoder, request.window, request.cue
        if pricing is not None:
            if batched_qkv is not None and batched_qkv != pricing._batched_qkv:
                return None
            batched_qkv = pricing._batched_qkv
        if batched_qkv:
            from .staged_qkv_batch import batched_tree_available
            if asynchronous or not batched_tree_available(request): return None
        retained = request.cache
        if asynchronous:
            # The worker sees only its owned, immutable input and native
            # Events. No reply callback/implicit world scope crosses threads.
            if arm != "chain" or window.device.type != "cpu" or decoder._working_pager() is not None:
                return None
            depth = 1
        if (current_generation_invocation() is not frame or not request.use_cache
                or request.running or request.done or request.closed
                or request.layer_loop is not None
                or request.prefix_coordinates not in (None, (0, 0, None))
                or type(window) is not torch.Tensor or window.device.type not in STAGED_HOME_TYPES
                or window.dtype != torch.long or not window.is_contiguous()
                or window.ndim != 2 or window.shape[0] != 1 or window.shape[1] < 3
                or drafter_context_tokens is None and window.shape[1] > MAX_WINDOW
                or pricing is None and window.shape[1] + depth > decoder.config.max_seq_len
                or decoder.language_head.out_features != NATIVE_VOCABULARY):
            return None
        state = frame.state_for(decoder)
        activity = state.get(ACTIVITY_FIELD)
        if (type(activity) is not StandardGenerationActivity or activity.closed or activity.cycle
                or activity.root() is not decoder or activity.binding is not None or activity.pending is not None
                or retained is None and activity.history._root is not None
                or retained is not None and not cls._matches_retained_root(request, activity)):
            return None
        source = activity.source
        if (source is None or source.window is not window or source.window_start or source.exact_count
                or source.exact_binding is not None or source.generated_length != window.shape[1]
                or source.cue is not cue):
            return None
        if pricing is not None:
            # Plain remains the caller's real target path. Reserve a row for
            # its corrective/bonus pick; do not manufacture a response cap or
            # shorten the context even if the optional draft would not fit.
            if stopped(): raise InterruptedError("staged lookup stopped before source read")
            limit = min(depth, decoder.config.max_seq_len - window.shape[1])
            if remaining_tokens is not None:
                limit = min(limit, remaining_tokens - 1)
            lease = pricing._select_verifier(request, limit, verifier)
            if lease is None:
                return None
            arm, depth, priced_shape = lease
        graph = _graph_signature(decoder)
        if (graph is None or not request.owner_unchanged()
                or pricing is not None and batched_qkv and graph != pricing._batched_graph):
            return None
        if stopped(): raise InterruptedError("staged lookup stopped before source read")
        frontier = None if text_boundary is None else text_lookup_frontier(text_boundary)
        if text_boundary is not None and frontier is None:
            return None
        share = _shared_plan
        if pricing is not None and pricing._shared_only:
            share = vars(request).get(_SHARED_LOOKUP)
            if type(share) is not _SharedLookupPlan: return None
        if share is not None and not stop_after_eos: return None

        def still_current():
            return (current_generation_invocation() is frame and frame.state_for(decoder) is state
                    and state.get(ACTIVITY_FIELD) is activity
                    and activity.source is source and request.window is window and not activity.closed
                    and activity.pending is None and not activity.cycle
                    and (activity.history._root is None if retained is None else cls._matches_retained_root(request, activity))
                    and request.prefix_coordinates in (None, (0, 0, None)) and request.layer_loop is None
                    and request.use_cache and request.cache is retained and request.cue is cue
                    and source.cue is cue and not request.running
                    and not request.done and not request.closed)

        parents = None
        with standard_source_read_fence((window,) if cue is None else (window, cue)):
            source.validate()
            # Python IDs/list/tuple, fixed-width transient copy and bounded
            # votes. This promise is only for lookup; round ownership starts
            # later through the original staged constructor and its own RCC.
            width = min(int(window.shape[1]), drafter_context_tokens or MAX_WINDOW)
            # At most three paths of eight native masks, each no larger
            # than the byte vocabulary. The original lookup envelope stays
            # unchanged for callers with no grammar.
            grammar_bytes = 0 if frontier is None else 32768 + 3 * depth * 3072
            promise = (retained_readout_promise(activity.runtime, 65536 + 96 * width + grammar_bytes,
                "Standard private current-token lookup scratch") if share is None else None)
            original_error = None
            try:
                if stopped(): raise InterruptedError("staged lookup stopped before proposals")
                if not still_current(): raise ValueError("staged lookup lost its original request source")
                source.validate()
                if share is not None:
                    offer = share.borrow(request, frontier=frontier, remaining=remaining_tokens,
                        context=drafter_context_tokens, arm=arm, depth=depth, pricing=pricing)
                    if offer is None: return None
                    proposal, parents = offer
                else:
                    tokens = window[0] if width == window.shape[1] else window[0, -width:]
                    choices = lookup_competitors(tuple(tokens.tolist()), vocabulary=NATIVE_VOCABULARY, depth=depth)
                    if arm == "tree":
                        paths = choices
                        if frontier is not None:
                            paths = (tuple(path for path in (
                                _walk_text_lookup((choice,), frontier, remaining_tokens) for choice in choices) if path)
                                if text_lookup_frontier(text_boundary) == frontier else ())
                        # The existing pricing contract covers a correction or
                        # bonus, not a terminal draft without another target row.
                        if any((stop_after_eos and path[-1] == 2)
                                or (remaining_tokens is not None and len(path) == remaining_tokens) for path in paths):
                            paths = ()
                        proposal, parents = _shared_lookup_tree(paths)
                    else:
                        proposal = choices[0] if choices else ()
                        if frontier is not None:
                            proposal = (_walk_text_lookup(choices, frontier, remaining_tokens)
                                if text_lookup_frontier(text_boundary) == frontier else ())
                if stopped(): raise InterruptedError("staged lookup stopped before proposal delivery")
            except BaseException as error:
                original_error = error
                raise
            finally:
                try:
                    if promise is not None: promise.close()
                except BaseException as error:
                    if not isinstance(original_error, InterruptedError): raise
                    try: original_error.cleanup_error, original_error.retirement_owner = error, promise
                    except BaseException: pass
                    raise original_error from error
            if not still_current(): raise ValueError("staged lookup lost its source during retirement")
            source.validate()
        if stopped(): raise InterruptedError("staged lookup stopped before target work")
        if arm == "tree":
            if not _tree_profile_depth(parents) or pricing is not None and parents != priced_shape:
                return None
        elif pricing is not None and proposal:
            # A legal/available proposal may be shorter than the grant, and
            # an accepted EOS has no bonus draw. Never price either as if we
            # were about to consume every row of the nonterminal forecast.
            terminal = stop_after_eos and proposal[-1] == 2
            if pricing._affordable_depth(request, len(proposal), terminal=terminal) != len(proposal):
                return None
        if not proposal or not request.owner_unchanged() or _graph_signature(decoder) != graph:
            return None
        if batched_qkv and (parents is None or len(set(parents)) == len(parents)):
            return None  # No actual siblings to batch.
        if frontier is not None and text_lookup_frontier(text_boundary) != frontier:
            return None
        terminal = arm == "chain" and stop_after_eos and proposal[-1] == 2
        budget = remaining_tokens if arm == "chain" and not terminal and len(proposal) == remaining_tokens else None
        if asynchronous and (arm != "chain" or terminal or budget is not None or len(proposal) != 1):
            return None
        gpu_cost = None if pricing is None else pricing._fitted_gpu_costs.get((arm, depth, parents))
        scope = None
        if gpu_cost is not None:
            if asynchronous or not gpu_cost.current():
                return None
            scope = gpu_cost.replay(stopped)
            if scope is None:
                return None
        promoted = share is not None and pricing is not None
        if promoted:
            if share.borrow(request, frontier=frontier, remaining=remaining_tokens,
                    context=drafter_context_tokens, arm=arm, depth=depth, pricing=pricing) != (proposal, parents):
                return None
            # The first forward closes the request inside the constructor.
            # Transfer profile validity to this round; only the proposal
            # pool's bytes/lease retire with the completed input request.
            share.spent, share.offers = True, ()
        async_events = ()
        if asynchronous:
            if type(stop_event) is ReplyControlFlags:
                if stopped():
                    raise InterruptedError("asynchronous keep lost its actual reply control before admission")
                async_events = (*stop_event.events, quiet)
            elif type(stop_event) is threading.Event:
                async_events = (stop_event,)
            if _async_cancel is not None:
                async_events += (_async_cancel,)
        try:
            with scope.activate() if scope is not None else nullcontext():
                round_ = cls(request, proposal, stopped, _terminal_proposal=terminal,
                    _terminal_budget=budget, _draft_parents=parents, _fork_cached_root=retained is not None,
                    _async_events=async_events if asynchronous else None, _batched_qkv=bool(batched_qkv))
            if scope is not None and not scope.exact():
                round_.close()
                if promoted: _withdraw_lookup_profile(decoder, pricing)
                return None
        except BaseException:
            if promoted: _withdraw_lookup_profile(decoder, pricing)
            raise
        if promoted:
            round_._shared_live_profile = (weakref.ref(decoder), pricing, share.profile_revision,
                share.auto, share.review, share.revision)
        if pricing is not None:
            if arm == "chain": pricing._held_depth = len(proposal)
            round_._pricing_revision = pricing._revision
        return round_

    def __init__(self, request, proposal, stopped, *, _terminal_proposal=False, _terminal_budget=None,
                 _draft_parents=None, _fork_cached_root=False, _async_events=None, _batched_qkv=False,
                 _benchmark_all_bytes=False):
        import torch
        from .generation_forward import NativeForwardRequest
        from .generation_invocation import current_generation_invocation
        from .standard_regional_generation import invocation_activity
        from .staged_readout import admit_staged_device, retained_readout_promise
        if (type(request) is not NativeForwardRequest
                or request.cache is not None and _fork_cached_root is not True):
            # An unqualified root would append into the caller's cache.
            raise ValueError("staged Standard root cannot borrow the caller's retained cache")
        if (type(_batched_qkv) is not bool or type(_benchmark_all_bytes) is not bool
                or _benchmark_all_bytes and not _batched_qkv
                or _batched_qkv and (_draft_parents is None or _async_events is not None)
                or type(proposal) is not tuple or not proposal or not callable(stopped)
                or _draft_parents is None and any(type(token) is not int
                    or not 0 <= token < request.decoder.language_head.out_features for token in proposal)
                or request.invocation is not current_generation_invocation()
                or _draft_parents is None and request.window.shape[1] + len(proposal) > request.decoder.config.max_seq_len
                or _draft_parents is not None and (_terminal_proposal or _terminal_budget is not None)
                or _async_events is not None and (_draft_parents is not None or _terminal_proposal
                    or _terminal_budget is not None or len(proposal) != 1 or type(_async_events) is not tuple
                    or len(_async_events) > 5 or any(type(event) is not threading.Event for event in _async_events))
                or type(_terminal_proposal) is not bool or _terminal_proposal and proposal[-1] != 2
                or _terminal_budget is not None and (type(_terminal_budget) is not int or _terminal_budget != len(proposal))):
            raise ValueError("staged Standard round needs a bounded original proposal-prefix window")
        outputs = request.decoder.language_head.out_features
        if _draft_parents is None:
            # Keep the row selecting/correcting the final proposal and omit
            # only the successor an original terminal caller cannot consume.
            successors = proposal[:-1] if _terminal_proposal or _terminal_budget is not None else proposal
            children = None
        else:
            successors, children = _proposal_tree(proposal, _draft_parents, outputs,
                request.window.shape[1], request.decoder.config.max_seq_len, all_bytes=_benchmark_all_bytes)
        groups = None
        if _batched_qkv:
            from .staged_qkv_batch import batched_tree_available
            groups, children = _sibling_groups(children)
            if (not batched_tree_available(request) or not any(len(tokens) > 1 for _, tokens in groups)
                    or _benchmark_all_bytes and len(groups) != 1):
                raise ValueError("no eligible Standard QKV sibling group")
        activity = invocation_activity(request.decoder)
        source = activity.source
        if (source is None or source.window is not request.window or source.window_start or source.exact_count
                or source.generated_length != request.window.shape[1] or source.cue is not request.cue):
            raise ValueError("staged Standard round does not reinterpret context/side-lane/cue boundaries")
        if _fork_cached_root and not self._matches_retained_root(request, activity):
            raise ValueError("staged Standard round no longer matches the committed cache frontier")
        self.original, self.frame, self.proposal, self.stopped = request, request.invocation, proposal, stopped
        self._cue, self._cue_sha = request.cue, source.cue_sha
        self._initial_cache, self._initial_cache_proof = request.cache, None
        self.thread, self.stages, self.next, self.closed = threading.get_ident(), [], 0, False
        self._tree_children, self._accepted_stage = children, None
        self.verifier, self.verifier_shape = ("chain", None) if children is None else ("tree", _draft_parents)
        self.asynchronous, self._next_keep = _async_events is not None, None
        self._live_pick = None
        self._delivery_busy = self._delivery_failed = self._closing = False
        self.prepared, self.promise, self.retired = None, None, []
        self._uses_qkv_batch = _batched_qkv
        self.batched_qkv_rows = 0
        self._live_cache = self._retiring_live_cache = None
        self.runtime, self.graph = activity.runtime, None
        # Metadata and every retained final target-logit row, not a response
        # token cap. The actual original context/RCC bounds proposal size.
        count = len(successors) + 1
        admit_staged_device(request.decoder, request.window.device, count * outputs * 8)
        self.promise = retained_readout_promise(self.runtime, 8192 + count * (outputs * 8 + 1024),
            "Standard private staged readout round")
        try:
            if self._initial_cache is None:
                self._append(request)
            else:
                self._initial_cache_proof = self._retained_cache_proof()
                if stopped(): raise InterruptedError("staged cached target stopped before its private fork")
                stage = _Stage(private=False)
                self.stages.append(stage)
                stage.cache_fork = self._copy_cache(self._initial_cache)
                forked = NativeForwardRequest(request.decoder, request.window, request.cue,
                    stage.cache_fork.cache, use_cache=True, prefix_coordinates=request.prefix_coordinates)
                self._append(forked, stage)
            self.graph = self.stages[0].capture.graph
            if children is None:
                for token in successors: self._successor(token, defer=self.asynchronous)
            elif groups is None:
                for parent, token in successors: self._successor(token, parent=parent)
            else:
                for parent, tokens in groups:
                    self._batch_siblings(parent, tokens)
            if self.asynchronous:
                self._next_keep = _NextCacheKeep(self, self.stages[1], _async_events)
                self._next_keep.admit()
            elif successors:
                from .staged_readout_projection import PreparedStandardReadouts
                self.prepared = PreparedStandardReadouts([stage.row for stage in self.stages])
            rows = self.stages[:1] if self.asynchronous else self.stages
            for index, stage in enumerate(rows):
                if stopped(): raise InterruptedError("staged target stopped before its original-shaped head")
                with stage.request.invocation.activate(), (
                        self.prepared.activate(index) if self.prepared is not None else nullcontext()):
                    stage.logits = stage.row.finish()
                    self.promise.bind(stage.logits)
            if self.prepared is not None: self.prepared.close(); self.prepared = None
        except BaseException as original_error:
            if _batched_qkv:
                # Unwound sibling frames can still hold the input tensor
                # views. Drop those references before releasing their leases.
                from traceback import clear_frames
                clear_frames(original_error.__traceback__)
            try:
                self.close()
            except BaseException as cleanup:
                # The constructor won't return, so the failure must retain
                # the same partially built round for explicit retry.
                try:
                    original_error.staged_retirement_owner = self
                    original_error.staged_cleanup_error = cleanup
                except BaseException:
                    pass
                raise original_error from cleanup
            raise

    def _batch_siblings(self, parent, tokens):
        from .staged_qkv_batch import _SiblingFrontend
        from .staged_readout_projection import PreparedStandardReadouts
        if len(tokens) == 1:
            self._successor(tokens[0], parent=parent)
            return
        stages = [self._successor(token, parent=parent, defer=True) for token in tokens]
        for stage in stages:
            stage.qkv_frontend = _SiblingFrontend(stage.request, self.graph)
            stage.qkv_frontend.prepare(self.stopped)
        self.prepared = PreparedStandardReadouts(tuple(stage.qkv_frontend for stage in stages), _qkv=True)
        for index, stage in enumerate(stages):
            self._append(stage.request, stage, qkv_index=index)
        self.prepared.close()
        self.prepared = None
        for stage in stages:
            stage.qkv_frontend.close()
            stage.qkv_frontend = None
        self.batched_qkv_rows += len(stages)

    def _append(self, request, stage=None, *, stopped=None, qkv_index=None):
        from .native_core_paging import suppress_router_transmission_observation
        from .staged_readout import StandardReadoutCapture, DeferredReadout
        if stage is None:
            stage = _Stage(private=False)
            self.stages.append(stage)
        if stage.private:
            stage.request = request
        stopped = self.stopped if stopped is None else stopped
        with request.invocation.activate():
            record = None if stage.private else request.invocation.state_for(request.decoder)
            before = None if record is None else {name: record[name] for name in _STAGED_METADATA if name in record}
            try:
                stage.capture = StandardReadoutCapture(request)
                # A declined root capture has not adopted the caller's request.
                stage.request = request
                with stage.capture.activate(), suppress_router_transmission_observation():
                    if qkv_index is None:
                        request.run(stopped)
                    else:
                        calls = self.prepared.qkv_calls
                        with stage.qkv_frontend.activate(), self.prepared.activate(qkv_index):
                            request.run(stopped)
                        if request.error is None and (not stage.qkv_frontend.used
                                or self.prepared.qkv_calls != calls + len(self.prepared.tiles)):
                            raise ValueError("staged sibling did not consume its exact QKV batch")
                stage.row, stage.cache, stage.state = request.take()
                if type(stage.row) is not DeferredReadout:
                    stage.row = None
                    raise ValueError("staged target lost its actual native readout carrier")
                stage.selected_root = stage.row.trial.candidate
                if stage.cache_fork is not None: stage.cache_fork.cache = stage.cache
                if record is not None:
                    stage.metadata = {name: record[name] for name in _STAGED_METADATA if name in record}
                request.close()
            finally:
                # The root borrows the caller's actual activity owner, unlike
                # child frames. The last-readout metadata isn't published yet.
                if record is not None:
                    for name in _STAGED_METADATA:
                        if name in before: record[name] = before[name]
                        else: record.pop(name, None)

    def _copy_cache(self, cache):
        import torch
        from .cached_activity_snapshot import fork_decoder_cache
        from .model import _DecoderInferenceCache, _AttentionInferenceCache, _WorkspaceInferenceChunk
        from .working_attention_paging import PagedTensorSequence, SavedActivityTensor
        from .staged_readout import STAGED_HOME_TYPES, admit_staged_device, retained_readout_promise
        runtime = self.runtime
        metadata = None
        def reserve_metadata(size):
            nonlocal metadata
            metadata = retained_readout_promise(runtime, size, "Standard staged COW cache containers")
            return _PromiseRelease(metadata)
        def tensor(value):
            if type(value) is not torch.Tensor or value.device.type not in STAGED_HOME_TYPES:
                raise ValueError("staged Standard COW requires its original supported cache tensors")
            size = value.numel() * value.element_size()
            admit_staged_device(self.original.decoder, value.device, size)
            promise = retained_readout_promise(runtime, size,
                "Standard staged COW sufficient statistic")
            try:
                copied = value.detach().clone()
                promise.bind(copied)
                if metadata is not None: metadata.bind(copied)
                return copied, _PromiseRelease(promise)
            except BaseException:
                promise.close()
                raise
        return fork_decoder_cache(cache,
            activity=lambda value: value.fork() if type(value) in (PagedTensorSequence, SavedActivityTensor) else None,
            tensor=tensor, workspace=_WorkspaceInferenceChunk, attention=_AttentionInferenceCache,
            decoder=_DecoderInferenceCache, reserve_metadata=reserve_metadata)

    def _successor(self, token, *, parent=-1, defer=False):
        import torch
        from .generation_invocation import GenerationInvocation, GenerationMetadataOwner
        from .generation_forward import NativeForwardRequest
        from .standard_regional_generation import ACTIVITY_FIELD
        from .staged_readout import admit_staged_device, retained_readout_promise
        previous, decoder = self.stages[parent], self.original.decoder
        # Keep one pending owner from the first acquisition, including before
        # there is a request/capture. Do not close a half-built child both here
        # and again in the round's retirement.
        child = _Stage(private=True)
        self.stages.append(child)
        with previous.request.invocation.activate():
            previous.row.require_current()
            activity = child.unattached_activity = previous.capture.activity.fork_pending_unprepared(previous.row.trial)
            owners = tuple((name, node) for name, node in decoder.named_modules() if isinstance(node, GenerationMetadataOwner))
            # Empty genuine frame, followed by ownership transfer. The
            # constructor never copies/forks an unfinished pending trial.
            frame = child.frame = GenerationInvocation(owners, restored={name: {} for name, _node in owners})
            frame.state_for(decoder)[ACTIVITY_FIELD] = activity
            child.unattached_activity = None
            if activity.binding is not None: frame.standard_best_pick_binding = activity.binding
            cache_fork = child.cache_fork = self._copy_cache(previous.cache)
            size = (previous.request.window.numel() + 1) * previous.request.window.element_size()
            admit_staged_device(decoder, previous.request.window.device, size + 8)
            promise = child.window_promise = retained_readout_promise(
                self.runtime, size + 4096, "Standard private proposal-prefix input")
            window = torch.cat((previous.request.window, previous.request.window.new_full((1, 1), token)), dim=1)
            promise.bind(window)
        with frame.activate():
            # TensorFold's retained-path rule: each child keeps the target's
            # original conditioning, not a new or draft-selected input.
            activity.prepare(window, generated_length=int(window.shape[1]), cue=self._cue)
            if self._cue is not None and activity.source.cue_sha != self._cue_sha:
                raise ValueError("staged successor changed its original learned cue bytes")
            request = NativeForwardRequest(decoder, window, self._cue, cache_fork.cache, use_cache=True)
            if defer:
                child.request = request
            else:
                self._append(request, child)
        return child

    def deliver(self, window, *, target_pick=None, cue=None, retained_cache=None):
        """Transfer a real next owner only after its actual predecessor commit.

        Returning these logits is NOT a commit. The original caller must still
        run record_forward (which commits this genuine trial) before sampling.
        A tree caller can supply its already sampled predecessor token to
        locate one child without comparing all siblings' complete windows.
        """
        import torch
        from .generation_invocation import current_generation_invocation
        from .standard_regional_generation import ACTIVITY_FIELD
        from .standard_regional_tensor_read import _binding
        from .staged_readout import _graph_signature
        if (self.closed or self._closing or self._delivery_busy or self._delivery_failed or threading.get_ident() != self.thread
                or current_generation_invocation() is not self.frame
                or self.next >= len(self.stages) or type(window) is not torch.Tensor
                or window.device != self.original.window.device or window.dtype != torch.long):
            raise ValueError("staged target delivery lost its exact original caller boundary")
        if self.stopped(): raise InterruptedError("staged target stopped before delivery")
        previous_index, index = self.next - 1, self.next
        guard = None
        decoder = self.original.decoder
        if self._tree_children is not None and self.next:
            previous_index = self._accepted_stage
            edges = self._tree_children[previous_index]
            if not edges or window.shape != (1, self.stages[previous_index].request.window.shape[1] + 1):
                raise ValueError("staged target has no tree child for its actual prefix")
            guard = _binding(window)
            # Compare the whole prefix with the same native primitive as
            # the chain. Do not run any added tensor operation in an active
            # custom mode, and do not trust a matching last token alone.
            if _graph_signature(decoder) != self.graph:
                raise ValueError("staged target tree lost its actual prefix/source controls")
            if target_pick is None:
                index = next((row for row in edges.values() if torch.equal(window, self.stages[row].request.window)), None)
            else:
                if type(target_pick) is not int:
                    raise ValueError("staged target tree needs the original scalar pick")
                # TensorFold follows the child for the accepted parent's
                # target pick. This is routing only: the full-window and
                # committed predecessor checks below remain authoritative.
                index = edges.get(target_pick)
            if index is None:
                raise ValueError("staged target has no tree child for its actual prefix")
        stage = self.stages[index]
        original, child = self.frame.state_for(decoder), stage.request.invocation.state_for(decoder)
        activity, trial = stage.capture.activity, stage.row.trial
        if guard is None: guard = _binding(window)
        if cue is not self._cue or stage.request.cue is not cue:
            raise ValueError("staged target needs the original learned cue")
        if (not stage.request.owner_unchanged() or _graph_signature(decoder) != self.graph
                or window.shape != stage.request.window.shape or not torch.equal(window, stage.request.window)
                or _binding(window) != guard or trial.closed or trial.committed or activity.closed
                or activity.pending is not trial or trial.owner is not activity.history):
            raise ValueError("staged target no longer matches its actual prefix/source/selected frontier")
        source = activity.source
        if source is not stage.capture.source or source.cue is not cue or source.cue_sha != self._cue_sha:
            raise ValueError("staged target no longer owns its original learned cue bytes")
        source.validate()
        prior = None
        if self.next == 0:
            if original.get(ACTIVITY_FIELD) is not activity:
                raise ValueError("initial staged target changed its original activity owner")
            if (retained_cache is not self._initial_cache or self.original.cache is not self._initial_cache
                    or self._initial_cache is not None and (self.original.closed or self.original.running
                        or self.original.done or self._retained_cache_proof() != self._initial_cache_proof)):
                raise ValueError("initial staged target changed its original retained cache")
        else:
            previous = self.stages[previous_index]
            prior = previous.capture.activity
            if (original.get(ACTIVITY_FIELD) is not prior or not previous.row.trial.committed
                    or not previous.row.trial.closed or prior.history._root is not previous.selected_root
                    or prior.pending is not previous.row.trial or prior.closed
                    or child.get(ACTIVITY_FIELD) is not activity or activity.history._root is not trial.original
                    or prior.binding is not activity.binding or prior.cycle != activity.cycle):
                raise ValueError("staged successor requires its genuinely committed original predecessor")
        self._delivery_busy = True
        try:
            def require_after_retirement():
                # Both cache admission release and predecessor retirement
                # can run real callbacks. Their acknowledgement is not
                # authority to publish the old checked result.
                if self.stopped():
                    raise InterruptedError("staged target stopped during predecessor handoff")
                expected_original = activity if prior is None else prior
                if (current_generation_invocation() is not self.frame
                        or original.get(ACTIVITY_FIELD) is not expected_original or child.get(ACTIVITY_FIELD) is not activity
                        or activity.source is not source or source.window is not stage.request.window
                        or stage.request.cue is not cue or source.cue is not cue or source.cue_sha != self._cue_sha
                        or activity.closed or activity.pending is not trial or trial.owner is not activity.history
                        or trial.source is not source or trial.closed or trial.committed
                        or activity.history._root is not trial.original
                        or not stage.request.owner_unchanged() or _graph_signature(decoder) != self.graph
                        or window.shape != source.window.shape or not torch.equal(window, source.window)
                        or _binding(window) != guard):
                    raise ValueError("staged successor lost its original frame or source during retirement")
                source.validate()
                if prior is None and self._initial_cache is not None:
                    if self.original.cache is not retained_cache or self._retained_cache_proof() != self._initial_cache_proof:
                        raise ValueError("staged original retained cache changed during retirement")
                    if self.stopped(): raise InterruptedError("staged cached target stopped before delivery")

            if stage.cache_fork is not None:
                stage.cache = stage.cache_fork.take()
                stage.cache_fork = None
                require_after_retirement()
            if prior is not None:
                # Keep the child entirely private until the old activity has
                # acknowledged retirement. A partially retired predecessor
                # is not a valid boundary for retry or another delivery.
                self.retired.append(prior)
                prior.close()
                require_after_retirement()
            # A refused handoff keeps the child on the round, not in an
            # extra would-be result tuple on the exception traceback.
            result = stage.logits, stage.cache, stage.state
            if prior is not None:
                for field in _STAGED_METADATA:
                    if field in child: original[field] = child[field]
                original[ACTIVITY_FIELD] = activity
                del child[ACTIVITY_FIELD]
                self.retired.pop()
            elif stage.metadata is not None:
                original.update(stage.metadata)
                stage.metadata = None
            stage.delivered = True
            if self._tree_children is not None: self._accepted_stage = index
            self.next += 1
            stage.logits = stage.cache = None
            return result
        except BaseException as error:
            self._delivery_failed = True
            try: error.staged_retirement_owner = self
            except BaseException: pass
            raise
        finally:
            self._delivery_busy = False

    def generation_accepts_next(self, pick: int) -> bool:
        """Follow TensorFold acceptPath with the real target's sampled pick."""
        if self.closed or not self.next or self.next >= len(self.stages) or type(pick) is not int:
            return False
        if self._tree_children is None:
            accepted = pick == self.proposal[self.next - 1]
            if self._next_keep is not None:
                keep = self._next_keep
                if not keep.join(keep=accepted and not self.stopped()):
                    return False
                if self.stopped() or not keep.stage.request.owner_unchanged():
                    return False
                self.promise.bind(keep.stage.logits)
                self._next_keep = None
            return accepted
        accepted = pick in self._tree_children[self._accepted_stage]
        self._live_pick = pick if accepted else None
        return accepted

    def deliver_to_generation(self, window, *, cue, retained_cache):
        """Only pre-handoff invalidation can fall back to the ordinary owner."""
        profile = vars(self).get("_shared_live_profile")
        if profile is not None:
            decoder, price, revision, authority, review, epoch = profile
            auto, decoder = authority(), decoder()
            if (decoder is None or auto is None or auto._closed or auto._cancel.is_set()
                    or id(auto._review) != review or auto._authority_revision != epoch
                    or price._revision != revision
                    or price._live_sampling is not None and vars(decoder).get(_MEASURED_LOOKUP) is not price):
                return None
        if self.next and (retained_cache is not self._live_cache or retained_cache is None
                or retained_cache.length + 1 != window.shape[1]):
            return None
        if self.next and self._tree_children is not None and self._live_pick is None:
            return None
        try:
            result = self.deliver(window, cue=cue, retained_cache=retained_cache, target_pick=self._live_pick)
        except ValueError:
            if self._delivery_failed:
                raise
            return None
        self._live_cache = result[1]
        self._live_pick = None
        return result

    def start_next_keep(self):
        # Start only *after* the genuine predecessor commit and old-cache
        # retirement. Their source-read fences must not race the other
        # thread's stock Torch dispatch guards. Overlap the unchanged sampler.
        if self.next == 1 and self._next_keep is not None and not self._next_keep.started:
            self._next_keep.start()

    def retire_replaced_cache(self, cache):
        if cache is not None and cache is not self._live_cache:
            self._retiring_live_cache = cache
            cache.close()
            self._retiring_live_cache = None

    def close(self):
        if self.closed: return
        if self._delivery_busy or self._closing:
            raise RuntimeError("staged target retirement cannot reenter its active owner")
        profile = vars(self).pop("_shared_live_profile", None)
        if profile is not None and (decoder := profile[0]()) is not None:
            _withdraw_lookup_profile(decoder, profile[1])
        self._closing = True
        try:
            self._close()
        finally:
            self._closing = False

    def _close(self):
        if self._next_keep is not None:
            self._next_keep.join(keep=False)
            self._next_keep = None
        if self.prepared is not None: self.prepared.close(); self.prepared = None
        for stage in reversed(self.stages):
            stage.logits = None
            if stage.qkv_frontend is not None:
                stage.qkv_frontend.close()
                stage.qkv_frontend = None
            if not stage.delivered:
                # Until take() succeeds the request still owns any produced
                # result. Close that owner before spending its input fork.
                if stage.request is not None and not stage.request.taken:
                    stage.request.close()
                if stage.cache_fork is not None:
                    if stage.cache is stage.cache_fork.cache:
                        # The fork already owns it, including if the cache
                        # closes but a later fork lease refuses retirement.
                        stage.cache = None
                    stage.cache_fork.close()
                    stage.cache_fork = None
                if stage.cache is not None: stage.cache.close(); stage.cache = None
                if stage.private:
                    if stage.frame is not None:
                        stage.frame.close_ultra_activity()
                        stage.frame = None
                    if stage.unattached_activity is not None:
                        stage.unattached_activity.close()
                        stage.unattached_activity = None
                elif stage.capture is not None:
                    row = stage.row if stage.row is not None else stage.capture.row
                    activity = stage.capture.activity
                    if row is not None:
                        trial = row.trial
                    else:
                        # A Stop can occur after the original activity issued
                        # a trial but before the head handed us its carrier.
                        # Retire only the candidate issued by this captured source.
                        trial = activity.pending if stage.capture.entered else None
                        if trial is not None and (trial.source is not stage.capture.source
                                or trial.owner is not activity.history or trial.committed):
                            trial = None
                    if trial is not None:
                        trial.close()
                        if activity.pending is trial: activity.pending = None
                    stage.metadata = None
            if stage.capture is not None: stage.capture.close(); stage.capture = None
            if stage.window_promise is not None: stage.window_promise.close(); stage.window_promise = None
            if stage.request is not None and not stage.request.closed: stage.request.close()
        while self.retired:
            from .standard_regional_generation import ACTIVITY_FIELD
            old = self.retired[0]
            old.close()
            original = self.frame.state_for(self.original.decoder)
            if original.get(ACTIVITY_FIELD) is old: del original[ACTIVITY_FIELD]
            self.retired.pop(0)
        if self.promise is not None: self.promise.close(); self.promise = None
        if self._retiring_live_cache is not None:
            self._retiring_live_cache.close()
            self._retiring_live_cache = None
        self._live_cache = None
        # A closed request still names its input cache. Drop the round's
        # private containers only after every close acknowledgement succeeds;
        # external native cache views remain charged by their promises.
        self.stages.clear()
        if self._uses_qkv_batch:
            from .generation_history import retry_generation_history_cleanup
            retry_generation_history_cleanup()
        self.closed = True

    def __del__(self):
        try: self.close()
        except BaseException: pass

    def __reduce__(self): raise TypeError("staged target ownership is invocation-local")
