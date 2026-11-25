"""Private Auto timing for the original Standard sampler and staged lookup."""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
import struct
import time


_MAX_WIDTH = 64  # Bound optional calibration, never the real target context.
_MAX_DEPTH = 2


class _NoEvidence(Exception):
    pass


class _Stop:
    def __init__(self, event, reply):
        self.event, self.reply = event, reply

    def is_set(self):
        return self.event.is_set() or self.reply is not None and (
            self.reply.is_set() or self.reply.session.self_wait_requested.is_set())

    def require(self):
        if self.is_set():
            raise InterruptedError("Standard private Auto lookup pricing stopped")


def _closed(value, ops, torch):
    if type(value) is torch.Tensor:
        return "tensor", ops._hash_tensor(value)
    if type(value) is dict and all(type(key) is str for key in value):
        return "dict", tuple((key, _closed(value[key], ops, torch)) for key in sorted(value))
    if type(value) in (tuple, list):
        return type(value).__name__, tuple(_closed(part, ops, torch) for part in value)
    if type(value) is float:
        return "float", struct.pack(">d", value)
    if value is None or type(value) in (str, int, bool, bytes):
        return type(value).__name__, value
    raise _NoEvidence("unknown private history value")


class _Trial:
    """Actual independent cache/activity owners; keep them reachable on Stop."""
    def __init__(self):
        self.frame = self.round = self.request = self.cache = self.promise = None
        self.proof_ns = 0
        self.staged_route = ()
        self.device = None

    def close(self):
        for name, method in (("round", "close"), ("request", "close"), ("cache", "close"),
                ("frame", "close_ultra_activity"), ("promise", "close")):
            owner = getattr(self, name)
            if owner is not None:
                getattr(owner, method)()
                setattr(self, name, None)
        if self.device is not None and self.device.type in {"mps", "cuda"}:
            import torch
            if self.device.type == "mps": torch.mps.synchronize()
            else: torch.cuda.synchronize(self.device)
        self.device = None

    def execute(self, original, rng, boundary_values, sampling, remaining, proposal, parents, *,
                depth, drafter_context, staged, stopped, ops, runtime, shared_plan, asynchronous=False,
                fixed_draws=None, batched_qkv=False):
        import torch
        from .generation_forward import NativeForwardRequest
        from .generation_invocation import GenerationInvocation
        from .native_token_sampling import sample_native_token
        from .staged_readout import admit_staged_device, retained_readout_promise
        from .staged_readout_round import StandardReadoutRound
        from .standard_regional_generation import commit_generation_result, invocation_activity
        from .utf8_text_boundary import Utf8TextBoundary

        decoder, origin = original.decoder, original.invocation
        self.device = original.window.device
        stopped.require()
        self.promise = retained_readout_promise(runtime, 65536 + (original.window.numel() + depth) * 32,
            "Standard private Auto lookup calibration scratch")
        self.frame = GenerationInvocation(((origin.names[key], owner) for key, owner in origin.owners.items()),
            restored=origin.metadata_view())
        self.frame.inherit_best_work_branch_from(origin, decoder)
        generator = torch.Generator(device=original.window.device)
        generator.set_state(rng)
        boundary = None
        if boundary_values is not None:
            boundary = Utf8TextBoundary()
            boundary.remaining, boundary.minimum, boundary.maximum, boundary.ended = boundary_values
        window, cue, accepted, receipt, parent = original.window, original.cue, 0, [], -1
        with self.frame.activate():
            activity = invocation_activity(decoder)
            if staged:
                from .fitted_standard_projection import _ACTIVE
                fitted = _ACTIVE.get()
                activity.prepare(window, generated_length=int(window.shape[1]), cue=cue)
                self.request = NativeForwardRequest(decoder, window, cue, None, use_cache=True)
                self.round = StandardReadoutRound.from_lookup(self.request, depth=depth,
                    stop_event=stopped.reply if stopped.reply is not None else stopped.event,
                    stop_after_eos=True, text_boundary=boundary, remaining_tokens=remaining,
                    drafter_context_tokens=drafter_context, verifier="chain" if parents is None else "tree",
                    _shared_plan=shared_plan, asynchronous=asynchronous,
                    **({"batched_qkv": True} if batched_qkv else {}),
                    _async_cancel=stopped.event if asynchronous and stopped.reply is not None else None)
                if self.round is None or self.round.proposal != proposal or self.round.verifier_shape != parents:
                    raise _NoEvidence("private lookup no longer makes the requested proposal")
                if fitted is not None:
                    self.staged_route = tuple(fitted.completed)
            still_matching = True
            for at in range(depth + 1 if fixed_draws is None else fixed_draws):
                stopped.require()
                prior = self.cache
                if self.round is None:
                    activity.prepare(window, generated_length=int(window.shape[1]), cue=cue)
                    self.request = NativeForwardRequest(decoder, window, cue, prior, use_cache=True)
                    self.request.run(stopped.is_set)
                    logits, self.cache, state = self.request.take()
                    signature = self.request.signature
                    self.request.close()
                    self.request = None
                    # Stock Standard returns a new wrapper around the same
                    # workspace/attention lists. It transfers their lifetime
                    # to the new wrapper; do not close its predecessor.
                    if (self.cache is None or self.cache.length != window.shape[1] or self.cache.signature != signature
                            or prior is not None and (self.cache.workspace is not prior.workspace
                                or self.cache.attention is not prior.attention)):
                        raise _NoEvidence("ordinary Standard cache did not keep its original append-only frontier")
                else:
                    result = self.round.deliver_to_generation(window, cue=cue, retained_cache=prior)
                    if result is None:
                        raise _NoEvidence("private lookup stopped before a checked correction")
                    logits, self.cache, state = result
                commit_generation_result(state)
                if self.round is not None:
                    self.round.retire_replaced_cache(prior)
                    self.round.start_next_keep()
                activity = invocation_activity(decoder)
                draw = sample_native_token(logits, generator, **sampling,
                    text_boundaries=None if boundary is None else [boundary],
                    remaining_tokens=4 if remaining is None else remaining - at)
                token = int(draw[0].item())
                if fixed_draws is not None and not 3 <= token <= 258:
                    raise _NoEvidence("fixed lookahead trial did not emit a literal byte")
                if not still_matching:
                    hit = False
                elif parents is None:
                    hit = at < len(proposal) and token == proposal[at]
                else:
                    child = next((index for index, input_parent in enumerate(parents)
                                  if input_parent == parent and proposal[index] == token), None)
                    hit = child is not None
                    if hit:
                        parent = child
                if self.round is not None and self.round.generation_accepts_next(token) != hit:
                    raise _NoEvidence("staged target accepted a different proposal than the original sampler")
                # The original live callback joins after sampling, before
                # publication or proof bookkeeping. Receipt hashing is not
                # extra overlap time for the candidate.
                if boundary is not None:
                    boundary.accept(token)
                    if boundary.ended:
                        raise _NoEvidence("terminal trial has no complete correction/bonus")
                proof_started = time.perf_counter_ns() if fixed_draws is not None else 0
                receipt.append((token, struct.pack(">dd", *draw[1:]), ops._hash_tensor(logits),
                    ops._hash_tensor(state), ops.cache_sha(self.cache), _closed(activity.history.record(), ops, torch),
                    ops._hash_tensor(generator.get_state()), None if boundary is None else
                    (boundary.remaining, boundary.minimum, boundary.maximum, boundary.ended)))
                if fixed_draws is not None:
                    # Receipt hashing is qualification instrumentation, not decode.
                    self.proof_ns += time.perf_counter_ns() - proof_started
                if not hit:
                    if fixed_draws is None:
                        break  # This actual mismatch/bonus was verified and sampled once.
                    # Equal-text comparisons charge ordinary completion after
                    # correction. Keep only the already committed cache.
                    still_matching = False
                    if self.round is not None:
                        self.round.close()
                        self.round = None
                else:
                    accepted += 1
                if fixed_draws is not None and at + 1 == fixed_draws:
                    if boundary is not None and boundary.remaining:
                        raise _NoEvidence("fixed lookahead trial ends inside a UTF-8 scalar")
                    break
                admit_staged_device(decoder, window.device, (window.shape[1] + 1) * 8)
                (next_window := window.new_empty((1, window.shape[1] + 1))).narrow(
                    1, 0, window.shape[1]).copy_(window)
                next_window[0, -1] = token
                window = next_window
        stopped.require()
        if fixed_draws is not None and boundary is None:
            try:
                bytes(row[0] - 3 for row in receipt).decode("utf-8")
            except UnicodeDecodeError as error:
                raise _NoEvidence("fixed lookahead trial did not produce complete UTF-8") from error
        return accepted, tuple(receipt)


def _proposals_at_depth(choices, boundary, remaining, depth):
    from .native_draft_lookup import _walk_text_lookup, text_lookup_frontier
    from .staged_readout_round import _shared_lookup_tree, _tree_profile_depth
    if boundary is None:
        paths = choices
        chain = paths[0] if paths else ()
    else:
        frontier = text_lookup_frontier(boundary)
        if frontier is None:
            return ()
        chain = _walk_text_lookup(choices, frontier, remaining)
        paths = tuple(path for path in (_walk_text_lookup((choice,), frontier, remaining) for choice in choices) if path)
    candidates = [(depth, chain, None)] if len(chain) == depth and chain[-1] != 2 else []
    if paths and not any(path[-1] == 2 for path in paths):
        tokens, parents = _shared_lookup_tree(paths)
        if _tree_profile_depth(parents) == depth:
            candidates.append((depth, tokens, parents))
    return candidates


def _proposals(window, boundary, remaining, context, depth_limit):
    from .native_draft_lookup import NATIVE_VOCABULARY, lookup_competitors_by_depth
    positions = window[0] if context is None else window[0, -context:]
    by_depth = lookup_competitors_by_depth(tuple(positions.tolist()), vocabulary=NATIVE_VOCABULARY,
        max_depth=depth_limit)
    return [offer for depth, choices in enumerate(by_depth, 1)
            for offer in _proposals_at_depth(choices, boundary, remaining, depth)]


def _lookahead_offer(kind, request, boundary, remaining, context, stopped, require_current, depth):
    from .native_draft_lookup import NATIVE_VOCABULARY, _walk_text_lookup, lookup_competitors, text_lookup_frontier
    from .standard_regional_tensor_read import standard_source_read_fence

    window, cue = request.window, request.cue
    with standard_source_read_fence((window,) if cue is None else (window, cue)):
        require_current()
        frontier = None if boundary is None else text_lookup_frontier(boundary)
        positions = window[0] if context is None else window[0, -context:]
        tokens = tuple(positions.tolist())
        choices = lookup_competitors(tokens, vocabulary=NATIVE_VOCABULARY, depth=depth)
        if kind == "mixed":
            from .heuristic_draft import mixed_lookup_paths
            from .utf8_text_boundary import Utf8TextBoundary
            mixed = mixed_lookup_paths(tokens, choices, depth=depth)
            if mixed != choices and mixed:
                grammar = frontier if boundary is not None else text_lookup_frontier(Utf8TextBoundary())
                if grammar is not None and _walk_text_lookup((mixed[-1],), grammar, remaining) == mixed[-1]:
                    choices = mixed
                # A rejected rule hint must not displace lookup's third path.
    if kind == "jacobi":
        # A Jacobi trial owns its forward separately, outside the source
        # dispatch fence. Seed only from a currently legal lookup path.
        from .jacobi_draft import jacobi_lookup_path
        seed = next((tokens for _, tokens, parents in _proposals_at_depth(choices, boundary, remaining, depth)
                     if parents is None), ())
        if len(seed) != 2:
            return None
        refined = jacobi_lookup_path(request, seed, boundary=boundary, remaining_tokens=remaining, stopped=stopped)
        if not refined:
            return None
        choices = (refined,) + tuple(path for path in choices if path != refined)[:2]
    require_current()
    if boundary is not None and text_lookup_frontier(boundary) != frontier:
        raise _NoEvidence("lookahead proposer changed the original output frontier")
    return next((offer for offer in _proposals_at_depth(choices, boundary, remaining, depth)
                 if offer[2] is not None and len(set(offer[2])) < len(offer[2])), None)


def _compare_lookahead(run, *, incumbent, arms=("lookup", "mixed", "jacobi")):
    """Two paired wins on the same bytes, including every trial's retirement."""
    winner, tied = None, False
    # The original and incumbent each bracket the same candidate run.
    order = ("plain", "incumbent", "candidate", "incumbent", "plain") if incumbent else (
        "plain", "candidate", "plain")
    for kind in arms:
        wins, prior_proof = [], None
        for _ in range(2):
            samples, proof = {}, None
            for mode in order:
                evidence = run(mode, kind)
                if evidence is None:
                    break
                elapsed, offer, accepted, trace = evidence
                if not trace or proof is not None and trace != proof:
                    break
                proof = trace
                samples.setdefault(mode, []).append((elapsed, offer, accepted))
            if (sum(map(len, samples.values())) != len(order)
                    or prior_proof is not None and proof != prior_proof):
                break
            prior_proof = proof
            staged, offer, accepted = samples["candidate"][0]
            before, after = (sample[0] for sample in samples["plain"])
            benchmark = min(before, after, *(sample[0] for sample in samples.get("incumbent", ())))
            if not 0 < 100 * staged < 95 * benchmark or wins and wins[0][:2] != (offer, accepted):
                break
            wins.append((offer, accepted, before, staged, after))
        if len(wins) == 2:
            worst = max(win[3] for win in wins)
            if winner is None or worst < winner[0]:
                winner, tied = (worst, wins), False
            elif worst == winner[0]:
                tied = True
    return None if winner is None or tied else winner[1]


def _price_lookahead(request, rng, boundary, boundary_values, remaining, options, *,
                     context, depth, incumbent, incumbent_offer, arms, make_plan, plan_bytes, locked_source,
                     require_current, stopped, ops, runtime, owners, gpu_policy=None, gpu_costs=None):
    """Price fresh proposal work, real target draws and retirement in each leg."""
    from .generation_history import retry_generation_history_cleanup
    from .fitted_standard_projection import FittedDecodeCost, FittedProjectionScope
    from .measured_cooperative_search import CandidateUnavailable
    from .offload import NeuralStateResourcePause
    refused, routes = False, {}

    def run(mode, kind):
        nonlocal refused
        if refused:
            return None  # Resource refusal stops all additional optional probes.
        require_current()
        started = time.perf_counter_ns()
        trial, plan, offer = _Trial(), None, None
        owners.append(trial)
        try:
            if mode != "plain":
                from .staged_readout import retained_readout_promise
                with locked_source():
                    require_current()
                    plan = make_plan()
                    owners.append(plan)
                    plan.promise = retained_readout_promise(runtime, plan_bytes,
                        "Standard private lookahead trial proposal")
                    require_current()
                if mode == "candidate":
                    offer = _lookahead_offer(kind, request, boundary, remaining, context,
                        stopped, require_current, depth)
                elif incumbent_offer is not None:
                    with locked_source():
                        offer = next((item for item in _proposals(request.window, boundary, remaining, context, depth)
                                      if item == incumbent_offer), None)
                if offer is None:
                    raise _NoEvidence("no current lookahead offer for this arm")
                plan.offers = (offer,)
            count, tokens, parents = (depth, (), None) if offer is None else offer
            asynchronous = mode == "incumbent" and incumbent._async_one
            incumbent_cost = None
            if mode == "incumbent":
                incumbent_cost = incumbent._fitted_gpu_costs.get(("chain" if parents is None else "tree", count, parents))
                if incumbent_cost is not None and not incumbent_cost.current():
                    raise _NoEvidence("incumbent lookahead route changed")
            fitted = (FittedProjectionScope(gpu_policy, stopped.is_set)
                      if gpu_policy is not None and (mode != "incumbent" or incumbent_cost is not None) else None)
            with fitted.activate() if fitted is not None else nullcontext():
                accepted, trace = trial.execute(request, rng, boundary_values, options, remaining, tokens, parents,
                    depth=count, drafter_context=context, staged=plan is not None, stopped=stopped, ops=ops,
                    runtime=runtime, shared_plan=plan, asynchronous=asynchronous,
                    fixed_draws=depth + 1, batched_qkv=mode == "candidate")
            route = () if fitted is None else tuple(fitted.completed)
            if (fitted is not None and not fitted.exact()
                    or incumbent_cost is not None and trial.staged_route != incumbent_cost.staged
                    or routes.setdefault((mode, kind), route) != route):
                raise _NoEvidence("lookahead device route changed between complete rounds")
            if mode == "candidate" and gpu_costs is not None:
                plain = routes.get(("plain", kind), ())
                cost = FittedDecodeCost(plain, trial.staged_route) if plain or trial.staged_route else None
                if gpu_costs.setdefault(offer, cost) != cost or cost is not None and not cost.current():
                    raise _NoEvidence("lookahead device route changed before handoff")
        except (CandidateUnavailable, NeuralStateResourcePause, ValueError, NotImplementedError, _NoEvidence) as error:
            if any(getattr(error, field, None) is not None for field in (
                    "retirement_owner", "staged_retirement_owner", "cache_fork_retirement_owner")):
                raise
            refused = isinstance(error, NeuralStateResourcePause)
            trace = None
        # Leave any unacknowledged owners in the enclosing Auto retirement list.
        trial.close()
        owners.remove(trial)
        if plan is not None:
            plan.close()
            owners.remove(plan)
        # Storage weak finalizers can run just before the native decrement.
        # Reap once after every explicit trial owner has dropped its views.
        retry_generation_history_cleanup()
        elapsed = time.perf_counter_ns() - started - trial.proof_ns
        require_current()
        return None if trace is None else (elapsed, offer, accepted, trace)

    winner = _compare_lookahead(run, incumbent=incumbent is not None, arms=arms)
    return None if refused else winner


def maybe_price_standard_lookup(request, generator, *, sampling, live_sampling, remaining_tokens, stop_event,
                                drafter_context_tokens=None):
    """Issue only exact, twice-winning serial/staged/serial wall-clock evidence."""
    import torch
    from .cached_whole_operation_auto import _DECODERS, _close_cached_trials
    from .fitted_standard_projection import FittedDecodeCost, FittedProjectionScope
    from .generation_forward import NativeForwardRequest
    from .native_draft_lookup import text_lookup_frontier
    from .native_core_paging import suppress_router_transmission_observation
    from .offload import NeuralStateResourcePause
    from .operation_auto_policy import OperationAutoPolicy
    from .reply_execution_planner import ReplyControlFlags
    from .staged_qkv_batch import batched_tree_available
    from .staged_readout import STAGED_HOME_TYPES, _graph_signature, retained_readout_promise
    from .staged_readout_round import (_SHARED_LOOKUP, _MEASURED_LOOKUP, _SharedLookupPlan,
        StandardLookupPricing, _expected_draws)
    from .standard_regional_generation import invocation_activity
    from .standard_regional_tensor_read import standard_source_read_fence
    from .utf8_text_boundary import Utf8TextBoundary
    from .whole_path_scheduler import qualification_allowed

    if (type(request) is not NativeForwardRequest or request.cache is not None or not qualification_allowed()
            or _SHARED_LOOKUP in vars(request)
            or type(generator) is not torch.Generator or generator.device.type != request.window.device.type
            or request.window.device.type not in STAGED_HOME_TYPES or request.window.ndim != 2 or request.window.shape[0] != 1
            or not 3 <= request.window.shape[1] <= _MAX_WIDTH or request.prefix_coordinates not in (None, (0, 0, None))
            or request.layer_loop is not None or not request.use_cache or request.running or request.done or request.closed):
        return None
    decoder, window = request.decoder, request.window
    if stop_event is not None and (type(stop_event) is not ReplyControlFlags or stop_event.brain.decoder is not decoder
            or not stop_event.current() or stop_event.is_set() or stop_event.session.self_wait_requested.is_set()):
        return None
    reference = _DECODERS.get(decoder)
    auto = None if reference is None else reference()
    if type(auto) is not OperationAutoPolicy or _graph_signature(decoder) is None:
        return None
    activity = invocation_activity(decoder)
    if (activity.binding is not None or activity.cycle or activity.pending is not None
            or activity.history._root is not None or activity.source is None or activity.source.window is not window):
        return None
    boundaries = sampling["text_boundaries"]
    if boundaries is not None and (len(boundaries) != 1 or type(boundaries[0]) is not Utf8TextBoundary):
        return None
    boundary = None if boundaries is None else boundaries[0]
    boundary_values = None if boundary is None else (boundary.remaining, boundary.minimum, boundary.maximum, boundary.ended)
    frontier = None if boundary is None else text_lookup_frontier(boundary)
    depth_limit = min(_MAX_DEPTH, decoder.config.max_seq_len - window.shape[1] - 1,
        _MAX_DEPTH if remaining_tokens is None else remaining_tokens - 2)
    if depth_limit < 1 or boundary is not None and frontier is None:
        return None
    source = activity.source
    lookahead_graph = _graph_signature(decoder) if batched_tree_available(request) else None
    profile = StandardLookupPricing(request, drafter_context_tokens=drafter_context_tokens, live_sampling=live_sampling)
    profile._shared_only = True  # These brackets skip rebuilding the one owned plan.
    overlapped = None
    if window.device.type == "cpu" and decoder._working_pager() is None:
        overlapped = StandardLookupPricing(request, drafter_context_tokens=drafter_context_tokens,
            live_sampling=live_sampling, asynchronous=True)
        overlapped._shared_only = True
    # No retry on the next reply after this explicit Auto review measured a loss.
    with auto._lock:
        review = auto._review
        revision = auto._authority_revision
        if (auto._closed or auto._active or auto._cached_retirement is not None or auto._cancel.is_set()
                or auto._phase not in {"awaiting-operation", "active"} or type(review) is not dict
                or vars(auto).get("_standard_lookup_priced_revision") == revision):
            return None
        auto._active = True
    stopped = _Stop(auto._cancel, stop_event)
    ops = auto.ops.cached_operations
    gpu_policy = getattr(getattr(auto.ops, "brain", None), "resource_policy", None)
    if gpu_policy is not None and (window.device.type != "cpu" or "_standard_measured_projection" not in vars(gpu_policy)):
        gpu_policy = None  # No existing fitted child to borrow.
    trials, observations, operation_error = [], [], None
    try:
        def locked_source():
            return standard_source_read_fence((window,) if request.cue is None else (window, request.cue))

        def require_current():
            stopped.require()
            if (invocation_activity(decoder) is not activity or activity.source is not source
                    or activity.pending is not None or not request.owner_unchanged()
                    or boundary is not None and text_lookup_frontier(boundary) != frontier):
                raise _NoEvidence("private lookup lost its original prepared source")
            source.validate()

        def make_plan():
            return _SharedLookupPlan(request, source, auto, review, revision, frontier, remaining_tokens, drafter_context_tokens)

        with ExitStack() as held:
            held.enter_context(ops.pure_scope(stopped))
            held.enter_context(suppress_router_transmission_observation())
            with locked_source():
                require_current()
                plan = make_plan()
                trials.append(plan)
                width = min(window.shape[1], drafter_context_tokens or window.shape[1])
                grammar = 0 if frontier is None else 32768 + 3 * depth_limit * 3072
                plan_bytes = 65536 + 96 * width + grammar
                plan.promise = retained_readout_promise(activity.runtime, plan_bytes,
                    "Standard private shared Auto proposal plan")
                require_current()
                proposals = _proposals(window, boundary, remaining_tokens, drafter_context_tokens, depth_limit)
                if frontier is not None and text_lookup_frontier(boundary) != frontier:
                    raise _NoEvidence("private lookup lost its original output boundary")
                plan.offers = tuple(proposals)
                require_current()
            if not proposals:
                return None
            with auto._lock: auto._standard_lookup_priced_revision = revision
            rng = generator.get_state()
            options = {key: sampling[key] for key in ("temperature", "top_k", "noise")}
            variants = [(depth, proposal, parents, False) for depth, proposal, parents in proposals]
            if overlapped is not None:
                variants.extend((depth, proposal, parents, True) for depth, proposal, parents in proposals
                    if depth == 1 and parents is None)
            for depth, proposal, parents, asynchronous in variants:
                paired = []
                for _ in range(2):
                    elapsed, proof, routes = [], None, []
                    for staged in (False, True, False):
                        require_current()
                        trial = _Trial(); trials.append(trial)
                        started = time.perf_counter_ns()
                        # Async uses the same standalone CPU target on both
                        # legs. A fitted device receipt belongs to the
                        # synchronous arm, never to its worker thread.
                        scope = None if gpu_policy is None or asynchronous else FittedProjectionScope(gpu_policy, stopped.is_set)
                        try:
                            with scope.activate() if scope is not None else nullcontext():
                                actual = trial.execute(request, rng, boundary_values, options, remaining_tokens, proposal, parents,
                                    depth=depth, drafter_context=drafter_context_tokens, staged=staged,
                                    stopped=stopped, ops=ops, runtime=activity.runtime, shared_plan=plan,
                                    asynchronous=asynchronous and staged)
                        except (NeuralStateResourcePause, _NoEvidence) as error:
                            if (not asynchronous or getattr(error, "retirement_owner", None) is not None
                                    or getattr(error, "staged_retirement_owner", None) is not None):
                                raise
                            trial.close(); trials.pop()
                            break
                        trial.close(); trials.pop()
                        elapsed.append(time.perf_counter_ns() - started)
                        require_current()
                        if scope is not None and not scope.exact():
                            break
                        routes.append(() if scope is None else tuple(scope.completed))
                        if proof is not None and actual != proof:
                            if asynchronous:
                                routes.clear()
                                break
                            raise _NoEvidence("privately staged target changed the original seeded result")
                        proof = actual
                    if len(routes) != 3 or routes[0] != routes[2] or 100 * min(elapsed[0], elapsed[2]) <= 105 * elapsed[1]:
                        break
                    cost = FittedDecodeCost(routes[0], routes[1]) if routes[0] or routes[1] else None
                    if paired and paired[0][-2] != cost or cost is not None and not cost.current():
                        break
                    paired.append((depth, parents, proof[0], *elapsed, cost, asynchronous))
                if len(paired) == 2:
                    observations.extend(paired)
            stopped.require()
            if (not torch.equal(generator.get_state(), rng) or not request.owner_unchanged()
                    or invocation_activity(decoder) is not activity):
                raise RuntimeError("private lookup calibration changed the live Standard frontier")
        with auto._lock:
            if (auto._review is not review or auto._authority_revision != revision or auto._closed
                    or auto._cancel.is_set() or stopped.is_set()):
                return None
            for depth, parents, accepted, before, staged, after, cost, asynchronous in observations:
                priced = overlapped if asynchronous else profile
                if cost is not None:
                    if not cost.current():
                        continue
                    priced._fitted_gpu_costs[("chain" if parents is None else "tree", depth, parents)] = cost
                priced.record_verified(request, depth=depth, accepted=accepted, plain_before_ns=before,
                    staged_ns=staged, plain_after_ns=after, drafter_context_tokens=drafter_context_tokens,
                    verifier="chain" if parents is None else "tree", verifier_shape=parents, asynchronous=asynchronous)

            def measured_cost(priced):
                offer = None if priced is None else priced._select_verifier(request, depth_limit, None)
                if offer is None:
                    return float("inf")
                arm, depth, _shape = offer
                rates, cost = (priced._tree_prices[depth - 1][1:] if arm == "tree"
                               else (priced._rates[depth - 1], priced._costs[depth - 1]))
                return cost[1] / _expected_draws(rates)

            synchronous, asynchronous = measured_cost(profile), measured_cost(overlapped)
            if asynchronous * 1.05 < synchronous:
                profile = overlapped
            if min(synchronous, asynchronous) == float("inf"):
                profile = None

        # Leave the old comparison and its selected arm unchanged unless a
        # real packed Standard CPU tree proves it improves the same text.
        measured_lookahead = None
        gpu_costs = {}
        if lookahead_graph is not None:
            # Reuse already inspected lookup shape to skip impossible probes,
            # never to omit a distinct arm's actual proposal prep from timing.
            arms = []
            if any(count == depth_limit and shape is not None and len(set(shape)) < len(shape)
                    for count, _, shape in proposals):
                arms.append("lookup")
            arms.append("mixed")
            if depth_limit == 2 and any(count == 2 and shape is None for count, _, shape in proposals):
                arms.append("jacobi")
            incumbent_offer = None
            if profile is not None:
                arm, depth, shape = profile._select_verifier(request, depth_limit)
                incumbent_offer = next((item for item in proposals if item[0] == depth and item[2] == shape
                                    and (item[2] is not None) == (arm == "tree")), None)
            with ops.pure_scope(stopped), suppress_router_transmission_observation():
                if _graph_signature(decoder) != lookahead_graph:
                    return None
                measured_lookahead = _price_lookahead(request, rng, boundary, boundary_values, remaining_tokens,
                    options, context=drafter_context_tokens, depth=depth_limit, incumbent=profile,
                    incumbent_offer=incumbent_offer, arms=arms, make_plan=make_plan, plan_bytes=plan_bytes,
                    locked_source=locked_source, require_current=require_current, stopped=stopped,
                    ops=ops, runtime=activity.runtime, owners=trials, gpu_policy=gpu_policy, gpu_costs=gpu_costs)
                if (_graph_signature(decoder) != lookahead_graph
                        or not torch.equal(generator.get_state(), rng)):
                    return None
                require_current()

        with auto._lock:
            if (auto._review is not review or auto._authority_revision != revision or auto._closed
                    or auto._cancel.is_set() or stopped.is_set()):
                return None
            if measured_lookahead is not None:
                offered = measured_lookahead[0][0]
                depth, _, shape = offered
                batched = StandardLookupPricing(request, drafter_context_tokens=drafter_context_tokens,
                    live_sampling=live_sampling)
                batched._shared_only, batched._batched_qkv = True, True
                batched._batched_graph = lookahead_graph
                cost = gpu_costs.get(offered)
                if cost is not None:
                    batched._fitted_gpu_costs[("tree", depth, shape)] = cost
                for _, accepted, before, staged, after in measured_lookahead:
                    batched.record_verified(request, depth=depth, accepted=accepted, plain_before_ns=before,
                        staged_ns=staged, plain_after_ns=after, drafter_context_tokens=drafter_context_tokens,
                        verifier="tree", verifier_shape=shape)
                if batched._select_verifier(request, depth_limit) == ("tree", depth, shape):
                    profile, plan.offers = batched, (offered,)
            if profile is None:
                return None
            # Only the exact origin receives the measure-to-live capability.
            # A replaced request, frontier, pricing revision or Auto review
            # cannot use the measured warm path.
            plan.profile, plan.profile_revision = profile, profile._revision
            setattr(request, _SHARED_LOOKUP, plan)
            setattr(decoder, _MEASURED_LOOKUP, profile)
            trials.pop()
        return profile
    except BaseException as error:
        operation_error = error
        if (isinstance(error, (_NoEvidence, NeuralStateResourcePause, ValueError, NotImplementedError))
                and not any(getattr(error, field, None) is not None for field in (
                    "retirement_owner", "staged_retirement_owner", "cache_fork_retirement_owner"))):
            return None
        raise
    finally:
        cleanup = _close_cached_trials(trials)
        with auto._lock:
            if trials:
                auto._cached_retirement = (trials, None)
            auto._active = False
        if cleanup is not None:
            primary = operation_error if isinstance(operation_error, InterruptedError) else cleanup
            if primary is not cleanup:
                primary.cleanup_error = cleanup
            primary.retirement_owner = auto
            raise primary

