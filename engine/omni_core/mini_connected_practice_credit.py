"""Whole-task credit on a detached format-9 policy's one selected native region."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import threading

import torch

from .mini_native_linear import MiniNativeLinear, _LEARNING, mini_owner_learning
from .mini_native_tables import MiniNativeEmbedding
from .mini_paged_owner import MiniPagedProjection
from .mini_practice_credit import MINI_PRACTICE_TARGET_PATHS, _MiniPracticeUpdate


_ACTIVE = ContextVar("omni_mini_connected_private_practice", default=None)
FAMILY = "mini-connected"


class _PracticeReadout:
    """Stock task runner's private actor; no live counter or learned state writes."""

    def __init__(self, lifetime):
        self._lifetime = lifetime
        base = lifetime.readout
        self.decoder, self.config, self.device = base.decoder, base.config, base.device
        self.tokenizer, self.resource_policy = base.tokenizer, base.resource_policy
        self.working_attention_pager = base.working_attention_pager
        self.brain_id, self.counters = lifetime.brain.brain_id, {}

    @property
    def unlearningSourceFence(self):
        # Read only to validate the authoritative exclusions at every task boundary.
        _selection(self)
        return getattr(self._lifetime.brain, "unlearningSourceFence", None)

    @property
    def conversation(self):
        _selection(self)
        return self._lifetime.brain.conversation

    def _trainable_modules(self):
        return (self.decoder,)

    def parameter_checksum(self):
        return _selection(self).lifetime.cortex.learned_checksum()


def _unhooked(value):
    return not (value._forward_hooks or value._forward_pre_hooks or value._backward_hooks
                or value._backward_pre_hooks)


def _method(value, name, function):
    return getattr(getattr(value, name), "__func__", None) is function


def _linear(view, pager, name, registered):
    if (type(view) is not MiniNativeLinear or not _method(view, "forward", MiniNativeLinear.forward)
            or not _unhooked(view) or type(view.owner) is not MiniPagedProjection
            or view.owner not in registered or view._pager is not pager or view.owner._pager is not pager
            or view.owner._name != name or (view.out_features, view.in_features, view.has_bias)
                != (view.owner.layout.rows, view.owner.layout.cols, view.owner._has_bias)):
        raise ValueError("Connected Mini practice lost an original packed decision projection")
    return view


@dataclass(frozen=True, slots=True)
class _Selection:
    lifetime: object
    actor: _PracticeReadout
    checkpoint: object
    hosts: tuple
    heads: tuple
    argument_wrappers: tuple
    widths: tuple
    exchange: object
    pagers: tuple
    decisions: tuple
    tables: tuple
    link_views: tuple
    index: int
    can_learn: bool

    @property
    def inventory(self):
        return self.decisions[self.index]

    def require(self):
        life, actor, decoder = self.lifetime, self.actor, self.actor.decoder
        if (not life.live or not life.reading or life.thread != threading.get_ident()
                or life.checkpoint is not self.checkpoint or life.readout.decoder is not decoder
                or life.cortex._hosts is not self.hosts or life.cortex._links() is not self.checkpoint.links
                or (decoder.tool_route_head, decoder.action_argument_head) != self.heads
                or tuple(getattr(self.heads[1], field) for field in ("condition", "token_embedding", "transition", "output"))
                    != self.argument_wrappers or self.heads[1].transition.exchange is not self.exchange
                or tuple(self.exchange.bridges.values()) != self.link_views
                or any(pager._closed or pager.shared_resource_policy is not actor.resource_policy for pager in self.pagers)):
            raise ValueError("Connected Mini practice lost its issued private readout and owner cohort")
        if (any(region.decoder.get_submodule(path.split(".decoder.", 1)[1]) is not view or view.owner is not owner
                    for region, rows in zip(decoder.regions, self.decisions, strict=True) for path, view, owner in rows)
                or any(region.decoder.action_argument_head.token_embedding is not table
                       for region, table in zip(decoder.regions, self.tables, strict=True))):
            raise ValueError("Connected Mini practice changed an issued regional decision owner")


def _selection(brain):
    issued = _ACTIVE.get()
    if issued is None or issued.actor is not brain:
        raise ValueError("Connected Mini practice requires an issued detached private readout")
    issued.require()
    return issued


@contextmanager
def connected_mini_practice_scope(lifetime, region_index, *, can_learn=False):
    """Issue one private evolution arm and one original regional write scope."""
    from .acceleration import acceleration_scope
    from .connected_regions import (ConnectedArgumentHead, ConnectedToolRouteHead, RegionExchange,
        _JoinedArgumentCondition, _JoinedArgumentEmbedding, _JoinedArgumentOutput, _JoinedArgumentTransition)
    from .generation_invocation import current_generation_invocation
    from .mini_connected_cortex import MiniConnectedCortex
    from .mini_connected_decoder import MiniConnectedDecoder, require_mini_connected_hosts
    from .mini_connected_links import _BANKS, _MiniRegionExchange, _require_link_bank_graph
    from .mini_connected_nap_teacher import _Readout, _TeacherLifetime
    from .model import ActionArgumentHead, ToolRouteHead

    if (type(lifetime) is not _TeacherLifetime or _ACTIVE.get() is not None or lifetime.reading
            or type(can_learn) is not bool or current_generation_invocation() is not None
            or type(lifetime.readout) is not _Readout or type(lifetime.cortex) is not MiniConnectedCortex
            or lifetime.receipt is not None or lifetime.work_directory is None):
        raise ValueError("Connected Mini practice needs its issued detached evolution arm")
    descriptor = lifetime.require_parent()
    path = lifetime.work_directory
    stamp = path.lstat()
    role = path.name.startswith(".mini-connected-nap-evolution-candidate-")
    if (not role and (can_learn or not path.name.startswith(".mini-connected-nap-evolution-baseline-"))
            or not path.is_dir() or path.is_symlink() or (stamp.st_dev, stamp.st_ino) != lifetime.work_identity):
        raise ValueError("Connected Mini practice cannot borrow another private operation's writer")
    actor = _PracticeReadout(lifetime)
    decoder, checkpoint = actor.decoder, lifetime.checkpoint
    if (type(decoder) is not MiniConnectedDecoder or decoder is not checkpoint.decoder
            or decoder is lifetime.brain.decoder or lifetime.cortex._decoder() is not decoder
            or checkpoint.links is lifetime.mount.checkpoint.links or lifetime.cortex._links() is not checkpoint.links
            or checkpoint.selected_root != lifetime.mount.checkpoint.selected_root or checkpoint.suspended_clock is not None
            or actor.working_attention_pager is lifetime.brain.working_attention_pager
            or actor.working_attention_pager is not decoder.working_attention_pager
            or actor.device.type != "cpu" or actor.resource_policy is not lifetime.brain.resource_policy):
        raise ValueError("Connected Mini practice requires its detached original format-9 policy")
    hosts = require_mini_connected_hosts(decoder, checkpoint.links, descriptor)
    if (hosts is not lifetime.cortex._hosts or type(region_index) is not int or not 0 <= region_index < len(hosts)
            or len(hosts) < 2 or len(lifetime.hosts) != len(hosts)
            or any(host is live for host in hosts for live in lifetime.hosts)):
        raise ValueError("Connected Mini practice requires one original detached region")
    links = checkpoint.links
    bank = _BANKS[links]
    with bank.pager._lock:
        _require_link_bank_graph(links, bank)
    pagers = (*(host.memory.pager for host in hosts), bank.pager)
    original_pagers = {lifetime.brain.decoder.native_core_pager,
        *(host.memory.pager for host in lifetime.hosts)}
    if len(set(pagers)) != len(pagers) or original_pagers.intersection(pagers):
        raise ValueError("Connected Mini practice cannot alias regional or live owner pagers")
    regions, widths = tuple(decoder.regions), tuple(decoder.widths)
    route, argument = decoder.tool_route_head, decoder.action_argument_head
    wrappers = (argument.condition, argument.token_embedding, argument.transition, argument.output)
    exchange = argument.transition.exchange
    if (type(route) is not ConnectedToolRouteHead or type(argument) is not ConnectedArgumentHead
            or not _method(route, "forward_internal", ConnectedToolRouteHead.forward_internal)
            or not _method(argument, "forward", ActionArgumentHead.forward)
            or not _unhooked(route) or not _unhooked(argument) or route.widths != widths or route.regions != regions
            or argument.dimensions != sum(widths) or bank.widths != widths
            or exchange is not links.argument_exchange or type(exchange) is not _MiniRegionExchange
            or not _method(exchange, "forward", RegionExchange.forward) or not _unhooked(exchange)
            or exchange.widths != widths or set(exchange.bridges) != {
                f"r{source}_to_r{target}" for source in range(len(widths)) for target in range(len(widths)) if source != target}
            or any(type(view) is not kind or not _method(view, "forward", kind.forward)
                or not _unhooked(view) or view.regions != regions or view.widths != widths
                for view, kind in zip(wrappers, (_JoinedArgumentCondition, _JoinedArgumentEmbedding,
                    _JoinedArgumentTransition, _JoinedArgumentOutput), strict=True))):
        raise ValueError("Connected Mini practice cannot replace the stock joined route/argument policy")

    decisions, tables = [], []
    for index, (region, host, pager, width) in enumerate(zip(regions, hosts, pagers[:-1], widths, strict=True)):
        local_route, local_arg = region.decoder.tool_route_head, region.decoder.action_argument_head
        if (type(local_route) is not ToolRouteHead or type(local_arg) is not ActionArgumentHead
                or not _method(local_route, "forward_internal", ToolRouteHead.forward_internal)
                or not _method(local_arg, "forward", ActionArgumentHead.forward) or local_arg.dimensions != width
                or route._borrowed_learning_heads[index] is not local_route
                or argument._borrowed_learning_heads[index] is not local_arg):
            raise ValueError("Connected Mini practice found a substituted regional head")
        registered = set(host.owners())
        rows = []
        for name in MINI_PRACTICE_TARGET_PATHS:
            view = _linear(region.decoder.get_submodule(name.removeprefix("decoder.")), pager, name, registered)
            rows.append((f"decoder.regions.{index}.{name}", view, view.owner))
        table = local_arg.token_embedding
        if (type(table) is not MiniNativeEmbedding or not _method(table, "forward", MiniNativeEmbedding.forward)
                or not _unhooked(table) or table._pager is not pager or table.owner not in registered
                or table.owner._name != "decoder.action_argument_head.token_embedding.owner"
                or (table.num_embeddings, table.embedding_dim) != (argument.token_count, width)):
            raise ValueError("Connected Mini practice lost its frozen regional byte table")
        decisions.append(tuple(rows)); tables.append(table)
    link_views = tuple(exchange.bridges.values())
    if any(not _method(view, "forward", MiniNativeLinear.forward) or not _unhooked(view) for view in link_views):
        raise ValueError("Connected Mini practice cannot replace the argument exchange projection")

    issued = _Selection(lifetime, actor, checkpoint, hosts, (route, argument), wrappers, widths,
        exchange, pagers, tuple(decisions), tuple(tables), link_views, region_index, can_learn)
    token = _ACTIVE.set(issued)
    lifetime.reading = True
    try:
        issued.require()
        with actor.resource_policy.reserve_ram(65536 + len(widths) * 32768 + len(link_views) * 4096,
                "Connected Mini issued private policy and native owner metadata"), acceleration_scope(False):
            yield actor
    finally:
        lifetime.reading = False
        _ACTIVE.reset(token)


def connected_practice_inventory(brain):
    return _selection(brain).inventory


def connected_practice_policy_identity(brain):
    from .autonomous_practice_policy import _sha, _tensor_sha
    from .nap_sampling import policy_source_identity

    issued = _selection(brain)
    # A joined decoder's root pager is not a revision counter for its disjoint
    # regional pagers. Bind every region and the link bank, in original order.
    return _sha(["omni-connected-mini-practice-policy-v1", policy_source_identity(brain),
        issued.lifetime.root_sha256, issued.lifetime.architecture_sha256, issued.index,
        [[id(pager), int(pager.learning_revision)] for pager in issued.pagers],
        [_tensor_sha(region.decoder.tool_route_head.null_features) for region in brain.decoder.regions]])


@contextmanager
def _route_projections(issued, observed=None):
    """Capture actual native outputs, or apply their exact values to QAT adjoints."""
    route = issued.actor.decoder.regions[issued.index].decoder.tool_route_head
    with ExitStack() as hooks:
        values = {}
        for name in ("internal_query", "candidate"):
            def tap(_module, _args, output, name=name):
                if name in values:
                    raise ValueError("Connected Mini practice route visited a projection twice")
                values[name] = output.detach()
                if observed is not None:
                    return observed[name] + (output - output.detach())
                return None
            hooks.callback(getattr(route, name).register_forward_hook(tap).remove)
        yield route, values
        if len(values) != 2:
            raise ValueError("Connected Mini practice omitted an original route projection")


def capture_connected_route(brain, state, features):
    issued = _selection(brain)
    with _route_projections(issued) as (_route, intermediates):
        logits = issued.heads[0].forward_internal(state, features)[0]
    return logits.detach(), intermediates["internal_query"], intermediates["candidate"]


@dataclass(frozen=True, slots=True)
class JoinedPracticeActivity:
    route: tuple
    states: tuple
    embeddings: tuple
    logits: tuple

    def sha256(self):
        from .autonomous_practice_policy import _sha, _tensor_sha

        return _sha([[_tensor_sha(value) for value in row]
            for row in (self.route, self.states, self.embeddings, self.logits)])


def connected_activity_sha256(actual, public):
    from .autonomous_practice_policy import _sha

    source = actual.sha256()
    return _sha(["omni-connected-mini-practice-activity-v1", source, source if public is actual else public.sha256()])


def _stop(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Connected Mini practice stopped before native publication")


def replay_connected_activity(brain, conditioning, features, schema, tokens, cancelled):
    """Teacher-free public-prefix replay on the original joined policy."""
    head = _selection(brain).heads[1]
    route = capture_connected_route(brain, conditioning, features)
    states, embeddings, logits = [], [], []
    if schema is not None:
        states.append(torch.tanh(head.condition(torch.cat((conditioning, schema), -1))))
        for token in (head.start_id, *tokens[:-1]):
            _stop(cancelled)
            embedded = head.token_embedding(torch.tensor([token], device=conditioning.device))
            state = torch.tanh(head.transition(torch.cat((states[-1], embedded), -1)))
            states.append(state); embeddings.append(embedded)
            logits.append(head.output(state)[0])
    return JoinedPracticeActivity(route, tuple(states), tuple(embeddings), tuple(logits))


def _logit_adjoint(logits, token, mask, temperature, weight):
    from .autonomous_practice_policy import _log_probability

    activity = logits.detach().requires_grad_(True)
    loss = -weight * _log_probability(activity, token, tuple(mask), temperature)
    return float(loss.detach()), torch.autograd.grad(loss, activity)[0].unsqueeze(0)


def _frozen_adjoint(view, adjoint):
    # These exact packed inputs never enter a writable native training frame.
    token = _LEARNING.set(None)
    try:
        return MiniNativeLinear.transpose_projection(view, adjoint.detach())
    finally:
        _LEARNING.reset(token)


def _learned_adjoint(view, value, adjoint, *, propagate=False):
    from .mini_curriculum_heads import _iteration

    with _iteration(view):
        value = value.detach().requires_grad_(propagate)
        torch.autograd.backward(view(value), adjoint)
    return value.grad


def _accumulate(issued, conditioning, features, schema, activity, record, weight, cancelled):
    from .mini_curriculum_heads import _iteration

    index, widths = issued.index, issued.widths
    local = tuple(region.decoder.action_argument_head for region in issued.actor.decoder.regions)
    count, reduction = 1, math.sqrt(len(local))
    logit, query, candidate = activity.route
    total, adjoint = _logit_adjoint(logit, record["routeIndex"], record["routeMask"], record["temperature"], weight)
    with _iteration(issued.inventory[-1][1]), _route_projections(issued, {
            "internal_query": query, "candidate": candidate}) as (head, _observed):
        # Only a local derivative is taken here. Its incoming adjoint is
        # from the actual whole joined distribution, not another policy.
        torch.autograd.backward(head.forward_internal(conditioning.split(widths, -1)[index], features),
                                adjoint / reduction)

    sampled = record["argumentTokens"]
    if schema is None:
        if sampled or activity.states or activity.embeddings or activity.logits:
            raise ValueError("Connected Mini finish has unexpected argument activity")
        return count, total
    if (not sampled or len(activity.states) != len(sampled) + 1
            or len(activity.embeddings) != len(sampled) or len(activity.logits) != len(sampled)):
        raise ValueError("Connected Mini practice lost its exact sampled byte intermediates")

    downstream = None
    for position in range(len(sampled) - 1, -1, -1):
        _stop(cancelled)
        prior, current = activity.states[position:position + 2]
        mask = record["argumentMasks"][position]
        if len(mask) == 1:
            # A forced syntax byte has zero local derivative, but it still
            # propagates the credit of later, genuinely sampled choices.
            if downstream is None:
                continue
            total_state_adjoint = downstream
        else:
            loss, output_grad = _logit_adjoint(activity.logits[position], sampled[position],
                mask, record["temperature"], weight)
            total += loss
            output_grad = output_grad / reduction
            total_state_adjoint = torch.cat([
                _learned_adjoint(head.output, part, output_grad, propagate=True) if number == index
                else _frozen_adjoint(head.output, output_grad)
                for number, (head, part) in enumerate(zip(local, current.split(widths, -1), strict=True))], -1)
            if downstream is not None:
                total_state_adjoint = total_state_adjoint + downstream
        exchange_adjoint = (total_state_adjoint * (1 - current.square())).split(widths, -1)
        # RegionExchange.forward is an identity plus its directed native packed
        # links. Keep all cross-region adjoints without lending links a writer.
        scale = 1.0 / math.sqrt(len(local) - 1)
        propagated = []
        for source, (head, before, embedded) in enumerate(zip(local, prior.split(widths, -1),
                activity.embeddings[position].split(widths, -1), strict=True)):
            transition_grad = exchange_adjoint[source]
            for target, cross_grad in enumerate(exchange_adjoint):
                if source != target:
                    bridge = issued.exchange.bridges[f"r{source}_to_r{target}"]
                    transition_grad = transition_grad + _frozen_adjoint(bridge, scale * cross_grad)
            if source == index:
                inputs = torch.cat((before, embedded), -1)
                earlier = _learned_adjoint(head.transition, inputs, transition_grad, propagate=True)
            else:
                earlier = _frozen_adjoint(head.transition, transition_grad)
            propagated.append(earlier[:, :widths[source]])
        downstream = torch.cat(propagated, -1)
        if not bool(torch.isfinite(downstream).all()):
            raise ValueError("Connected Mini practice recurrent adjoint is not finite")
    if downstream is not None:
        initial = activity.states[0].split(widths, -1)[index]
        condition_grad = downstream.split(widths, -1)[index] * (1 - initial.square())
        _learned_adjoint(local[index].condition,
            torch.cat((conditioning.split(widths, -1)[index], schema), -1), condition_grad)
    return count + 1, total


def _selected_seals(issued):
    from .chat_finalization import _ReadOnlyOriginals

    pager, rows = issued.pagers[issued.index], {}
    with issued.actor.resource_policy.reserve_ram(65536 + len(issued.inventory) * 4096,
            "Connected Mini exact selected native stream evidence"), pager._lock:
        for _path, _view, owner in issued.inventory:
            with owner._exclusive(pager), owner._pin(pager) as pin:
                buffers = dict(pin.buffers)
                with _ReadOnlyOriginals(buffers.values()):
                    seal = owner._publication
                    owner._verify_digests(buffers, seal)
                    pin.require()
                    rows[owner._name] = [seal.revision, list(seal.digests)]
    return rows


def apply_connected_practice_credit(brain, targets, objective, *, source, learning_rate, cancelled):
    from .mini_connected_practice_proof import practice_selected_owner_sha256
    from .mini_curriculum_heads import _parameters, _publish
    from .parameter_diagnostics import native_parameter_read_only

    issued = _selection(brain)
    if not issued.can_learn or targets != tuple((path, view) for path, view, _owner in issued.inventory):
        raise ValueError("Connected Mini practice has no issued writable native region")

    def stopped():
        return issued.lifetime.stopped() or cancelled is not None and cancelled()

    _stop(stopped)
    issued.lifetime.require_parent()
    if connected_practice_policy_identity(brain) != source:
        raise ValueError("Connected Mini practice lost its exact joined sampled policy")
    before = _selected_seals(issued)
    selected = {owner for _path, _view, owner in issued.inventory}
    revisions = tuple((owner, before[owner._name][0]) for _path, _view, owner in issued.inventory)
    working, count, total = brain.working_attention_pager, 0, 0.
    with (torch.inference_mode(False), torch.enable_grad(), native_parameter_read_only(
            owner_predicate=lambda owner: owner not in selected),
            mini_owner_learning(issued.pagers[issued.index], revisions) as updates):
        with working.activate(cancelled=stopped), working.saved_activation_hooks():
            for conditioning, features, schema, activity, record, weight in objective:
                _stop(stopped)
                terms, loss = _accumulate(issued, conditioning, features, schema, activity, record, weight, stopped)
                count += terms
                total += loss
        if not count or not math.isfinite(total):
            raise ValueError("Connected Mini practice needs finite verified objective terms")
        changed = set()
        with torch.no_grad():
            for parameter in _parameters(updates):
                gradient = parameter.grad
                if gradient is not None:
                    if not bool(torch.isfinite(gradient).all()):
                        raise ValueError("Connected Mini practice native adjoint must be finite")
                    proposed = parameter.add(gradient, alpha=-learning_rate)
                    if not torch.equal(proposed, parameter):
                        parameter.copy_(proposed)
                        changed.add(id(parameter))
        _publish(updates, changed)
        _stop(stopped)
        issued.require()
        issued.lifetime.require_parent()
        _stop(stopped)
    after = _selected_seals(issued)
    return _MiniPracticeUpdate(source, practice_selected_owner_sha256(issued.index, before),
        practice_selected_owner_sha256(issued.index, after), tuple({"name": path, "family": FAMILY,
            "shape": [owner.layout.rows, owner.layout.cols], "bias": owner._has_bias}
            for path, _view, owner in issued.inventory), count, total)
