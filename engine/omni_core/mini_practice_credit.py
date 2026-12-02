"""Whole-task credit on the standalone Mini policy's issued LittleBit owners."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

import torch

from .mini_native_linear import MiniNativeLinear, mini_owner_learning
from .mini_native_tables import MiniNativeEmbedding
from .mini_paged_owner import MiniPagedProjection
from .mini_paged_vector import MiniPagedVector


MINI_PRACTICE_TARGET_PATHS = (
    "decoder.action_argument_head.condition",
    "decoder.action_argument_head.output",
    "decoder.action_argument_head.transition",
    "decoder.tool_route_head.candidate",
    "decoder.tool_route_head.internal_query",
)


def _standalone_host(brain):
    from .mini_curriculum_heads import _host
    from .mini_factor_candidate import _solo

    host = _solo(brain)  # Actual resident CPU format 8; never format 9/primary KV spill.
    if _host(brain) is not host or getattr(brain, "_mini_connected_cortex", None) is not None:
        raise ValueError("Mini practice requires the original standalone format-8 policy")
    return host


def mini_practice_inventory(brain):
    """Resolve original registered leaves only, not a route registry or a mirror."""
    from .model import ActionArgumentHead, ToolRouteHead

    host, decoder, pager = _standalone_host(brain), brain.decoder, brain.core_pager
    registered = set(host.owners())
    route, argument = decoder.tool_route_head, decoder.action_argument_head
    if (type(route) is not ToolRouteHead or type(argument) is not ActionArgumentHead
            or getattr(route.forward_internal, "__func__", None) is not ToolRouteHead.forward_internal
            or getattr(argument.forward, "__func__", None) is not ActionArgumentHead.forward):
        raise TypeError("Mini practice requires the original standalone route and argument heads")
    inventory = []
    for path in MINI_PRACTICE_TARGET_PATHS:
        view = decoder.get_submodule(path.removeprefix("decoder."))
        if type(view) is not MiniNativeLinear or getattr(view.forward, "__func__", None) is not MiniNativeLinear.forward:
            raise TypeError("Mini practice cannot substitute a different policy projection")
        owner = view.owner
        if (type(owner) is not MiniPagedProjection or owner not in registered or owner._name != path
                or view._pager is not pager or owner._pager is not pager
                or (view.out_features, view.in_features, view.has_bias)
                    != (owner.layout.rows, owner.layout.cols, owner._has_bias)):
            raise ValueError("Mini practice projection lost exact native ownership")
        inventory.append((path, view, owner))
    table = argument.token_embedding
    if (type(table) is not MiniNativeEmbedding or table.owner not in registered or table._pager is not pager
            or table.owner._name != "decoder.action_argument_head.token_embedding.owner"
            or getattr(table.forward, "__func__", None) is not MiniNativeEmbedding.forward
            or (table.num_embeddings, table.embedding_dim) != (argument.token_count, argument.dimensions)):
        raise ValueError("Mini practice requires its original frozen argument token table")
    return tuple(inventory)


def mini_practice_owner_descriptors(inventory):
    return tuple({"name": owner._name, "shape": [owner.layout.rows, owner.layout.cols],
                  "bias": owner._has_bias, "family": "mini"} for _path, _view, owner in inventory)


def mini_practice_stream_digest(rows, *, include_revisions=False):
    """Same canonical digest for authenticated live and cold exact native streams."""
    rows = sorted((name, revision if include_revisions else None, sorted(streams))
                  for name, revision, streams in rows)
    prefix = b"omni-mini-practice-native-streams-v1\0"
    return hashlib.sha256(prefix + json.dumps(rows, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def mini_practice_stream_rows(brain, owners):
    """Authenticate registered packed, bias and master bytes without copying them."""
    from .chat_finalization import _ReadOnlyOriginals

    pager, owners = brain.core_pager, tuple(owners)
    host = _standalone_host(brain)
    with brain.resource_policy.reserve_ram(65536 + len(owners) * 4096, "Mini practice native stream evidence"), pager._lock:
        registered = set(host.owners())
        if (len(set(owners)) != len(owners) or any(type(owner) not in (MiniPagedProjection, MiniPagedVector)
                or owner not in registered for owner in owners)):
            raise ValueError("Mini practice evidence must use distinct registered native owners")
        rows = []
        for owner in sorted(owners, key=lambda item: item._name):
            with owner._exclusive(pager), owner._pin(pager) as pin:
                buffers = dict(pin.buffers)
                with _ReadOnlyOriginals(buffers.values()):
                    publication = owner._publication
                    owner._verify_digests(buffers, publication)
                    pin.require()
                    rows.append((owner._name, publication.revision, tuple(zip(owner._sizes, publication.digests, strict=True))))
        return tuple(rows)


def mini_practice_stream_sha256(brain, owners, *, include_revisions=False):
    return mini_practice_stream_digest(mini_practice_stream_rows(brain, owners), include_revisions=include_revisions)


def _stop(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Mini practice native credit cancelled before publication")


@dataclass(frozen=True, slots=True)
class _MiniArgumentObjective:
    head: object
    conditioning: torch.Tensor
    schema: torch.Tensor
    tokens: tuple
    masks: tuple
    temperature: float
    weight: float
    token_activity: dict

    def accumulate(self, brain, cancelled):
        from .autonomous_practice_policy import _log_probability
        from .mini_curriculum_heads import _iteration

        head = self.head
        prefixes = (head.start_id, *self.tokens[:-1])

        def initial():
            return torch.tanh(head.condition(torch.cat((self.conditioning, self.schema), -1)))

        def advance(state, previous):
            return torch.tanh(head.transition(torch.cat((state, self.token_activity[previous]), -1)))

        # Keep the recurrent values, not a copy of the QAT factor graph at
        # every byte. Recompute each exact native transition for its local
        # backward and pass the genuine downstream state adjoint to it.
        with brain.resource_policy.reserve_ram(65536 + (len(prefixes) + 1) * (head.dimensions * 8 + 512),
                "Mini practice retained byte recurrence activity"):
            with torch.no_grad():
                with _iteration(head.condition):
                    states = [initial()]
                for previous in prefixes[:-1]:
                    _stop(cancelled)
                    with _iteration(head.transition):
                        states.append(advance(states[-1], previous))

            state_adjoint, total = None, 0.
            for position in range(len(prefixes) - 1, -1, -1):
                _stop(cancelled)
                with _iteration(head.transition):
                    prior = states[position].detach().requires_grad_(True)
                    current = advance(prior, prefixes[position])
                    loss = -self.weight * _log_probability(head.output(current)[0], self.tokens[position],
                        self.masks[position], self.temperature)
                    total += float(loss.detach())
                    if state_adjoint is None:
                        loss.backward()
                    else:
                        torch.autograd.backward((loss, current), (None, state_adjoint))
                    state_adjoint = prior.grad
                    if state_adjoint is None or not bool(torch.isfinite(state_adjoint).all()):
                        raise ValueError("Mini practice recurrent adjoint must be finite")
                    del prior, current, loss
            with _iteration(head.condition):
                initial().backward(state_adjoint)
            return total


@dataclass(frozen=True, slots=True)
class _MiniPracticeUpdate:
    source_sha256: str
    before_selected_sha256: str
    after_selected_sha256: str
    selected_owners: tuple
    terms: int
    loss: float

    @property
    def changed(self):
        return self.before_selected_sha256 != self.after_selected_sha256

    @property
    def applied(self):
        return self.changed


def _apply_mini_practice_credit(brain, targets, terms, token_ids, *, source, learning_rate, cancelled):
    """Accumulate the existing weighted terms, then publish one native group."""
    from .mini_curriculum_heads import _boundary, _iteration, _parameters, _publish
    from .nap_sampling import _private_read, policy_source_identity

    _stop(cancelled)
    _boundary(brain, "Mini whole-task practice credit")
    inventory = mini_practice_inventory(brain)
    if targets != tuple((path, view) for path, view, _owner in inventory):
        raise ValueError("Mini practice lost its actual sampled decision projections")
    owners = tuple(owner for _path, _view, owner in inventory)
    before_rows = mini_practice_stream_rows(brain, owners)
    before = mini_practice_stream_digest(before_rows)
    bindings = tuple((owner, row[1]) for owner, row in zip(owners, before_rows, strict=True))
    embedding = brain.decoder.action_argument_head.token_embedding
    if (type(token_ids) is not tuple or token_ids != tuple(sorted(set(token_ids)))
            or any(type(index) is not int or not 0 <= index < embedding.num_embeddings for index in token_ids)):
        raise ValueError("Mini practice argument prefixes lost their authentic byte IDs")
    working = brain.working_attention_pager
    count, total_loss = 0, 0.
    with torch.inference_mode(False), brain.resource_policy.reserve_ram(
            65536 + len(token_ids) * (embedding.embedding_dim * 8 + 1024), "Mini practice frozen argument token activity"):
        frozen = {}
        if token_ids:
            with _private_read(brain):
                values = embedding(torch.tensor(token_ids, dtype=torch.long))
                frozen = dict(zip(token_ids, values.split(1), strict=True))
        if policy_source_identity(brain) != source:
            raise ValueError("Mini practice lost its unchanged sampled native policy")
        with torch.enable_grad(), mini_owner_learning(brain.core_pager, bindings) as updates:
            parameters = _parameters(updates)
            objective = iter(terms(frozen))
            try:
                while True:
                    _stop(cancelled)
                    with _iteration(inventory[0][1]), working.activate(cancelled=cancelled), working.saved_activation_hooks():
                        try:
                            term = next(objective)
                        except StopIteration:
                            break
                        if type(term) is _MiniArgumentObjective:
                            total_loss += term.accumulate(brain, cancelled)
                        elif type(term) is torch.Tensor and term.ndim == 0 and term.requires_grad:
                            total_loss += float(term.detach())
                            term.backward()
                        else:
                            raise ValueError("Mini practice requires an actual differentiable scalar objective")
                        if not math.isfinite(total_loss):
                            raise ValueError("Mini practice objective must be finite")
                        count += 1
                        del term
            finally:
                objective.close()
            if not count:
                raise ValueError("Mini practice cannot publish without verified objective terms")
            changed = set()
            with torch.no_grad():
                for parameter in parameters:
                    gradient = parameter.grad
                    if gradient is None:
                        continue
                    if not bool(torch.isfinite(gradient).all()):
                        raise ValueError("Mini practice native adjoint must be finite")
                    # Do not publish a mere revision bump when the master
                    # addition rounds back to the exact existing value.
                    proposed = parameter.add(gradient, alpha=-learning_rate)
                    if not torch.equal(proposed, parameter):
                        parameter.copy_(proposed)
                        changed.add(id(parameter))
            _publish(updates, changed)
            _boundary(brain, "Mini whole-task practice publication")
            _stop(cancelled)
    return _MiniPracticeUpdate(source, before, mini_practice_stream_sha256(brain, owners),
                               mini_practice_owner_descriptors(inventory), count, total_loss)
