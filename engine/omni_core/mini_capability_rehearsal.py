"""The solo Mini implementation of the shared declared-head transaction."""
from __future__ import annotations

from contextlib import contextmanager
import math

import torch
import torch.nn.functional as F

from .capability_rollback import CapabilityRollbackSnapshot
from .generation_invocation import GenerationInvocation, GenerationMetadataOwner
from .ground_up import GROUND_UP_ACTION_EXAMPLES, GROUND_UP_TOOL_NEGATIVE_EXAMPLES, GROUND_UP_TOOL_TRAJECTORIES
from .mini_application_checkpoint import capture_mini_scoped_publications, restore_mini_scoped_beforeimage
from .mini_curriculum_heads import _boundary, _cancelled, _gradient_step, _host, _iteration, _parameters, _publish
from .mini_native_linear import mini_owner_learning


class MiniCapabilityReplay(CapabilityRollbackSnapshot):
    """Hold one exact before-image through deployed evaluation of the QAT candidate."""

    def __init__(self, brain, heads):
        host = _host(brain)
        descriptor = brain.config.native_architecture
        self.working = brain.working_attention_pager
        if (type(descriptor) is not dict or descriptor.get("formatVersion") != 8
                or getattr(brain, "_connected_regions", None) is not None
                or self.working is not host.forest.decoder.working_attention_pager
                or self.working.resource_policy is not host.memory.policy
                or host.memory.policy is not brain.resource_policy):
            raise ValueError("Mini capability rehearsal requires the original solo format-8 owner")
        self._mini_publications = capture_mini_scoped_publications(brain, heads.values())
        super().__init__(brain, heads, label="Mini native capability retention transaction")

    @contextmanager
    def read_scope(self):
        with torch.inference_mode(False), torch.no_grad(), self.working.activate():
            yield

    def read_samples(self, sampler):
        # Charge retained detached features and the bounded typed JSON/structural
        # sample envelopes through candidate evaluation, not only extraction.
        config, route = self.brain.config, self.heads["tool_route_head"]
        action_rows, argument_rows = len(GROUND_UP_ACTION_EXAMPLES), len(GROUND_UP_TOOL_TRAJECTORIES)
        route_rows = argument_rows + len(GROUND_UP_TOOL_NEGATIVE_EXAMPLES)
        estimate = (131072 + action_rows * (128 * (config.d_model + config.idea_dim) + 8192)
                    + route_rows * (512 + 128 * (config.vsa_dim + config.idea_dim))
                    + argument_rows * (16 * route.feature_width + 8192))
        self._lease(estimate, "Mini declared capability detached features")
        owners = tuple((name, module) for name, module in self.brain.decoder.named_modules()
                       if isinstance(module, GenerationMetadataOwner))
        frame = GenerationInvocation(owners, restored={name: {} for name, _ in owners})
        try:
            with self.read_scope(), frame.activate():
                return sampler(self.brain)
        finally:
            frame.close_ultra_activity()

    def check_cancelled(self):
        _cancelled(self.brain)

    def train_candidate(self, samples, active_heads, steps, baseline_route_loss):
        language, internal, targets, routes, route_targets, arguments = samples
        action, internal_action, route, argument = (self.heads[name] for name in (
            "action_policy", "internal_action_policy", "tool_route_head", "action_argument_head"))
        route_active = "tool_route_head" in active_heads
        argument_active = bool(arguments) and "action_argument_head" in active_heads
        roots = [action, internal_action]
        if route_active:
            roots.extend((route.internal_query, route.candidate))  # Never the legacy text query.
        if argument_active:
            roots.append(argument)
        modules = {member for head in roots for member in head.modules()}
        bindings = tuple((owner, seal.revision) for owner, seal in self._mini_publications if owner in modules)
        rate, clip = float(self.brain.config.learning_rate), float(self.brain.config.grad_clip)
        if not math.isfinite(rate) or rate <= 0 or not math.isfinite(clip) or clip <= 0:
            raise ValueError("Mini capability rehearsal requires positive finite learning and clip settings")
        last_losses = {}

        def objective(step):
            action_loss = .5 * (F.cross_entropy(action(language), targets)
                                + F.cross_entropy(internal_action(internal), targets))
            route_loss = F.cross_entropy(route.forward_internal(routes), route_targets) if route_active else None
            terms = [action_loss]
            if route_loss is not None:
                terms.append(route_loss)
            if argument_active:
                terms.append(argument.supervised_loss(*arguments[step % len(arguments)]))
            loss = torch.stack(terms).mean()
            last_losses.update(actionLoss=float(action_loss.detach()), jointLoss=float(loss.detach()),
                routeLoss=baseline_route_loss if route_loss is None else float(route_loss.detach()))
            return loss

        with torch.inference_mode(False), torch.enable_grad(), mini_owner_learning(self.brain.core_pager, bindings) as updates:
            parameters, changed = _parameters(updates), set()
            for step in range(steps):
                _boundary(self.brain, "declared-capability-replay")
                with _iteration(action.hidden):
                    changed.update(_gradient_step(lambda: objective(step), parameters, rate, clip, self.working))
            _publish(updates, changed)
            _cancelled(self.brain)

        eligible = {owner for owner, _ in bindings}
        observed = capture_mini_scoped_publications(self.brain, self.heads.values())
        if (tuple(owner for owner, _ in observed) != tuple(owner for owner, _ in self._mini_publications)
                or any(now is not before and owner not in eligible
                    for (owner, now), (_, before) in zip(observed, self._mini_publications, strict=True))):
            raise RuntimeError("Mini capability candidate changed a protected or foreign owner")
        return steps if argument_active else 0, last_losses

    def restore_modules(self, modules):
        if tuple(modules) != tuple(self.heads) or any(modules[name] is not head for name, head in self.heads.items()):
            raise RuntimeError("Mini capability rollback lost its original heads")
        super().restore()

    def restore(self):
        try:
            restore_mini_scoped_beforeimage(self.brain, self.heads, self)
            if capture_mini_scoped_publications(self.brain, self.heads.values()) != self._mini_publications:
                raise RuntimeError("Mini capability rollback did not restore the exact owner revisions and digests")
        except BaseException:
            self.brain._native_execution_restore_required = True
            raise
