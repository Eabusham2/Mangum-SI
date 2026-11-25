"""Actual Basic media objectives over the existing single native brain.

The shared image/audio/video losses, stream decoders and sensory admission
remain in Brain._train_media. This participant supplies only its real packed
Step and source-bound private RNG activity. It creates no model, learned
floating master, optimizer, alternate codec or independently seeded learner.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import math
import threading
import weakref

import torch
from torch.nn import functional as F

from .basic_activity import activity_binding
from .basic_packed_owner import BasicSourceIntegrityError, _BasicOutputStorage, _Fence, _safe_bytes


_KEY = object()
_CURRENT = ContextVar("omni_actual_basic_media_learning", default=None)
_ISSUED, _CUSTODY = weakref.WeakSet(), set()
_ORIGINS = weakref.WeakKeyDictionary()
_OUTPUTS = weakref.WeakSet()
_SPEECH_GENERATORS = weakref.WeakKeyDictionary()
_SPEECH_COMPONENT = ContextVar("omni_actual_basic_speech_sampling_codec", default=None)


class _MediaOutput(_BasicOutputStorage):
    """Same canonical owner storage lifetime, including unknown RAM RETURN."""
    def __init__(self, owner):
        super().__init__(owner)
        from .basic_tables import _RAM_OWNERS
        self.policy, self.grant_field = owner._policy, "lease"
        _RAM_OWNERS.add(self); _OUTPUTS.add(self)
    def retry_cleanup(self):
        from .basic_tables import _RAM_PENDING
        pending = _RAM_PENDING.get(self)
        if pending is not None:
            source = self.owner._active_source
            if not self.owner._releasing_outputs or source is None or source._operation != "cleanup":
                raise RuntimeError("Basic media output admission retires only with its actual owner cleanup")
            pending.close()
        return super().retry_cleanup()


def basic_media_output_pending(value):
    from .basic_tables import _RAM_PENDING
    return type(value) is _MediaOutput and value in _OUTPUTS and value in _RAM_PENDING


def basic_media_domain(brain):
    from .basic_learning import basic_domain_for_brain
    return basic_domain_for_brain(brain)


def _component_binding(component):
    from .basic_native_factory import _OWNER_DOMAINS, basic_brain_binding
    from .basic_packed_owner import BasicPackedOwner
    from .basic_connected_factory import basic_connected_media_binding
    connected = basic_connected_media_binding(component)
    if connected is not None: return connected
    owner = getattr(component, "encoder_projection", None)
    if type(owner) is not BasicPackedOwner: return None
    domain = _OWNER_DOMAINS.get(owner)
    if domain is None: raise BasicSourceIntegrityError("Basic media projection lost its actual domain")
    brain, _plan = basic_brain_binding(domain)
    if not any(component is getattr(brain.modalities, name) for name in ("image", "audio", "video")):
        raise TypeError("Basic media RNG cannot borrow a different codec/model")
    return domain, brain, owner, next(name for name in ("image", "audio", "video")
        if component is getattr(brain.modalities, name)), None


def _component_domain(component):
    binding = _component_binding(component)
    return None if binding is None else binding[0]


class _BasicMediaStep:
    def __init__(self, key, brain, step, target, fingerprint, kind, window, index):
        if key is not _KEY: raise TypeError("Basic media participants have no public issuer")
        from .basic_learning import require_basic_learning_step, _ACTIVE
        from .basic_native_factory import basic_brain_binding
        require_basic_learning_step(step)
        actual, _plan = basic_brain_binding(step.domain)
        if (actual is not brain or _ACTIVE.get() is not step or step.phase != "collecting"
                or type(target) is not torch.Tensor or target.device.type != "cpu" or target.dtype != torch.float32
                or type(fingerprint) is not str or not fingerprint or len(fingerprint) > 4096 or "\0" in fingerprint
                or kind not in ("image", "audio", "video") or type(window) is not int or window < 1
                or type(index) is not int or index < 0):
            raise TypeError("Basic media learning needs its actual existing Step and source-window target")
        self.brain, self.domain, self.step, self.target = brain, step.domain, step, target
        self.fingerprint, self.kind, self.window, self.index = fingerprint, kind, window, index
        self.thread, self.closed, self._busy, self._closing = threading.get_ident(), False, False, False
        self.binding, self.digest = activity_binding(target, allow_grad=False), step.activity_digest(target)
        self._outputs = []
        _ISSUED.add(self); _CUSTODY.add(self)
        _ORIGINS[self] = (brain, step.domain, step, target, self.thread, self.binding, self.digest,
            fingerprint, kind, window, index)

    def require(self):
        from .basic_learning import require_basic_learning_step, _ACTIVE
        from .basic_native_factory import basic_brain_binding
        original = _ORIGINS.get(self)
        if (self not in _ISSUED or original is None or self.closed or _CURRENT.get() is not self
                or self.brain is not original[0] or self.domain is not original[1] or self.step is not original[2]
                or self.target is not original[3] or self.thread != original[4] or threading.get_ident() != original[4]
                or self.binding is not original[5] or self.digest is not original[6]
                or (self.fingerprint, self.kind, self.window, self.index) != original[7:]):
            raise BasicSourceIntegrityError("Basic media lost its original actual target/Step/host issuer")
        step = require_basic_learning_step(self.step)
        if (_ACTIVE.get() is not step or step.domain is not self.domain or step.phase != "collecting"
                or step._failed or step._closing or step._admitting or self._busy
                or basic_brain_binding(self.domain)[0] is not self.brain
                or activity_binding(self.target, allow_grad=False) != self.binding
                or step.activity_digest(self.target) != self.digest):
            raise BasicSourceIntegrityError("Basic media target/source changed during its actual objective")
        step.snapshot.require_original(step, verify_bytes=True)
        return self

    def component(self, component):
        self.require()
        binding = _component_binding(component)
        if (binding is None or binding[0] is not self.domain or binding[1] is not self.brain
                or binding[3] != self.kind):
            raise TypeError("Basic media objective borrowed another actual modality/brain")
        return binding

    def _admit(self, amount, purpose, *, component, values=()):
        from .basic_tables import _reserve
        owner = self.component(component)[2]
        admission = _MediaOutput(owner)
        self._outputs.append(admission)  # Both actual owner and frame retain BEFORE reserve.
        self._busy, self.step._admitting = True, True
        fence = _Fence(values) if values else None
        try:
            if fence is not None: fence.enter()
            with self.step.snapshot._activity_callback(): _reserve(admission, _safe_bytes(amount), purpose)
        finally:
            if fence is not None: fence.close()
            self._busy, self.step._admitting = False, False
        self.require()
        return admission

    def random(self, component, reference, *, integer_high=None):
        self.require()
        if (type(reference) is not torch.Tensor or reference.device.type != "cpu" or reference.dtype != torch.float32
                or integer_high is not None and (type(integer_high) is not int or integer_high < 1)):
            raise TypeError("Basic media draws require actual CPU activity and a positive prefix extent")
        shape = tuple(reference.shape) if integer_high is None else (int(reference.shape[0]),)
        amount = _safe_bytes(math.prod(shape) * (4 if integer_high is None else 8) + 65536)
        owner = self.component(component)[2]
        admission = self._admit(amount, "Basic actual source-bound media random activity",
            component=component, values=(reference,))
        generator = self.step.require_trial_generator(owner)
        value = (torch.randn(shape, dtype=torch.float32, device="cpu", generator=generator)
            if integer_high is None else torch.randint(0, integer_high, shape, dtype=torch.int64, device="cpu", generator=generator))
        admission.bind(value)
        self.require()
        if self.step.require_trial_generator(owner) is not generator:
            raise BasicSourceIntegrityError("Basic media draw changed its actual private trial generator")
        return value

    def sample(self, logits, generator):
        self.require()
        current = _SPEECH_COMPONENT.get()
        if current is None or current[0] is not self:
            raise RuntimeError("Basic speech IDs require the actual current codec sampling call")
        codec = current[1]
        owner = self.component(codec)[2]
        issued = _SPEECH_GENERATORS.get(self)
        generator_owner = owner if issued is None else issued[2]
        if (issued is not None and issued[1] is not generator
                or generator is not self.step.require_trial_generator(generator_owner) or type(logits) is not torch.Tensor
                or logits.device.type != "cpu" or logits.dtype != torch.float32 or logits.ndim != 3
                or logits.shape[-1] < 2 or not bool(torch.isfinite(logits).all())):
            raise TypeError("Basic speech sampling requires the same actual codec logits/private Step RNG")
        batch, length, choices = map(int, logits.shape)
        admission = self._admit(_safe_bytes(logits.numel() * 24 + batch * length * 16 + 65536),
            "Basic actual source-bound speech categorical activity", component=codec, values=(logits,))
        with torch.no_grad():
            probabilities = F.softmax(logits, dim=-1).reshape(batch * length, choices)
            value = torch.multinomial(probabilities, 1, generator=generator).reshape(batch, length)
        admission.bind(value)
        self.require()
        if self.step.require_trial_generator(generator_owner) is not generator:
            raise BasicSourceIntegrityError("Basic speech sampling changed its actual trial RNG owner")
        return value

    def close(self):
        if self.closed: return
        original = _ORIGINS.get(self)
        if (self not in _ISSUED or original is None or self.brain is not original[0] or self.domain is not original[1]
                or self.step is not original[2] or self.target is not original[3] or threading.get_ident() != original[4]):
            raise BasicSourceIntegrityError("Basic media cleanup lost its actual original actor")
        if self._busy or self._closing: raise RuntimeError("Basic media cleanup cannot reenter")
        self._closing = True
        try:
            # Mark outputs inactive, not released. The actual canonical
            # owner's existing explicit fenced cleanup waits for every real
            # Tensor storage to expire, and retains unknown grant outcomes.
            for output in self._outputs: output.close()
            self._outputs.clear()
            _SPEECH_GENERATORS.pop(self, None)
            self.closed = True; _CUSTODY.discard(self)
        finally: self._closing = False


@contextmanager
def basic_media_training(brain, target, *, fingerprint, kind, window, step):
    """Nested objective prefix in the SAME early operation, never a new Root."""
    from .basic_learning import basic_packed_online_step, _current_brain_operation
    domain = basic_media_domain(brain)
    if domain is None: raise TypeError("Basic media training requires its actual native brain")
    operation = _current_brain_operation(brain, domain)
    if operation is None: raise RuntimeError("Basic media must enter its early operation before cue/source processing")
    value = None
    with basic_packed_online_step(tuple(brain._trainable_modules())) as owned:
        value = _BasicMediaStep(_KEY, brain, owned, target, fingerprint, kind, window, step)
        token = _CURRENT.set(value)
        fence = _Fence((target,))
        try:
            fence.enter()
            yield owned
        finally:
            try:
                fence.close()
                value.close()
            finally: _CURRENT.reset(token)


def basic_media_random(component, reference, *, integer_high=None):
    domain = _component_domain(component)
    if domain is None: return NotImplemented
    value = _CURRENT.get()
    if value is None: raise RuntimeError("Basic media training randomness has no actual source-window Step")
    value.component(component)
    return value.random(component, reference, integer_high=integer_high)


def basic_speech_generator(codec):
    if _component_domain(codec) is None: return NotImplemented
    value = _CURRENT.get()
    if value is None: raise RuntimeError("Basic paired speech needs its actual media objective")
    owner = value.component(codec)[2]
    generator = value.step.require_trial_generator(owner)
    previous = _SPEECH_GENERATORS.get(value)
    if previous is not None and (previous[0] is not codec or previous[1] is not generator or previous[2] is not owner):
        raise BasicSourceIntegrityError("Basic speech cannot replace its actual one-graph generator issuer")
    _SPEECH_GENERATORS[value] = codec, generator, owner
    return generator


def basic_media_codec_sample(logits, generator):
    value = _CURRENT.get()
    if value is None: return NotImplemented
    value.require()
    if value.kind != "audio": raise RuntimeError("Basic speech sampling cannot borrow another media objective")
    return value.sample(logits, generator)


@contextmanager
def basic_speech_sampling(codec, *, final_prediction=False):
    """No fake derivative for outputs used only by nondifferentiable IDs."""
    if _component_domain(codec) is None:
        yield
        return
    value = _CURRENT.get()
    if value is None:
        yield  # Ordinary no-learning generation is unchanged.
        return
    value.component(codec)
    token = _SPEECH_COMPONENT.set((value, codec))
    try:
        with nullcontext() if final_prediction else torch.no_grad(): yield
    finally: _SPEECH_COMPONENT.reset(token)


def basic_speech_working_bytes(codec, target):
    """Price the existing composite waveform graph from its real leaves."""
    binding = _component_binding(codec)
    if binding is None: return NotImplemented
    value = _CURRENT.get()
    if value is None: raise RuntimeError("Basic speech graph admission requires its actual media objective")
    value.component(codec)
    from .connected_regions import _ConnectedMediaModule
    pending, leaves = [codec], []
    while pending:
        current = pending.pop()
        value.component(current)
        if type(current) is _ConnectedMediaModule:
            pending.extend(region.modalities.audio for region in current.hub.connected_decoder.regions)
        else: leaves.append(current)
    batch, width = int(target.shape[0]), int(target.element_size())
    total = target.numel() * width * 64
    for leaf in leaves:
        tokens = int(leaf.latent_samples)
        heads = sum(int(block.heads) for block in leaf.token_generator.blocks)
        total += 3 * batch * heads * tokens * tokens * width * 8
        total += batch * int(leaf.samples) * width * 64
    return _safe_bytes(total)


__all__ = ["basic_media_domain", "basic_media_training", "basic_media_random", "basic_speech_generator",
    "basic_media_codec_sample", "basic_speech_sampling", "basic_media_output_pending", "basic_speech_working_bytes"]


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
