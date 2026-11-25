"""One actual source-owned media invocation from its ORIGINAL saved cue/RNG.

No caller tensor, serialized permission or current-state cue reconstruction is
accepted. The permit is issued only by the genuine native Worker job after
its selected intent and actual Main authorization are both established.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import copy
import threading
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .media_randomness import MediaRandomScope, _Generator, _SCOPE


_KEY, _ACTIVE = object(), ContextVar("omni_original_inherited_media_invocation", default=None)
_PERMITS = weakref.WeakSet()
_JOB_PERMITS = weakref.WeakKeyDictionary()


def _tensors(value):
    if isinstance(value, torch.Tensor): yield value
    elif type(value) in (tuple, list):
        for item in value: yield from _tensors(item)
    elif type(value) is dict:
        for item in value.values(): yield from _tensors(item)


class _CueReadFence(TorchDispatchMode):
    def __init__(self, binding):
        self.storages = {value.geometry[0] for value in (binding.cue, binding.generation_cue, binding.rng_state)}

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        for index, argument in enumerate(function._schema.arguments):
            alias = argument.alias_info
            if alias is not None and alias.is_write:
                value = args[index] if index < len(args) else kwargs.get(argument.name)
                if any(tensor.untyped_storage()._cdata in self.storages for tensor in _tensors(value)):
                    raise RuntimeError("original inherited media cue/RNG-state buffers are read-only")
        return function(*args, **kwargs)


class _OriginalMediaRandomness(MediaRandomScope):
    def __init__(self, permit):
        super().__init__("cpu", cancelled=permit.cancelled)
        self.permit = permit
        self.original_used = False

    def generator(self, seed):
        self.check(); self.permit.require_origin(self.permit.choice)
        # Derived tile/window seeds are supplied by the SAME existing native
        # producer. They are not selected by RPC/retry or a second sampler.
        if type(seed) is not int: raise ValueError("original media producer supplied a nonintegral seed")
        if not self.original_used and seed == self.permit.binding.seed:
            raw = self.permit.binding.generator
            self.original_used = True
        else:
            raw = torch.Generator(device="cpu").manual_seed(seed)
        ordinal = self.generators; self.generators += 1
        self._record(["generator", ordinal, int(seed), "cpu"])
        return _Generator(raw, self, ordinal)


class OriginalInheritedImaginationGeneration:
    def __init__(self, key, job):
        if key is not _KEY: raise TypeError("original media generation needs its actual native job issuer")
        from .ultra_inherited_imagination import _CHOICE_BINDINGS, _CHOICE_PROGRESS
        job.require_generation_boundary()
        self.job, self.intent, self.choice = job, job.intent, job.intent.choice
        self.choice.require()
        self.binding = _CHOICE_BINDINGS[self.choice]
        self.source, self.root, self.snapshot = job.source, job.root, job.session.source_snapshot
        self.thread, self.used, self.running, self.completed = threading.get_ident(), False, False, False
        self.final_rng_sha = None
        self.cancelled = job.cancelled
        self.randomness = _OriginalMediaRandomness(self)
        _PERMITS.add(self)
        _CHOICE_PROGRESS[self.choice] = self

    def require_origin(self, choice):
        from .ultra_inherited_imagination import _tensor_sha
        if (type(self) is not OriginalInheritedImaginationGeneration or self not in _PERMITS or choice is not self.choice
                or threading.get_ident() != self.thread or choice.snapshot is not self.snapshot
                or choice.source is not self.source or choice.root is not self.root
                or choice.generator is not self.binding.generator):
            raise RuntimeError("original media invocation lost its actual selected source/generator owner")
        self.binding.cue.require(choice.cue)
        self.binding.generation_cue.require(choice.generation_cue)
        self.binding.rng_state.require(choice.rng_state)
        if (_tensor_sha(choice.cue, self.binding.cue) != self.binding.cue_sha
                or _tensor_sha(choice.generation_cue, self.binding.generation_cue) != self.binding.generation_cue_sha
                or _tensor_sha(choice.rng_state, self.binding.rng_state) != self.binding.rng_sha):
            raise ValueError("original media invocation's retained cue/initial RNG bytes changed")
        if self.completed or not self.used:
            from .ultra_inherited_imagination import _bind_cpu
            state = self.binding.generator.get_state()
            expected = self.final_rng_sha if self.completed else self.binding.rng_sha
            if _tensor_sha(state, _bind_cpu(state, torch.uint8, self.binding.rng_state.shape)) != expected:
                raise ValueError("finished original media RNG advanced outside its genuine invocation")

    def prepared(self, brain, *, modality, prompt, concept_ids, concept_id_view, source_turn_id, input_path, settings, seed):
        if (_ACTIVE.get() is not self or not self.running or self.used or brain is not self.source
                or self.job.session.source_snapshot is not self.snapshot):
            raise RuntimeError("media cannot consume a caller cue, another invocation or a replayed permit")
        self.require_origin(self.choice)
        arguments = self.intent.record["arguments"]
        expected_settings = {"outputMode": "auto", **copy.deepcopy(arguments.get("settings", {}))}
        if (modality != arguments["modality"] or prompt != arguments.get("prompt", "") or input_path
                or concept_ids != arguments.get("conceptIds") or concept_id_view != arguments.get("conceptIdView")
                or source_turn_id != arguments.get("sourceTurnId", "") or settings != expected_settings
                or seed is not None and seed != self.binding.seed):
            raise ValueError("media execution changed its original source-owned selected operands")
        self.snapshot.participant(self.source).require(self.source)
        self.used = True  # Before any media allocation/forward or callback.
        return (self.choice.generation_cue,
            {"kind": "original-native-inherited-generation-cue", "sourceBrainId": self.source.brain_id,
                "sourceTurnId": self.intent.record["sourceTurnId"], "choiceRef": copy.deepcopy(self.choice.source_ref),
                "choiceSha256": self.intent.record["choiceSha256"]}, self.binding.seed)

    def produce(self, prepared, producer, cancelled, started_at):
        from .media_artifact_operation import media_artifact_scope, _SCOPE as effect_scope
        if (_ACTIVE.get() is not self or not self.running or not self.used or effect_scope.get() is not None
                or prepared.get("idea") is not self.choice.generation_cue or prepared.get("seed") != self.binding.seed
                or prepared.get("modality") != self.intent.record["arguments"]["modality"]):
            raise RuntimeError("native media producer lost its original prepared source invocation")
        self.require_origin(self.choice)
        with media_artifact_scope(self.job.effects):
            # SAME local Brain.generate_modality producer, original owner/home.
            # A second automatic private-layout/model route is not substituted.
            return producer(prepared["idea"], None, None, cancelled, started_at)

    @contextmanager
    def execution(self):
        if self.running or self.used or self.completed or _ACTIVE.get() is not None or _SCOPE.get() is not None:
            raise RuntimeError("original media invocation cannot replay or borrow another RNG scope")
        self.job.require_generation_boundary()
        self.require_origin(self.choice)
        self.running = True
        token = _ACTIVE.set(self)
        try:
            self.job.effects.begin_producer(self)
            with _CueReadFence(self.binding), self.randomness.activate():
                yield self
            if not self.used: raise RuntimeError("original media invocation never consumed its real cue")
            from .ultra_inherited_imagination import _tensor_sha, _bind_cpu
            state = self.binding.generator.get_state()
            self.final_rng_sha = _tensor_sha(state, _bind_cpu(state, torch.uint8, self.binding.rng_state.shape))
            self.completed = True
            self.require_origin(self.choice)
        finally:
            _ACTIVE.reset(token)
            self.running = False
            if self.job.effects.producer_exit is not None: self.job.effects.end_producer(self)


class DeferredInheritedImaginationGeneration:
    """Exact original cue/RNG + a NEW actual current operation/rollback.

    The selected membership/family DATA is not this permit's issuer. Only the
    real normal-serial operation with its settled Root pre-forward receipt is.
    """
    def __init__(self, key, operation):
        from .ultra_inherited_imagination_deferred import require_deferred_media_operation
        if key is not _KEY: raise TypeError("deferred media permit needs its real current operation")
        self.operation = require_deferred_media_operation(operation)
        operation.require_generation_boundary()
        self.owner, self.binding = operation.owner, operation.owner.binding
        self.source, self.root, self.snapshot = operation.source, operation.root, operation.snapshot
        self.thread, self.used, self.running, self.completed = threading.get_ident(), False, False, False
        self.final_rng_sha, self.cancelled = None, operation.cancelled
        self.randomness = _DeferredMediaRandomness(self)
        self._retired_operation = None
        _PERMITS.add(self)

    def require_origin(self, owner):
        from .ultra_inherited_imagination import _tensor_sha, _bind_cpu
        if (self not in _PERMITS or type(self) is not DeferredInheritedImaginationGeneration or owner is not self.owner
                or self.owner.binding is not self.binding or threading.get_ident() != self.thread
                or self.operation.owner is not owner or self.operation.source is not self.source
                or self.operation.snapshot is not self.snapshot):
            raise ValueError("deferred media lost its exact original cue/current-operation binding")
        self.operation.require_serial()
        owner.require_cue(initial=not self.used)
        if self.completed:
            state = self.binding.generator.get_state()
            if _tensor_sha(state, _bind_cpu(state, torch.uint8, self.binding.rng_state.shape)) != self.final_rng_sha:
                raise ValueError("deferred original generator advanced after its actual one invocation")

    def prepared(self, brain, *, modality, prompt, concept_ids, concept_id_view, source_turn_id, input_path, settings, seed):
        if _ACTIVE.get() is not self or not self.running or self.used or brain is not self.source:
            raise RuntimeError("deferred media cannot accept a caller cue/replayed/current-state idea")
        self.require_origin(self.owner); self.operation.require_generation_boundary()
        arguments = self.owner.intent_record["arguments"]
        if (modality != arguments["modality"] or prompt != arguments.get("prompt", "") or input_path
                or concept_ids != arguments.get("conceptIds") or concept_id_view != arguments.get("conceptIdView")
                or source_turn_id != arguments.get("sourceTurnId", "")
                or settings != {"outputMode": "auto", **copy.deepcopy(arguments.get("settings", {}))}
                or seed != self.binding.seed):
            raise ValueError("deferred media changed its original authored request/seed")
        self.used = True  # Before ANY original benchmark/decoder forward.
        return self.binding.generation_cue.tensor, {"source": "original-native-inherited-generation-cue",
            "promptProvided": bool(arguments.get("prompt", "").strip()),
            "activeAssemblyCount": len(arguments.get("conceptIds") or ()),
            "sourceBrainId": self.owner.intent_record["sourceBrainId"], "sourceTurnId": self.owner.intent_record["sourceTurnId"],
            "choiceRef": copy.deepcopy(self.owner.intent_record["choiceRef"]), "choiceSha256": self.owner.intent_record["choiceSha256"]}, self.binding.seed

    def produce(self, prepared, producer, cancelled, started_at):
        from .media_artifact_operation import media_artifact_scope, _SCOPE as effect_scope
        if (_ACTIVE.get() is not self or not self.running or not self.used or effect_scope.get() is not None
                or prepared.get("idea") is not self.binding.generation_cue.tensor or prepared.get("seed") != self.binding.seed
                or prepared.get("modality") != self.owner.intent_record["arguments"]["modality"]):
            raise RuntimeError("deferred media producer changed its actual original preparation")
        self.require_origin(self.owner)
        self.operation.family.require_current(self.snapshot, self.operation.selection)
        with media_artifact_scope(self.operation.effects):
            return producer(prepared["idea"], None, None, cancelled, started_at)

    @contextmanager
    def execution(self):
        if self.running or self.used or self.completed or _ACTIVE.get() is not None or _SCOPE.get() is not None:
            raise RuntimeError("deferred media cannot replay its original RNG/forward")
        self.operation.require_generation_boundary(); self.require_origin(self.owner)
        self.running = True
        token = _ACTIVE.set(self)
        try:
            self.operation.effects.begin_producer(self)
            with _CueReadFence(self.binding), self.randomness.activate(): yield self
            if not self.used: raise RuntimeError("deferred media never consumed its original cue")
            from .ultra_inherited_imagination import _tensor_sha, _bind_cpu
            state = self.binding.generator.get_state()
            self.final_rng_sha = _tensor_sha(state, _bind_cpu(state, torch.uint8, self.binding.rng_state.shape))
            self.completed = True
            self.require_origin(self.owner)
        finally:
            _ACTIVE.reset(token); self.running = False
            if self.operation.effects.producer_exit is not None: self.operation.effects.end_producer(self)

    def retire(self, operation):
        from .ultra_complete_commit import require_complete_publication_disposition
        if self._retired_operation is not None:
            if self._retired_operation() is not operation: raise ValueError("deferred permit retirement ACK changed its exact actual owner")
            return
        if self.operation is not operation or self.running or not self.completed or operation.snapshot is not None:
            raise RuntimeError("deferred media cannot retire an active/uncertain current permit")
        require_complete_publication_disposition(operation.artifact_receipt, operation.root_owner, global_root=True, settled=True, durable=True)
        self.binding = self.owner = self.source = self.root = self.snapshot = self.operation = self.cancelled = None
        self.randomness.permit = None
        self.randomness.cancelled = lambda: False
        self._retired_operation = weakref.ref(operation)


class _DeferredMediaRandomness(MediaRandomScope):
    def __init__(self, permit):
        super().__init__("cpu", cancelled=permit.cancelled)
        self.permit = permit
        self.original_used = False

    def generator(self, seed):
        self.check(); self.permit.require_origin(self.permit.owner)
        if type(seed) is not int: raise ValueError("deferred original producer supplied a nonintegral derived seed")
        if not self.original_used and seed == self.permit.binding.seed:
            raw = self.permit.binding.generator; self.original_used = True
        else: raw = torch.Generator(device="cpu").manual_seed(seed)
        ordinal = self.generators; self.generators += 1
        self._record(["generator", ordinal, int(seed), "cpu"])
        return _Generator(raw, self, ordinal)


def deferred_imagination_generation(operation):
    from .ultra_inherited_imagination_deferred import require_deferred_media_operation
    operation = require_deferred_media_operation(operation)
    previous = operation.permit
    if previous is not None: return previous
    value = DeferredInheritedImaginationGeneration(_KEY, operation)
    return value


def original_imagination_generation(job):
    from .ultra_inherited_imagination_job import require_inherited_imagination_job
    job = require_inherited_imagination_job(job)
    previous = _JOB_PERMITS.get(job)
    if previous is not None: return previous  # SAME consumed permit cannot run twice.
    value = OriginalInheritedImaginationGeneration(_KEY, job)
    _JOB_PERMITS[job] = value
    return value


def retire_imagination_generation_progress(value, choice):
    if (type(value) is not OriginalInheritedImaginationGeneration or value not in _PERMITS or value.choice is not choice
            or value.running or choice.phase != "retiring" or not choice.busy):
        raise RuntimeError("original media invocation cannot retire during compute or outside exact choice cleanup")
    value.binding = value.choice = value.source = value.root = value.snapshot = None
    value.cancelled = None
    value.randomness.permit = None
    value.job = None


def require_imagination_generation_permit(value, brain):
    if (type(value) not in (OriginalInheritedImaginationGeneration, DeferredInheritedImaginationGeneration) or value not in _PERMITS
            or _ACTIVE.get() is not value or value.source is not brain or not value.running):
        raise TypeError("media has no actual original inherited generation invocation")
    return value


def require_imagination_generation_progress(value, choice):
    if type(value) is not OriginalInheritedImaginationGeneration or value not in _PERMITS:
        raise TypeError("imagination RNG progress has no actual original invocation")
    value.require_origin(choice)


__all__ = ["original_imagination_generation", "require_imagination_generation_permit", "require_imagination_generation_progress",
    "retire_imagination_generation_progress"]
