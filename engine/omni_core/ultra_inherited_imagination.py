"""Source-owned inherited imagination INTENT custody, not effect permission.

This first-stage participant retains the original selected source media choice
and binds its real action/prediction to the same child/root complete-parent
CAS. It never generates media, dispatches an artifact, loads a model or
authorizes a host effect.
The public CPU route uses the joined execution, artifact, delivery and
observed-consequence participants. Availability is not lifecycle-test proof;
source/backend custody and commit-before-delivery checks remain mandatory.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import struct
import threading
import weakref


FORMAT = "omni-ultra-inherited-imagination-intent"
# Explicit product availability, not a claim of completed integration tests.
# Archived metadata and caller flags still cannot bypass actual participant
# custody, permissions, resource admission or backend requirements.
_PUBLIC_JOINED = True
_KEY = object()
_ISSUED = weakref.WeakSet()
_CHOICES = weakref.WeakSet()
_SELECTIONS = weakref.WeakSet()
_CHOICE_BINDINGS = weakref.WeakKeyDictionary()
_CHOICE_RECORDS = weakref.WeakKeyDictionary()
_SELECTED = weakref.WeakKeyDictionary()
_RESTORE_ORIGINS = weakref.WeakKeyDictionary()
_CHOICE_PROGRESS = weakref.WeakKeyDictionary()
_INTENT_RECORDS = weakref.WeakKeyDictionary()
_INTENT_PARTICIPANT_DATA = weakref.WeakKeyDictionary()


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def require_public_inherited_imagination():
    if not _PUBLIC_JOINED:
        from .offload import NeuralStateResourcePause
        raise NeuralStateResourcePause("inherited native imagination awaits its exact durable artifact-delivery participant",
            {"paused": True, "recoverable": True, "nativeInheritedImaginationUnqualified": True})


def _cpu_geometry(value, dtype, shape):
    """Metadata BEFORE bytes: no replaced tensor can become the baseline."""
    import torch
    if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.dtype != dtype
            or value.layout != torch.strided or tuple(value.shape) != shape
            or not value.is_contiguous() or value.requires_grad or value.storage_offset() != 0):
        raise ValueError("original imagination tensor lost its exact CPU dtype/geometry")
    storage = value.untyped_storage()
    if storage.nbytes() != math.prod(shape) * value.element_size():
        raise ValueError("original imagination tensor has another backing extent")
    return (storage._cdata, storage.nbytes(), tuple(value.stride()), int(value._version))


@dataclass(frozen=True)
class _CpuBinding:
    tensor: object
    dtype: object
    shape: tuple
    geometry: tuple

    def require(self, value):
        if value is not self.tensor or _cpu_geometry(value, self.dtype, self.shape) != self.geometry:
            raise ValueError("original imagination tensor identity/storage/version changed before reading")


def _bind_cpu(value, dtype, shape):
    return _CpuBinding(value, dtype, shape, _cpu_geometry(value, dtype, shape))


@dataclass(frozen=True)
class _ChoiceBinding:
    cue: _CpuBinding
    generation_cue: _CpuBinding
    rng_state: _CpuBinding
    generator: object
    seed: int
    action: object
    action_sha: str
    cue_sha: str
    generation_cue_sha: str
    rng_sha: str


def _tensor_sha(value, binding):
    binding.require(value)
    digest = hashlib.sha256()
    flat = value.detach().reshape(-1)
    count = max(1, 65536 // value.element_size())
    for start in range(0, flat.numel(), count):
        digest.update(flat[start:start + count].numpy().tobytes())
    return digest.hexdigest()


class UltraInheritedImaginationSelection:
    """Lexical ORIGINAL selected-emitter/ledger producer, not a saved grant."""
    def __init__(self, key, session, ledger, emit):
        if key is not _KEY:
            raise TypeError("selected imagination requires its actual source invocation")
        self.session, self.ledger, self.emit = session, ledger, emit
        self.source, self.root, self.snapshot = session.brain, session.root, session.source_snapshot
        self.thread, self.active, self.used = threading.get_ident(), True, False
        self.ponder_parent = ledger.active_ponder_action_id
        _SELECTIONS.add(self)

    def require(self, brain):
        from .native_action_protocol import NativeActionEmissionLedger
        session = self.session
        session._require()
        if (type(self) is not UltraInheritedImaginationSelection or self not in _SELECTIONS
                or not self.active or self.thread != threading.get_ident()
                or session._imagination_selection is not self or session._call_depth != 1
                or session.brain is not self.source or brain is not self.source or session.root is not self.root
                or session.source_snapshot is not self.snapshot or type(self.ledger) is not NativeActionEmissionLedger
                or self.ledger.turn_id != session.original_turn_id or not callable(self.emit)
                or self.ledger.active_ponder_action_id != self.ponder_parent):
            raise RuntimeError("imagination choice lost its actual selected emitter/ledger boundary")
        if self.ponder_parent is not None and not any(row.get("actionId") == self.ponder_parent
                and row.get("kind") == "ponder" for row in self.ledger.actions.values()):
            raise ValueError("selected imagination lost its original active Ponder parent")
        return session

    def select(self, base_arguments, assembly_ids, enabled, confidence):
        return select_inherited_imagination(self, base_arguments, assembly_ids, enabled, confidence)

    def bind_registered(self, action):
        """Actual visible canonical registration, never a private candidate."""
        from .native_action_protocol import action_fingerprint
        session = self.require(self.source)
        if type(action) is not dict or action.get("kind") != "imagine": return
        fingerprint = action_fingerprint(action)
        choice = session._imagination_choices.get(fingerprint)
        if type(choice) is not UltraInheritedImaginationChoice or choice not in _CHOICES:
            raise ValueError("selected imagination has no original retained producer trace")
        choice.require()
        if (self.ledger.actions.get(fingerprint) is not action or self.ledger.turn_id != session.original_turn_id
                or _sha({key: action[key] for key in ("kind", "toolId", "action", "arguments", "confidence")}) != choice.action_sha):
            raise ValueError("selected imagination is not its actual canonical ledger proposal")
        previous = _SELECTED.get(choice)
        if previous is not None and (previous[0] is not self.ledger or previous[1] is not action):
            raise ValueError("an original imagination choice already belongs to another selected publication")
        _SELECTED[choice] = (self.ledger, action)


@contextmanager
def selected_inherited_imagination(session, ledger, emit):
    """Called only by the real visible activity/Ponder producer, never a branch.

    No flag, caller cue or serialized field issues this owner. The trusted
    production callsite supplies its actual canonical ledger and emitter.
    Expiry ends new selection permission, not a retained choice's custody.
    """
    from .ultra_connected_execution import UltraInheritedExecutionSession
    from .native_action_protocol import NativeActionEmissionLedger
    if type(session) is not UltraInheritedExecutionSession:
        raise TypeError("selected imagination needs the real native inherited session")
    session._require()
    if (session._call_depth != 1 or session._effect_phase or session._effect_releasing
            or session._imagination_selection is not None or type(ledger) is not NativeActionEmissionLedger
            or ledger.turn_id != session.original_turn_id or not callable(emit)
            or session.source_snapshot.state != "retained"):
        raise RuntimeError("imagination cannot acquire a private or foreign selected-producer scope")
    scope = UltraInheritedImaginationSelection(_KEY, session, ledger, emit)
    session._imagination_selection = scope
    try:
        scope.require(session.brain)
        yield scope
    finally:
        scope.active = False
        if session._imagination_selection is scope:
            session._imagination_selection = None


def require_inherited_imagination_selection(value, brain):
    if type(value) is not UltraInheritedImaginationSelection or value not in _SELECTIONS:
        raise TypeError("imagination selection has no actual private producer")
    return value.require(brain)


def select_inherited_imagination(selection, base_arguments, assembly_ids, enabled, confidence):
    """Execute the ORIGINAL source-owned choice once; never accept a caller cue."""
    if type(selection) is not UltraInheritedImaginationSelection or selection not in _SELECTIONS:
        raise TypeError("imagination choice requires its privately issued original selected producer")
    session = selection.require(selection.source)
    if session._call_depth != 1 or session._effect_phase or session._effect_releasing:
        raise RuntimeError("inherited imagination choice is outside its original selected invocation")
    if selection.used:
        raise RuntimeError("the original selected imagination producer cannot be replayed")
    selection.used = True
    choice = UltraInheritedImaginationChoice(_KEY, session, selection)
    session._imagination_choice_custody.append(choice)  # before ANY admission
    try:
        return choice.select(base_arguments, assembly_ids, enabled, confidence)
    except BaseException as error:
        error.retirement_owner = choice
        raise


class UltraInheritedImaginationChoice:
    """Actual original modality/latent/private-RNG producer, no effect rights."""
    def __init__(self, key, session, selection):
        if key is not _KEY: raise TypeError("inherited media choices require their real source issuer")
        self.session, self.source, self.root, self.snapshot = session, session.brain, session.root, session.source_snapshot
        self.selection, self.ledger = selection, None if selection is None else selection.ledger
        self.thread, self.lease, self.cue, self.generator = threading.get_ident(), None, None, None
        self.generation_cue = self.generation_cue_sha = None
        self.rng_state = None
        self.record = self.source_ref = None
        self.action, self.fingerprint, self.cue_sha, self.rng_sha, self.seed = None, None, None, None, None
        self.action_sha = None
        self.phase, self.busy, self.closed = "opening", False, False
        self.media_family = None
        _CHOICES.add(self)

    def require(self):
        session = self.session
        session._require()
        if (type(self) is not UltraInheritedImaginationChoice or self not in _CHOICES or self.closed
                or self.phase not in ("opening", "selected")
                or threading.get_ident() != self.thread or self not in session._imagination_choice_custody
                or session.brain is not self.source or session.root is not self.root or session.source_snapshot is not self.snapshot):
            raise RuntimeError("inherited imagination choice lost its actual source/root owner")
        if self.phase == "selected":
            from .native_action_protocol import action_fingerprint
            import torch
            binding = _CHOICE_BINDINGS.get(self)
            if (type(binding) is not _ChoiceBinding or self.action is not binding.action
                    or self.generator is not binding.generator or type(self.generator) is not torch.Generator
                    or self.generator.device.type != "cpu" or self.seed != binding.seed
                    or (self.action_sha, self.cue_sha, self.generation_cue_sha, self.rng_sha) != (
                        binding.action_sha, binding.cue_sha, binding.generation_cue_sha, binding.rng_sha)):
                raise ValueError("imagination lost its originally issued tensor/private-generator binding")
            # Every original buffer binding is checked BEFORE any raw read or
            # Generator state allocation. A changed field/shape/backing may
            # not trigger an unbounded hash or become a new source baseline.
            binding.cue.require(self.cue)
            binding.generation_cue.require(self.generation_cue)
            binding.rng_state.require(self.rng_state)
            progress = _CHOICE_PROGRESS.get(self)
            current_rng = current_binding = None
            if progress is None:
                current_rng = self.generator.get_state()
                current_binding = _bind_cpu(current_rng, torch.uint8, binding.rng_state.shape)
            else:
                from .ultra_inherited_imagination_generation import require_imagination_generation_progress
                require_imagination_generation_progress(progress, self)
            restored = _RESTORE_ORIGINS.get(self)
            if restored is not None:
                from .ultra_inherited_imagination_restore import require_original_choice_restore
                require_original_choice_restore(restored)
            elif (type(self.selection) is not UltraInheritedImaginationSelection or self.selection not in _SELECTIONS
                    or self.selection.session is not session or self.selection.ledger is not self.ledger):
                raise ValueError("imagination has neither its actual producer nor an actual CURRENT restore owner")
            if (session._imagination_choices.get(self.fingerprint) is not self
                    or _sha(self.action) != self.action_sha or action_fingerprint(self.action) != self.fingerprint
                    or _tensor_sha(self.cue, binding.cue) != binding.cue_sha
                    or _tensor_sha(self.generation_cue, binding.generation_cue) != binding.generation_cue_sha
                    or _tensor_sha(self.rng_state, binding.rng_state) != binding.rng_sha
                    or progress is None and _tensor_sha(current_rng, current_binding) != binding.rng_sha):
                raise ValueError("inherited imagination original selected cue/RNG changed")
            record = _CHOICE_RECORDS.get(self)
            if (record is not None and (self.record is not record[0] or _sha(self.record) != record[1]
                    or self.source_ref != record[2])):
                raise ValueError("inherited imagination original producer trace changed")
        return self

    def select(self, base_arguments, assembly_ids, enabled, confidence):
        self.require()
        if self.phase != "opening" or self.busy or type(base_arguments) is not dict:
            raise RuntimeError("inherited media choice cannot reenter or replace its original arguments")
        from .ultra_host_activity_state import metadata_bound
        from .native_action_protocol import action_fingerprint
        import torch
        if str(self.source.device) != "cpu":
            from .offload import NeuralStateResourcePause
            raise NeuralStateResourcePause("inherited imagination awaits its exact original device cue/RNG participant",
                {"paused": True, "recoverable": True, "nativeInheritedImaginationUnqualified": True})
        if torch.is_grad_enabled():
            raise ValueError("inherited imagination choice requires its actual no-grad CPU source")
        session = self.session
        before_arguments = _sha(base_arguments)
        self.busy = True
        session._effect_phase = True
        try:
            with self.snapshot.protocol_admission():
                self.lease = self.root._ultra_native_host.resources.hooks().acquire(
                    262144 + self.source.config.idea_dim * 4096 + self.source.config.vsa_dim * 64 + metadata_bound(base_arguments) * 8,
                    "Ultra original inherited imagination cue and private RNG")
            self.require()
            self.selection.require(self.source)
            if _sha(base_arguments) != before_arguments:
                raise ValueError("selected source arguments changed during media choice admission")
            # Same production route/selector as the ordinary branch. It runs
            # HERE once so no caller Tensor or later recomputation can supply
            # a fictional saved cue.
            with self.snapshot.mutation():
                self.snapshot.participant(self.source).require(self.source)
                original_idea = self.source._modality_idea("", assembly_ids)
                route = torch.tanh(0.78 * original_idea + 0.22 * self.source.liquid_state.detach())
                modality, scores = self.source.modalities.select_imagination(route, enabled=enabled)
                if any(value.dtype != torch.float32 or value.device.type != "cpu"
                        or tuple(value.shape) != (1, self.source.config.idea_dim) or not bool(torch.isfinite(value).all())
                        for value in (original_idea, route)):
                    raise ValueError("original inherited imagination route has another source geometry")
                self.cue = route.detach().clone()
                # Ordinary generation's base idea and modality selection's
                # liquid-conditioned route are distinct real producer inputs.
                # Retain both NOW; never reconstruct either after a pause.
                self.generation_cue = original_idea.detach().clone()
            self.selection.require(self.source)
            arguments = {**base_arguments,
                **({"conceptIdView": base_arguments["assemblyIdView"], "sourceTurnId": base_arguments["sourceTurnId"]}
                   if "assemblyIdView" in base_arguments else {"conceptIds": base_arguments["assemblyIds"]}),
                "modality": modality, "neuralRoute": {"kind": "exact-ternary-same-brain-head", "scores": scores, "hiddenPrompt": False}}
            self.action = {"kind": "imagine", "toolId": "modality.imagine", "action": "generate",
                "arguments": arguments, "confidence": confidence}
            self.fingerprint = action_fingerprint(self.action)
            self.action_sha = _sha(self.action)
            if self.fingerprint in self.ledger.effect_fingerprints:
                # This new real decision is already suppressed by its actual
                # ledger. Do not replace the FIRST selected cue or allocate a
                # second retained RNG for a duplicate outward effect.
                action = self.action
                session = self.session
                self.busy = False
                self.close(_duplicate=self.selection)
                session._imagination_choice_custody.remove(self)
                return action
            # The real media API's no-effect seed rule, captured NOW under the
            # original source. This private generator is retained, not another
            # global/chat sampler and not a serialized permission.
            material = "%s:%s:%s:%d" % (self.source.brain_id, modality, arguments.get("prompt", ""), self.source.counters["inference_count"])
            self.seed = int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "little") & 0x7fffffff
            from .media_randomness import media_generator, _SCOPE
            if _SCOPE.get() is not None: raise RuntimeError("selected media cannot borrow another operation's RNG")
            self.generator = media_generator("cpu", self.seed)
            if type(self.generator) is not torch.Generator or self.generator.device.type != "cpu":
                raise ValueError("inherited media choice lost its actual private CPU RNG")
            cue_binding = _bind_cpu(self.cue, torch.float32, (1, self.source.config.idea_dim))
            generation_binding = _bind_cpu(self.generation_cue, torch.float32, (1, self.source.config.idea_dim))
            self.rng_state = self.generator.get_state()
            rng_binding = _bind_cpu(self.rng_state, torch.uint8, tuple(self.rng_state.shape))
            if self.rng_state.ndim != 1:
                raise ValueError("original private CPU media generator returned another state geometry")
            self.cue_sha = _tensor_sha(self.cue, cue_binding)
            self.generation_cue_sha = _tensor_sha(self.generation_cue, generation_binding)
            self.rng_sha = _tensor_sha(self.rng_state, rng_binding)
            _CHOICE_BINDINGS[self] = _ChoiceBinding(cue_binding, generation_binding, rng_binding,
                self.generator, self.seed, self.action, self.action_sha, self.cue_sha, self.generation_cue_sha, self.rng_sha)
            if self.fingerprint in self.session._imagination_choices:
                raise RuntimeError("the exact original imagination producer is retained; it cannot be reselected")
            self.session._imagination_choices[self.fingerprint] = self
            self.phase = "selected"
            from .ultra_inherited_imagination_family import prepare_original_media_family
            prepare_original_media_family(self)
            self._publish_original_choice()
            self.require()
            return self.action
        finally:
            session._effect_phase = False
            self.busy = False

    def _publish_original_choice(self):
        from .ultra_inherited_imagination_files import CHOICE_FORMAT, validate_choice
        width = self.source.config.idea_dim
        self.require()
        self.record = validate_choice({"format": CHOICE_FORMAT, "version": 1,
            "sourceBrainId": self.source.brain_id, "sourceTurnId": self.session.original_turn_id,
            "fingerprint": self.fingerprint, "action": copy.deepcopy(self.action),
            "cue": {"dtype": "float32", "shape": [1, width], "values": self.cue.reshape(-1).tolist(), "sha256": self.cue_sha},
            "generationCue": {"dtype": "float32", "shape": [1, width],
                "values": self.generation_cue.reshape(-1).tolist(), "sha256": self.generation_cue_sha},
            "rng": {"backend": "cpu", "seed": self.seed, "stateHex": self.rng_state.numpy().tobytes().hex(),
                "sha256": self.rng_sha}, "generationFamily": copy.deepcopy(self.media_family.data)})
        checksum = _sha(self.record)
        identifier = hashlib.sha256((self.session.original_turn_id + ":" + self.fingerprint).encode()).hexdigest()[:32]
        name = "ultra-inherited-imagination-choice:" + identifier
        # This original producer trace is NOT an emitted action or prediction.
        # Pre-speech Best Pick candidates may copy the proposal, but only the
        # real canonical ledger later issues its selected action identity.
        row = {"id": name, "kind": "ultra-inherited-imagination-choice", "turnId": self.session.original_turn_id,
            "attention_epoch": self.source._attention_epoch(), "choice": self.record}
        _CHOICE_RECORDS[self] = (self.record, checksum, None)
        with self.snapshot.mutation():
            self.snapshot.participant(self.source).require(self.source)
            old = self.source.conversation.payload_by_id("trace", name)
            if old is None: self.source.conversation.append("trace", (row,))
            elif old != row: raise ValueError("original imagination producer conflicts with its immutable source trace")
        self.require()
        self.source_ref = self.source.conversation.entry_reference("trace", name)
        _CHOICE_RECORDS[self] = (self.record, checksum, copy.deepcopy(self.source_ref))

    def close(self, *, _duplicate=None):
        if self.closed: return
        if self.busy: raise RuntimeError("selected imagination cannot retire its own source operation")
        session = self.session
        rebinding = (session._imagination_rebind_scope is session._imagination_rebind_key
            and session._committed and session.source_snapshot.closed)
        if (_duplicate is None and not session._closing and not rebinding or _duplicate is not None and (
                type(_duplicate) is not UltraInheritedImaginationSelection or _duplicate not in _SELECTIONS
                or _duplicate is not self.selection or not _duplicate.active
                or session._imagination_selection is not _duplicate or self.phase != "opening"
                or self.fingerprint not in self.ledger.effect_fingerprints)
                or session._lifetime_thread != threading.get_ident()):
            raise RuntimeError("selected imagination retirement has no exact settlement or suppressed-duplicate owner")
        self.busy = True
        try:
            self.phase = "retiring"
            if self.media_family is not None:
                if self.media_family.phase != "delegated": self.media_family.close()
                self.media_family = None
            arguments = None if self.action is None else self.action["arguments"]
            self.cue = self.generation_cue = self.rng_state = self.generator = None
            _CHOICE_BINDINGS.pop(self, None)  # Drop actual tensor refs before returning their lease.
            _CHOICE_RECORDS.pop(self, None)
            _SELECTED.pop(self, None)
            _RESTORE_ORIGINS.pop(self, None)
            progress = _CHOICE_PROGRESS.pop(self, None)
            if progress is not None:
                from .ultra_inherited_imagination_generation import retire_imagination_generation_progress
                retire_imagination_generation_progress(progress, self)
            if self.lease is not None: self.lease.release(); self.lease = None
            self.closed = True
            if arguments is not None and self.session._imagination_choices.get(self.fingerprint) is self:
                self.session._imagination_choices.pop(self.fingerprint)
            self.action = self.ledger = self.selection = None
            self.record = self.source_ref = None
            self.source = self.root = self.snapshot = self.session = None
        finally: self.busy = False


def _require_selected_action(choice, action):
    from .native_action_protocol import NativeActionEmissionLedger
    selected = _SELECTED.get(choice)
    if selected is None or selected[1] is not action:
        raise ValueError("imagination has no actual selected source action owner")
    if type(selected[0]) is NativeActionEmissionLedger:
        if selected[0].actions.get(choice.fingerprint) is not action:
            raise ValueError("imagination no longer belongs to its actual selected ledger")
    else:
        from .ultra_inherited_imagination_restore import require_restored_imagination_selection
        require_restored_imagination_selection(selected[0], action)


def _selected_prediction(session, action):
    """Resolve actual source ledger authority, never a saved 'verified' flag."""
    from .native_action_protocol import action_fingerprint
    from .ultra_action_outcome import FORMAT as PREDICTION, _effect
    if (type(action) is not dict or action.get("kind") != "imagine"
            or action.get("toolId") != "modality.imagine" or action.get("action") != "generate"
            or type(action.get("arguments")) is not dict):
        raise ValueError("inherited imagination needs its actual selected native media action")
    identifier = action.get("actionId")
    expected = hashlib.sha256((session.original_turn_id + ":" + action_fingerprint(action)).encode()).hexdigest()[:32]
    if identifier != expected:
        raise ValueError("inherited imagination changed its original selected action identity")
    name = "ultra-action-prediction:" + identifier
    reference = session.brain.conversation.entry_reference("trace", name)
    stored = session.brain.conversation.payload_by_id("trace", name)
    prediction = None if type(stored) is not dict else stored.get("prediction")
    outward = action.get("ultraPrediction")
    if (type(reference) is not dict or type(prediction) is not dict or type(outward) is not dict
            or stored.get("turnId") != session.original_turn_id or stored.get("actionId") != identifier
            or prediction.get("format") != PREDICTION or prediction.get("version") != 1
            or prediction.get("brainId") != session.brain.brain_id or prediction.get("kind") != "imagine"
            or prediction.get("toolId") != "modality.imagine" or prediction.get("action") != "generate"
            or prediction.get("predictionBoundary") != "selected-dispatch-before-host-execution"
            or prediction.get("effectSha256") != _effect(action)
            or prediction.get("verified") is not False or prediction.get("simulated") is not False
            or outward != {"format": PREDICTION, "version": 1, "sourceRef": reference["sourceRef"],
                "sourceDigest": reference["sourceDigest"], "predictionSha256": _sha(prediction), "verified": False}):
        raise ValueError("inherited imagination lost its actual original selected prediction ledger receipt")
    return reference, prediction


def require_inherited_imagination_intent(value, session):
    if (type(value) is not UltraInheritedImaginationIntent or value not in _ISSUED
            or value.session is not session):
        raise TypeError("inherited imagination intent has no exact privately issued session owner")
    return value


def prepare_inherited_imagination_intent(session, action):
    from .ultra_connected_execution import UltraInheritedExecutionSession
    if type(session) is not UltraInheritedExecutionSession:
        raise TypeError("inherited imagination requires the actual retained native session")
    session._require()
    if (session._call_depth != 1 or session._effect_phase or session._effect_releasing
            or session._imagination_selection is not None or session.source_snapshot.state != "retained"):
        raise RuntimeError("inherited imagination intent is outside its actual selected invocation boundary")
    identifier = action.get("actionId") if type(action) is dict else None
    existing = session._imagination_intents.get(identifier)
    if existing is not None:
        require_inherited_imagination_intent(existing, session).require_selected(action)
        return existing
    participant = UltraInheritedImaginationIntent(_KEY, session, action)
    # Retain actual custody BEFORE the first resource admission can fail.
    session._imagination_intents[identifier] = participant
    try:
        participant.prepare()
        return participant
    except BaseException as error:
        error.retirement_owner = participant
        raise


class UltraInheritedImaginationIntent:
    """One real source selection; intent-CAS receipt is not media permission."""
    def __init__(self, key, session, action):
        if key is not _KEY: raise TypeError("inherited imagination intents need their actual session issuer")
        self.session, self.action = session, action
        self.source, self.root, self.snapshot = session.brain, session.root, session.source_snapshot
        self.thread, self.phase, self.lease = threading.get_ident(), "opening", None
        self.action_id = action.get("actionId") if type(action) is dict else None
        self.before_action_sha = _sha(action)
        from .native_action_protocol import action_fingerprint
        self.choice = session._imagination_choices.get(action_fingerprint(action))
        if type(self.choice) is not UltraInheritedImaginationChoice or self.choice not in _CHOICES:
            raise ValueError("inherited imagination has no retained ORIGINAL selected cue producer")
        self.choice.require()
        _require_selected_action(self.choice, action)
        if _sha({key: action[key] for key in ("kind", "toolId", "action", "arguments", "confidence")}) != self.choice.action_sha:
            raise ValueError("inherited imagination is not its actual registered selected ledger action")
        self.record = self.source_ref = self.root_ref = self.child_parent = self.cas_receipt = None
        self.artifact_record = self._artifact_job = None
        self.selected_participant = None
        self._stage_group = self._stage_root = None
        self.busy, self.closed = False, False
        _ISSUED.add(self)

    def _require(self):
        session = self.session
        require_inherited_imagination_intent(self, session)
        session._require()
        if (self.closed or self.thread != threading.get_ident() or session.brain is not self.source
                or session.root is not self.root or session._imagination_intents.get(self.action_id) is not self
                or session.source_snapshot is not self.snapshot
                or self.phase not in ("opening", "prepared", "intent-staged", "intent-committed")):
            raise RuntimeError("inherited imagination lost its actual source/root/snapshot custody")
        original = _INTENT_RECORDS.get(self)
        if self.record is not None and (original is None or self.record is not original[0] or _sha(self.record) != original[1]
                or self.source_ref != original[2] or self.root_ref != original[3]):
            raise ValueError("inherited imagination changed its original intent during source admission")
        return session

    def require_selected(self, action):
        self._require()
        if self.busy or self.phase not in ("prepared", "intent-staged", "intent-committed") or _sha(action) != self.before_action_sha:
            raise ValueError("inherited imagination cannot replace or reselect its original intent")
        self.choice.require()
        original = _INTENT_RECORDS.get(self)
        if (original is None or self.record is not original[0] or _sha(self.record) != original[1]
                or self.source_ref != original[2] or self.root_ref != original[3]):
            raise ValueError("inherited imagination intent changed its original immutable source record")
        _require_selected_action(self.choice, action)
        if action is not self.action:
            raise ValueError("inherited imagination lost its actual selected source ledger object")
        return self

    def prepare(self):
        session = self._require()
        if self.phase != "opening" or self.busy:
            raise RuntimeError("inherited imagination intent preparation cannot reenter")
        from .ultra_host_activity_state import metadata_bound
        source_id = "ultra-action-prediction:" + self.action_id if type(self.action_id) is str else ""
        before_ref = self.source.conversation.entry_reference("trace", source_id)
        if type(before_ref) is not dict:
            raise ValueError("inherited imagination has no original selected prediction row")
        width = self.source.config.idea_dim
        if str(self.source.device) != "cpu":
            from .offload import NeuralStateResourcePause
            raise NeuralStateResourcePause("inherited imagination awaits its exact original device intent participant",
                {"paused": True, "recoverable": True, "nativeInheritedImaginationUnqualified": True})
        if type(width) is not int or width < 1:
            raise ValueError("inherited imagination intent requires its actual CPU source concept geometry")
        self.busy = True
        session._effect_phase = True
        try:
            with self.snapshot.protocol_admission():
                self.lease = self.root._ultra_native_host.resources.hooks().acquire(
                    262144 + width * 4096 + metadata_bound(self.action) * 8,
                    "Ultra retained inherited imagination selected intent")
            self._require()
            if _sha(self.action) != self.before_action_sha:
                raise ValueError("inherited imagination action changed during intent admission")
            reference, prediction = _selected_prediction(session, self.action)
            if reference != before_ref:
                raise ValueError("inherited imagination prediction source changed during admission")
            self.choice.require()
            cue = self.choice.cue.reshape(-1).tolist()
            generation_cue = self.choice.generation_cue.reshape(-1).tolist()
            if (type(cue) is not list or len(cue) != width
                    or len(generation_cue) != width
                    or any(type(value) not in (int, float) or not math.isfinite(value)
                        for values in (cue, generation_cue) for value in values)):
                raise ValueError("inherited imagination lost its recorded original selected neural cue")
            cue_sha = hashlib.sha256()
            for value in cue: cue_sha.update(struct.pack("<f", value))
            arguments = self.action["arguments"]
            modality = arguments.get("modality")
            if modality not in ("image", "audio", "video", "vision"):
                raise ValueError("inherited imagination has no selected native modality")
            seed = self.choice.seed
            rng_bytes = self.choice.rng_state.numpy().tobytes()
            self.record = {"format": FORMAT, "version": 1,
                "sourceBrainId": self.source.brain_id, "sourceTurnId": session.original_turn_id,
                "sourceActionId": self.action_id, "rootBrainId": self.root.brain_id,
                "rootTurnId": session.root_turn_id, "rootExecutionId": session.entry["id"],
                "rootActionId": session.action_id(self.action_id), "actionSha256": self.before_action_sha,
                "arguments": copy.deepcopy(arguments), "predictionRef": copy.deepcopy(reference),
                "predictionSha256": _sha(prediction),
                "choiceRef": copy.deepcopy(self.choice.source_ref), "choiceSha256": _sha(self.choice.record),
                "cue": {"dtype": "float32", "shape": [1, width], "values": list(cue), "sha256": cue_sha.hexdigest()},
                "generationCue": {"dtype": "float32", "shape": [1, width], "values": generation_cue,
                    "sha256": self.choice.generation_cue_sha},
                "rng": {"backend": "cpu", "seed": seed, "stateHex": rng_bytes.hex(),
                    "sha256": hashlib.sha256(rng_bytes).hexdigest()},
                "effectPermission": False, "artifactCreated": False}
            from .ultra_inherited_imagination_files import validate_intent
            validate_intent(self.record)
            record_sha = _sha(self.record)
            _INTENT_RECORDS[self] = (self.record, record_sha, None, None)
            source_name = "ultra-inherited-imagination-intent:" + self.action_id
            root_name = "ultra-inherited-imagination-intent:" + self.record["rootActionId"]
            with self.snapshot.mutation():
                self.snapshot.participant(self.source).require(self.source)
                self.snapshot.participant(self.root).require(self.root)
                if _selected_prediction(session, self.action)[0] != reference:
                    raise ValueError("inherited imagination prediction changed before intent publication")
                for brain, name in ((self.source, source_name), (self.root, root_name)):
                    old = brain.conversation.payload_by_id("trace", name)
                    row = {"id": name, "kind": "ultra-inherited-imagination-intent",
                        "turnId": session.original_turn_id if brain is self.source else session.root_turn_id,
                        "attention_epoch": brain._attention_epoch(), "intent": self.record}
                    if old is None: brain.conversation.append("trace", (row,))
                    elif old != row: raise ValueError("inherited imagination original intent conflicts with its durable ledger row")
            self.source_ref = self.source.conversation.entry_reference("trace", source_name)
            self.root_ref = self.root.conversation.entry_reference("trace", root_name)
            if _sha(self.record) != record_sha:
                raise ValueError("inherited imagination intent changed during its original SQL publication")
            _INTENT_RECORDS[self] = (self.record, record_sha, copy.deepcopy(self.source_ref), copy.deepcopy(self.root_ref))
            self.phase = "prepared"
            from .ultra_inherited_binding import prepare_ultra_selected_participant
            prepare_ultra_selected_participant(self)
        finally:
            session._effect_phase = False
            self.busy = False

    def stage_child(self, group, child_owner, root_owner):
        self.require_selected(self.action)
        from .ultra_complete_group import UltraCompleteStateGroup
        if (type(group) is not UltraCompleteStateGroup or child_owner.brain is not self.source
                or root_owner.brain is not self.root):
            raise ValueError("inherited imagination intent needs its actual child complete owner")
        group.require_owner(child_owner)
        group.require_owner(root_owner)
        if self.phase == "intent-committed" and self._artifact_job is None:
            return  # Historical intent only; never a new effect/copy grant.
        if self.phase == "intent-staged" and self._stage_group is not group:
            # A failed uncommitted staging group is no publication. Only this
            # same still-owned selection may enter a later real group.
            self.child_parent = None
        record = group.records.get(child_owner)
        if record is None or record["metadata"].get("conversation") != self.source.conversation.integrity():
            raise ValueError("inherited imagination intent is not included in the staged child SQL head")
        if (_selected_prediction(self.session, self.action)[0] != self.record["predictionRef"]
                or self.source.conversation.entry_reference("trace", "ultra-inherited-imagination-intent:" + self.action_id) != self.source_ref
                or self.root.conversation.entry_reference("trace", "ultra-inherited-imagination-intent:" + self.record["rootActionId"]) != self.root_ref):
            raise ValueError("inherited imagination staged intent lost its exact original SQL sources")
        self.child_parent = copy.deepcopy(record["parent"])
        if self.selected_participant is not None:
            self.selected_participant.stage(self, group, child_owner, root_owner)
        if self._artifact_job is not None:
            from .ultra_inherited_imagination_job import require_inherited_imagination_job
            require_inherited_imagination_job(self._artifact_job).require_artifact()
        self._stage_group, self._stage_root = group, root_owner
        self.phase = "intent-staged"

    def root_committed(self, group, root_owner):
        self._require()
        from .ultra_complete_group import UltraCompleteStateGroup
        if (type(group) is not UltraCompleteStateGroup or root_owner.brain is not self.root
                or self.session._imagination_commit_scope != (group, root_owner)
                or not self.session._committed or self._stage_group is not group or self._stage_root is not root_owner
                or self.phase not in ("intent-staged", "intent-committed") or self.child_parent is None):
            raise ValueError("inherited imagination intent has no actual child/root CAS callback")
        if self.phase == "intent-committed": return self.cas_receipt
        group.require_owner(root_owner)
        # Root register() occurs AFTER its actual atomic commit callback.
        # Bind the manifest set by that callback, not a nonexistent/stale
        # group Root record or last_receipt from an earlier publication.
        parent = self.root.__dict__.get("ultra_state_manifest")
        from .ultra_connected_complete_header import _parent
        _parent(parent, self.root.brain_id)
        from .root_metadata_publication import require_complete_publication
        require_complete_publication(self.root.engine_path, parent)
        if (not group.is_staging(root_owner) or not root_owner._committed
                or self.root.conversation.entry_reference("trace", "ultra-inherited-imagination-intent:" + self.record["rootActionId"]) != self.root_ref):
            raise ValueError("inherited imagination intent lost its actual committed Root callback/source row")
        self.cas_receipt = {"sourceParent": self.child_parent, "rootParent": copy.deepcopy(parent),
            "sourceIntentRef": copy.deepcopy(self.source_ref), "rootIntentRef": copy.deepcopy(self.root_ref)}
        self.phase = "intent-committed"
        if self.selected_participant is not None:
            self.selected_participant.committed(self, group, root_owner)
        if self._artifact_job is not None:
            self._artifact_job.root_committed(group, root_owner)
        return self.cas_receipt

    def close(self):
        if self.closed: return
        if self.busy: raise RuntimeError("inherited imagination intent cannot retire its own admission/publication")
        session = self.session
        rebinding = (session._imagination_rebind_scope is session._imagination_rebind_key
            and session._committed and session.source_snapshot.closed)
        if (not session._closing and not rebinding) or session._lifetime_thread != threading.get_ident():
            raise RuntimeError("inherited imagination intent requires its actual session settlement")
        self.busy = True
        try:
            self.phase = "retiring"
            if self.selected_participant is not None:
                selected = self.selected_participant
                if selected.phase == "committed":
                    if not selected.delegation.holds_selected_participant(selected):
                        raise RuntimeError("committed original participant lost its actual strong adoption custody")
                else: selected.close_prepared(self)
                self.selected_participant = None
            _INTENT_PARTICIPANT_DATA.pop(self, None)
            self.action = self.record = self.choice = None
            self.artifact_record = None
            _INTENT_RECORDS.pop(self, None)
            if self.lease is not None:
                self.lease.release(); self.lease = None
            self.closed = True
            self._stage_group = self._stage_root = None
            self._artifact_job = None
            self.session = self.source = self.root = self.snapshot = None
        finally: self.busy = False

    def acknowledge_root_publication(self, publication):
        """Only unfinished original observer handoffs, never a Group replay."""
        from .ultra_inherited_imagination_publication import require_imagination_publication
        original = require_imagination_publication(publication, self.root, self)
        if self.closed or self not in _ISSUED:
            raise RuntimeError("original published imagination intent cannot be replaced after retirement")
        if self.cas_receipt is None:
            self.cas_receipt = {"sourceParent": copy.deepcopy(original[1]), "rootParent": copy.deepcopy(publication.parent),
                "sourceIntentRef": copy.deepcopy(original[2]), "rootIntentRef": copy.deepcopy(original[3])}
        self.phase = "intent-committed"  # Actual file fate precedes consumer/cleanup ACK.
        if self.selected_participant is not None:
            self.selected_participant.acknowledge_root_publication(self, publication)
        if self._artifact_job is not None:
            self._artifact_job.acknowledge_root_publication(publication, self)
        return self.cas_receipt


def restore_original_imagination_choice(origin):
    """Actual CURRENT issuer only; restore data, never recompute a cue/seed."""
    from .ultra_inherited_imagination_restore import require_original_choice_restore
    import torch
    origin = require_original_choice_restore(origin)
    session, record = origin.session, origin.record
    if type(record) is not dict or record["fingerprint"] in session._imagination_choices:
        raise ValueError("CURRENT imagination restore duplicated an original producer")
    value = UltraInheritedImaginationChoice(_KEY, session, None)
    session._imagination_choice_custody.append(value)
    _RESTORE_ORIGINS[value] = origin
    # origin's original stat-sized actual lease already covers these exact
    # CPU allocations and remains held through session settlement.
    width = session.brain.config.idea_dim
    value.cue = torch.tensor(record["cue"]["values"], dtype=torch.float32).reshape(1, width)
    value.generation_cue = torch.tensor(record["generationCue"]["values"], dtype=torch.float32).reshape(1, width)
    value.rng_state = torch.tensor(tuple(bytes.fromhex(record["rng"]["stateHex"])), dtype=torch.uint8)
    value.generator = torch.Generator(device="cpu")
    value.generator.set_state(value.rng_state)
    value.seed, value.action = record["rng"]["seed"], copy.deepcopy(record["action"])
    value.fingerprint, value.action_sha = record["fingerprint"], _sha(value.action)
    value.cue_sha, value.generation_cue_sha, value.rng_sha = record["cue"]["sha256"], record["generationCue"]["sha256"], record["rng"]["sha256"]
    value.record, value.source_ref = record, copy.deepcopy(origin.pointer["sourceRef"])
    _CHOICE_BINDINGS[value] = _ChoiceBinding(_bind_cpu(value.cue, torch.float32, (1, width)),
        _bind_cpu(value.generation_cue, torch.float32, (1, width)),
        _bind_cpu(value.rng_state, torch.uint8, tuple(value.rng_state.shape)), value.generator, value.seed,
        value.action, value.action_sha, value.cue_sha, value.generation_cue_sha, value.rng_sha)
    _CHOICE_RECORDS[value] = (record, _sha(record), copy.deepcopy(value.source_ref))
    session._imagination_choices[value.fingerprint] = value
    value.phase = "selected"
    origin.require(); value.require()
    return value


def restore_original_imagination_intent(session, choice, selected, action, record, pointer):
    from .ultra_inherited_imagination_restore import require_restored_imagination_selection
    require_restored_imagination_selection(selected, action)
    _SELECTED[choice] = (selected, action)
    value = UltraInheritedImaginationIntent(_KEY, session, action)
    if (record["choiceRef"] != choice.source_ref or record["choiceSha256"] != _sha(choice.record)
            or record["sourceBrainId"] != session.brain.brain_id or record["sourceTurnId"] != session.original_turn_id
            or record["actionSha256"] != value.before_action_sha):
        raise ValueError("CURRENT imagination intent lost its original producer/action binding")
    value.record, value.source_ref, value.root_ref = record, copy.deepcopy(pointer["sourceRef"]), copy.deepcopy(pointer["rootRef"])
    _INTENT_RECORDS[value] = (record, _sha(record), copy.deepcopy(value.source_ref), copy.deepcopy(value.root_ref))
    # This is historical DATA custody, not a synthetic commit callback.
    # Actual CURRENT source + immutable alias/outbox proof authenticates it;
    # generation still needs fresh actual Main authorization and live owner.
    value.cas_receipt = {"currentSource": copy.deepcopy(session.entry["ultraNativeResume"]["currentParent"]),
        "sourceIntentRef": value.source_ref, "rootIntentRef": value.root_ref}
    value.artifact_record = copy.deepcopy(pointer["artifact"])
    if pointer.get("participant") is not None:
        data = copy.deepcopy(pointer["participant"])
        if (any(data[name] != record[name] for name in ("sourceBrainId", "sourceTurnId", "sourceActionId", "rootBrainId",
                "rootTurnId", "rootExecutionId", "rootActionId", "predictionRef", "predictionSha256"))
                or data["intentSha256"] != _sha(record)):
            raise ValueError("CURRENT participant DATA changed its original intent/prediction authors")
        _INTENT_PARTICIPANT_DATA[value] = (data, _sha(data))  # Historical DATA, never a LIVE constructor.
    value.phase = "intent-committed"
    session._imagination_intents[value.action_id] = value
    from .ultra_inherited_binding import find_ultra_selected_participant
    value.selected_participant = find_ultra_selected_participant(session.root, session.entry, value.record["rootActionId"])
    if value.selected_participant is not None and value.selected_participant.data["intentSha256"] != _sha(record):
        raise ValueError("CURRENT source changed its actual retained original participant intent")
    value.require_selected(action)
    return value


def imagination_source_pointers(session):
    from .ultra_inherited_imagination_files import validate_choice_pointer, validate_intent_pointer
    choices, intents = [], []
    for choice in session._imagination_choice_custody:
        if choice.closed: continue
        choice.require()
        if choice.record is None or choice.source_ref is None:
            raise RuntimeError("an unfinished original imagination producer cannot be dropped from its checkpoint")
        choices.append(validate_choice_pointer({"fingerprint": choice.fingerprint,
            "choiceSha256": _sha(choice.record), "sourceRef": copy.deepcopy(choice.source_ref)}))
    for value in session._imagination_intents.values():
        value.require_selected(value.action)
        participant = None
        if value.selected_participant is not None:
            participant = copy.deepcopy(value.selected_participant.data)
        elif value in _INTENT_PARTICIPANT_DATA:
            participant, expected = _INTENT_PARTICIPANT_DATA[value]
            if _sha(participant) != expected:
                raise ValueError("historical original participant DATA changed before checkpoint preservation")
            participant = copy.deepcopy(participant)
        intents.append(validate_intent_pointer({"sourceActionId": value.action_id, "intentSha256": _sha(value.record),
            "sourceRef": copy.deepcopy(value.source_ref), "rootRef": copy.deepcopy(value.root_ref),
            "artifact": copy.deepcopy(getattr(value, "artifact_record", None)), "participant": participant}))
    return choices, intents


def retire_inherited_imagination(session, *, _rebind_key=None):
    """Finite cleanup of exact strong custody; no selection/source regrant."""
    from .ultra_connected_execution import UltraInheritedExecutionSession
    if type(session) is not UltraInheritedExecutionSession:
        raise TypeError("imagination settlement requires the actual native source session")
    rebinding = (_rebind_key is session._imagination_rebind_key
        and session._imagination_rebind_scope is _rebind_key and session._committed
        and session.source_snapshot.closed and session._call_depth == 1)
    if ((not session._closing or session._call_depth) and not rebinding or session._imagination_selection is not None
            or session._imagination_commit_scope is not None or session._effect_phase or session._effect_releasing
            or session._lifetime_thread != threading.get_ident()):
        raise RuntimeError("inherited imagination cleanup requires the original session's actual settlement")
    while session._imagination_intents:
        identifier = next(iter(session._imagination_intents))
        value = session._imagination_intents[identifier]
        if type(value) is not UltraInheritedImaginationIntent or value not in _ISSUED or value.session is not session:
            raise TypeError("inherited imagination retirement lost its actual issued intent")
        value.close()
        session._imagination_intents.pop(identifier)
    while session._imagination_choice_custody:
        value = session._imagination_choice_custody[0]
        if type(value) is not UltraInheritedImaginationChoice or value not in _CHOICES or value.session is not session:
            raise TypeError("inherited imagination retirement lost its actual original producer")
        value.close()
        session._imagination_choice_custody.pop(0)
    session._imagination_choices.clear()
    while session._imagination_restore_custody:
        value = session._imagination_restore_custody[0]
        value.close(); session._imagination_restore_custody.pop(0)
    while session._imagination_artifact_restore_custody:
        value = session._imagination_artifact_restore_custody[0]
        value.close(); session._imagination_artifact_restore_custody.pop(0)


__all__ = ["UltraInheritedImaginationIntent", "prepare_inherited_imagination_intent",
    "selected_inherited_imagination", "require_inherited_imagination_selection", "require_inherited_imagination_intent",
    "retire_inherited_imagination", "imagination_source_pointers", "restore_original_imagination_choice",
    "restore_original_imagination_intent"]
