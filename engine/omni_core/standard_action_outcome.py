"""Observed association from an actual earlier Standard action selection.

The existing sensory prediction/error loss is the entire objective. A tool's
success bit is NEVER a reward, correctness label or sign for eligibility.
Normal content/JSONL ingestion is unchanged. This extra local native16 wave
belongs to that same ingestion checkpoint and its actual Root publication.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import threading
import weakref

import torch
from torch.nn import functional as F

from .standard_action_selection import (FORMAT, ACTION_FORMAT, _effect, _SourceAdmission,
    actual_routes, data_sha, metadata_bound)
from .standard_regional_tensor_read import standard_runtime_source_fence, standard_source_read_fence


RECEIPT_FORMAT = "omni-standard-observed-action-association"
CHECKPOINT_FIELD = "standardOutcomeAssociation"
SOURCE_FIELD = "standardActionAssociation"
RULE = "one-original-regional-transition-current-weights-observed-association-only"
TARGET_KIND = "authenticated-observed-result-facts-not-pixel-derived-embedding"
_ACTIVE = ContextVar("omni_standard_authenticated_observed_action", default=None)
_KEY, _SOURCES, _PUBLICATIONS = object(), weakref.WeakSet(), weakref.WeakSet()
_CLOSED_PUBLICATIONS = weakref.WeakSet()
_ORIGINS = weakref.WeakKeyDictionary()
_PUBLICATION_ORIGINS = weakref.WeakKeyDictionary()
_FILE_ACKS, _RECEIPTS, _OBSERVATIONS, _TARGETS = (weakref.WeakKeyDictionary() for _ in range(4))
_SETTLED, _ROLLBACK_ACKS, _JOURNAL_ACKS = (weakref.WeakSet() for _ in range(3))
_SOURCE_DATA, _ASSOCIATIONS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_READS = weakref.WeakKeyDictionary()
_ELIGIBLE = weakref.WeakSet()
_LEARNING_SOURCES = weakref.WeakKeyDictionary()
_PENDING = "_standard_observed_action_sources"


def _identity(info): return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class _Outcome:
    def __init__(self, key, brain, evidence_id, execution_id, path, sha, provenance):
        if key is not _KEY: raise TypeError("Standard observed source has no actual caller issuer")
        self.brain, self.decoder, self.policy = brain, brain.decoder, brain.resource_policy
        self.thread = threading.get_ident()
        self.evidence_id, self.execution_id, self.path, self.sha = evidence_id, execution_id, Path(path), sha
        self.provenance = dict(provenance)
        self.admissions, self.publication, self.receipt = [], None, None
        self.committed, self.closed, self.applied = False, False, False
        self.record = self.selection = self.binding = self.selection_ref = self.action_ref = None
        self.selection_sha = self.record_sha = None
        self.learning_source_sha = None
        self.old_counter = None
        _SOURCES.add(self)
        _ORIGINS[self] = (brain, brain.decoder, brain.resource_policy, self.thread, evidence_id,
            execution_id, Path(path), sha, data_sha(dict(provenance)))

    def require(self):
        if (type(self) is not _Outcome or self not in _SOURCES or self.closed
                or threading.get_ident() != self.thread or self.brain.decoder is not self.decoder
                or self.brain.resource_policy is not self.policy or _ACTIVE.get() is not self
                or _ORIGINS.get(self) != (self.brain, self.decoder, self.policy, self.thread, self.evidence_id,
                    self.execution_id, self.path, self.sha, data_sha(self.provenance))):
            raise ValueError("Standard observed association lost its original Root/caller")
        return self

    def admit(self, count, purpose):
        self.require()
        self.require_reads()
        admission = _SourceAdmission(self.policy, count, purpose)
        self.admissions.append(admission)  # BEFORE canonical quota/return callbacks.
        admission.acquire()
        self.require()
        self.require_reads()
        return admission

    def require_reads(self):
        for value, seal, bound in _READS.get(self, ()):
            if metadata_bound(value) > bound or data_sha(value) != seal:
                raise ValueError("Standard original admitted JSON source changed across a resource callback")

    def remember(self, value):
        _READS.setdefault(self, []).append((value, data_sha(value), metadata_bound(value)))
        return value

    def read_json(self, path, *, expected=None):
        self.require()
        path = Path(path)
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            before, named = os.fstat(descriptor), path.lstat()
            if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or stat.S_ISLNK(named.st_mode)
                    or _identity(before) != _identity(named) or before.st_size < 1):
                raise ValueError("Standard observed source is not its original isolated regular file")
            self.admit(131072 + before.st_size * 48, "Standard bounded observed/selected source JSON")
            if _identity(os.fstat(descriptor)) != _identity(before) or _identity(path.lstat()) != _identity(before):
                raise ValueError("Standard source changed during metadata admission")
            raw = bytearray()
            while len(raw) <= before.st_size:
                part = os.read(descriptor, min(65536, before.st_size + 1 - len(raw)))
                if not part: break
                raw.extend(part)
            if (len(raw) != before.st_size or _identity(os.fstat(descriptor)) != _identity(before)
                    or _identity(path.lstat()) != _identity(before)
                    or expected is not None and hashlib.sha256(raw).hexdigest() != expected):
                raise ValueError("Standard observed/selected original file extent or seal changed")
            return self.remember(json.loads(raw))
        finally: os.close(descriptor)

    def payload(self, identifier):
        from .conversation_ledger import NeuralConversationLedger
        ledger = self.brain.conversation
        if type(ledger) is not NeuralConversationLedger or ledger.brain_id != self.brain.brain_id:
            raise ValueError("Standard observed source has another actual conversation ledger")
        reference = ledger.entry_reference("trace", identifier)
        if reference is None: return None, None
        row = ledger.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?",
            ("trace:" + identifier,)).fetchone()
        if row is None or type(row[0]) is not int or row[0] < 2: raise ValueError("Standard source row disappeared")
        self.admit(131072 + 48 * row[0], "Standard admitted original action-selection ledger row")
        payload = ledger.payload_by_id("trace", identifier)
        if (ledger.entry_reference("trace", identifier) != reference or payload is None
                or NeuralConversationLedger._payload_sha(payload) != reference["sourceDigest"]):
            raise ValueError("Standard original action-selection row changed during admitted reading")
        return self.remember(payload), reference

    def require_sources(self):
        self.require()
        self.require_reads()
        original = _SOURCE_DATA.get(self)
        if (original is None or self.record is not original[0] or self.selection is not original[1]
                or metadata_bound(self.record) > original[4] or metadata_bound(self.selection) > original[5]
                or data_sha(self.record) != original[2] or data_sha(self.selection) != original[3]
                or self.record_sha != original[2] or self.selection_sha != original[3]
                or data_sha(self.binding) != original[6]
                or self.brain.conversation.entry_reference("trace", self.action_ref["sourceRef"][6:]) != self.action_ref
                or self.brain.conversation.entry_reference("trace", self.selection_ref["sourceRef"][6:]) != self.selection_ref
                or data_sha(self.action_ref) != original[7] or data_sha(self.selection_ref) != original[8]):
            raise ValueError("Standard original selection/observed DATA changed before its local association")
        descriptor = os.open(self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            before = os.fstat(descriptor)
            digest = hashlib.sha256()
            while True:
                part = os.read(descriptor, 65536)
                if not part: break
                digest.update(part)
            if (digest.hexdigest() != self.sha or _identity(before) != _identity(os.fstat(descriptor))
                    or _identity(before) != _identity(self.path.lstat())):
                raise ValueError("Standard observed evidence changed before its source commit")
        finally: os.close(descriptor)

    def close(self):
        if self.closed: return
        if self.publication is not None:
            self.publication.close()
            self.publication = None
        elif self.learning_source_sha is not None:
            # A journal preparation can fail before yielding the batch body.
            # Retire only THAT actual native step, never unrelated cleanup.
            from .standard_regional_learning import StandardRegionalLearningStep
            pending = self.brain.__dict__.get("_standard_regional_learning_cleanup", [])
            for step in tuple(pending):
                if (type(step) is StandardRegionalLearningStep and step.brain is self.brain
                        and step._source == self.learning_source_sha):
                    step.close(); pending.remove(step)
            if self.old_counter is not None and not self.applied:
                self.brain.counters["training_steps"] = self.old_counter
        self.record = self.selection = self.binding = None
        _SOURCE_DATA.pop(self, None)
        _READS.pop(self, None)
        _ELIGIBLE.discard(self)
        _LEARNING_SOURCES.pop(self, None)
        while self.admissions:
            self.admissions[0].close(); self.admissions.pop(0)
        _ASSOCIATIONS.pop(self, None)
        self.closed = True


def _reference(value, prefix):
    from .standard_connected_learning import _require_reference
    return _require_reference(value, prefix=prefix)


def _rows(value, shape, label):
    if not shape:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Standard original " + label + " contains nonfinite/non-numeric activity")
        return
    if type(value) is not list or len(value) != shape[0]:
        raise ValueError("Standard original " + label + " differs from its declared actual geometry")
    for row in value: _rows(row, shape[1:], label)


def _transitions(context):
    current = actual_routes(context.brain)
    records = context.selection.get("transitions")
    if type(records) is not list or len(records) != len(current) or not records:
        raise ValueError("Standard selected source changed its original local contributor set")
    result = []
    for (route, runtime), record in zip(current, records):
        fields = {"owner", "geometry", "route", "dtype", "bestPick", "input", "context", "before",
            "sourceDigests", "readout", "transitionSha256"}
        if (type(record) is not dict or set(record) != fields or record["owner"] != runtime.owner_id
                or record["geometry"] != runtime.geometry or record["dtype"] not in ("torch.float16", "torch.bfloat16", "torch.float32", "torch.float64")
                or type(record["bestPick"]) is not bool or data_sha(record["route"]) != data_sha(None if route is None else route.record())
                or data_sha({key: value for key, value in record.items() if key != "transitionSha256"}) != record["transitionSha256"]):
            raise ValueError("Standard selected transition lost its original route/activity seal")
        width, regions = runtime.width, runtime.regions
        for key in ("input", "readout"): _rows(record[key], (1, width), key)
        if record["context"] is not None: _rows(record["context"], (1, width), "context")
        before = record["before"]
        if (type(before) is not dict or set(before) != {"position", "activity", "recentInput", "branches"}
                or type(before["position"]) is not int or before["position"] < 0):
            raise ValueError("Standard original action selection lost its real predecessor frontier")
        for key in ("activity", "recentInput"): _rows(before[key], (1, regions, width), key)
        if before["branches"] is not None: _rows(before["branches"], (1, regions, 2, width), "branches")
        digests = record["sourceDigests"]
        if (type(digests) is not list or len(digests) != 3 + int(before["branches"] is not None) + int(record["context"] is not None)
                or any(type(value) is not str or re.fullmatch("[a-f0-9]{64}", value) is None for value in digests)):
            raise ValueError("Standard actual transition omitted its exact earlier input/state seals")
        result.append((route, runtime, record))
    return tuple(result)


@contextmanager
def observed_outcome(brain, *, evidence_id, execution_id, path, source_sha, provenance):
    if (provenance.get("originBrainId") != brain.brain_id or not provenance.get("neuralActionId")
            or not actual_routes(brain)):
        yield None; return
    if type(provenance["neuralActionId"]) is not str or re.fullmatch("[a-f0-9]{32}", provenance["neuralActionId"]) is None:
        yield None; return
    if _ACTIVE.get() is not None: raise ValueError("Standard observed association cannot overlap another original source")
    context = _Outcome(_KEY, brain, evidence_id, execution_id, path, source_sha, provenance)
    pending = brain.__dict__.setdefault(_PENDING, [])
    # A prior unknown native/file/cleanup owner is resolved, never overwritten.
    for previous in tuple(pending):
        previous.close(); pending.remove(previous)
    pending.append(context)
    token = _ACTIVE.set(context)
    try:
        context.record = context.read_json(path, expected=source_sha)
        record = context.record
        source_provenance = ({key: value for key, value in record.items() if key not in
            {"evidenceId", "executionId", "startedAt", "learningRoute", "arguments", "outputPresent", "output"}}
            if type(record) is dict else None)
        if (type(record) is not dict or record.get("evidenceId") != evidence_id or record.get("executionId") != execution_id
                or source_provenance != dict(provenance) or type(record.get("arguments")) is not dict
                or type(record.get("outputPresent")) is not bool or record["outputPresent"] != ("output" in record)):
            raise ValueError("Standard observed association does not match the original flat evidence bytes")
        if (provenance.get("executionState") not in ("complete", "failed")
                or provenance.get("executionState") == "failed" and provenance.get("dispatchStarted") is not True):
            yield None; return  # Unstarted/refused actions are not an observed effect.
        context.binding, context.action_ref = context.payload("standard-selected-action:" + provenance["neuralActionId"])
        if context.binding is None:
            yield None; return  # Old/no-contribution actions keep ordinary content learning only.
        binding = context.binding
        if (binding.get("kind") != ACTION_FORMAT or type(binding.get("version")) is not int or binding["version"] != 1 or binding.get("brainId") != brain.brain_id
                or binding.get("actionId") != provenance["neuralActionId"] or binding.get("toolId") != provenance["toolId"]
                or binding.get("action") != provenance["action"] or provenance.get("chatTurnId") is not None
                    and binding.get("turnId") != provenance["chatTurnId"]
                or binding.get("effectSha256") != _effect({"kind": binding.get("actionKind"), "toolId": provenance["toolId"],
                    "action": provenance["action"], "arguments": record["arguments"]})):
            raise ValueError("Standard observed result belongs to another selected action/effect")
        context.selection_ref = _reference(binding.get("selectionSource"), "trace:standard-action-selection:")
        original, reference = context.payload(context.selection_ref["sourceRef"][6:])
        if original is None or reference != context.selection_ref:
            raise ValueError("Standard selected action lost its exact earlier selection row")
        context.selection = original.get("selection")
        selection = context.selection
        fields = {"format", "version", "brainId", "turnId", "cue", "cueSha256", "transitions", "selectionBoundary", "creditRule"}
        if (type(selection) is not dict or set(selection) != fields or selection["format"] != FORMAT or type(selection["version"]) is not int or selection["version"] != 1
                or selection["brainId"] != brain.brain_id or selection["turnId"] != binding["turnId"]
                or selection["selectionBoundary"] != "actual-action-head-call-before-registration" or selection["creditRule"] != RULE
                or data_sha(selection) != binding["selectionSha256"] or original.get("selectionSha256") != binding["selectionSha256"]):
            raise ValueError("Standard action source is not its original selection-time transition")
        _rows(selection["cue"], (1, brain.config.d_model), "action cue")
        _transitions(context)
        saved = context.read_json(Path(brain.engine_path) / "brain.json")
        from .standard_connected_learning import _head_covers
        if saved.get("brain_id") != brain.brain_id:
            raise ValueError("Standard action source has another actual saved Root")
        if (not _head_covers(brain.conversation, saved.get("conversation"), context.action_ref)
                or not _head_covers(brain.conversation, saved.get("conversation"), context.selection_ref)):
            # An observed effect still belongs in ordinary content learning.
            # An uncommitted earlier neural row supplies NO causal replay.
            yield None; return
        context.record_sha, context.selection_sha = data_sha(record), data_sha(selection)
        _SOURCE_DATA[context] = (record, selection, context.record_sha, context.selection_sha,
            metadata_bound(record), metadata_bound(selection), data_sha(context.binding),
            data_sha(context.action_ref), data_sha(context.selection_ref))
        _ELIGIBLE.add(context)
        _LEARNING_SOURCES[context] = (context.sha, None)
        yield context
    finally:
        try:
            context.close()
            pending.remove(context)
        finally: _ACTIVE.reset(token)


def _leaf_concept(brain, route, value):
    if route is None: return value.detach()
    decoder = brain.decoder
    for index in route.indices:
        value = decoder.workspace_exchange(value).split(decoder.widths, -1)[index]
        decoder = decoder.regions[index].decoder
    return value.detach()


def _concept(brain, data):
    text = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return brain._idea_model_vector(brain.memory.vector_for_text(text)).detach()


def _learning_sha(context):
    value = _LEARNING_SOURCES.get(context)
    if value is None: raise ValueError("Standard association has no authenticated current learning-source binding")
    return value[0]


def bind_selected_image(brain, selected):
    """Bind the EXISTING verified real-image ingest, not JSON-as-pixels."""
    context = _ACTIVE.get()
    if context is None or context not in _ELIGIBLE: return
    context.require_sources()
    from .web_image_observation import validate_selection
    safe = validate_selection(selected, brain_id=brain.brain_id, turn_id=context.provenance.get("chatTurnId"))
    if (context.brain is not brain or context.provenance["toolId"] != "web.fetch"
            or context.provenance["action"] != "inspect-image" or context.provenance["executionState"] != "complete"
            or context.record["outputPresent"] is not True or data_sha(safe) != data_sha(context.record["output"])):
        raise ValueError("Standard association cannot bind another selected image/evidence source")
    actual = (safe["download"]["sha256"], safe["selectionSha256"])
    previous = _LEARNING_SOURCES[context]
    if previous not in ((context.sha, None), actual):
        raise ValueError("Standard observed source cannot replace its actual already-selected learning file")
    _LEARNING_SOURCES[context] = actual


def _admit_replay_device(context, step, runtime, byte_count, values=()):
    """Real original-device headroom BEFORE extra replay/conditioning tensors."""
    device = torch.device(context.brain.device)
    if device.type == "cpu": return  # Original held objective RAM custody is unchanged.
    step.require_compute_entry()
    context.require_sources()
    pager = runtime.working_pager
    if (not any(runtime is actual for actual in step.runtimes) or pager is not context.brain.working_attention_pager
            or pager.resource_policy is not context.policy):
        raise ValueError("Standard replay device admission lost its actual Root/pager/owner")
    # Standard creates its per-group private generators from this actual
    # logical-step seed only during commit. Preserve THAT binding across the
    # quota; do not draw, snapshot or restore a process-global RNG here.
    original = (step.controller, step.controller.step_id, step._epoch, step._source,
        step._before, step._step, tuple(current.generation_signature() for current in step.runtimes),
        pager, pager.compute_device)
    previous, step._admitting = step._admitting, True
    try:
        with standard_source_read_fence(values), step._admission_source_fence():
            runtime._admit_device(byte_count, device)
    finally: step._admitting = previous
    step.require_compute_entry()
    if (torch.device(context.brain.device) != device or runtime.working_pager is not pager
            or original != (step.controller, step.controller.step_id, step._epoch, step._source,
                step._before, step._step, tuple(current.generation_signature() for current in step.runtimes),
                pager, pager.compute_device)):
        raise ValueError("Standard replay source/device/private update seed changed during quota admission")
    context.require_sources()


def _learn(context, step):
    brain = context.brain
    context.require_sources()
    device = torch.device(brain.device)
    transitions = _transitions(context)
    concept_bytes = 65536 + 4 * (48 * brain.config.d_model + 8 * brain.config.idea_dim
        + 24 * sum(runtime.width for _route, runtime, _record in transitions))
    _admit_replay_device(context, step, step.runtime, concept_bytes)
    with torch.no_grad():
        cue = torch.tensor(context.selection["cue"], dtype=torch.float32, device=device)
        effect = _concept(brain, {"kind": context.binding["actionKind"], "toolId": context.provenance["toolId"],
            "action": context.provenance["action"], "arguments": context.record["arguments"]})
        # ONLY the authenticated actual output/error. No predicted answer,
        # success/correctness label, status-to-sign mapping or reward scalar.
        observed = _concept(brain, {"outputPresent": context.record["outputPresent"],
            **({"output": context.record["output"]} if context.record["outputPresent"] else {}),
            **({"executionError": context.provenance["executionError"]}
                if context.provenance.get("executionError") is not None else {})})
        concepts = tuple((_leaf_concept(brain, route, cue), _leaf_concept(brain, route, effect),
            _leaf_concept(brain, route, observed)) for route, _runtime, _record in transitions)
    measured = []
    for (_route, runtime, record), (original_cue, typed_effect, target) in zip(transitions, concepts):
        dtype = getattr(torch, record["dtype"][6:])
        before = record["before"]
        state_elements = runtime.width * runtime.regions * (2 + (2 if before["branches"] is not None else 0))
        input_elements = runtime.width * (1 + int(record["context"] is not None))
        scalar_bytes = 8 if dtype == torch.float64 else 4
        # Raw historical tensors, the real restored-state copy, finite masks,
        # inputs and typed effect/cue conversion/normalization coexist here.
        _admit_replay_device(context, step, runtime,
            65536 + scalar_bytes * (3 * state_elements + input_elements + 16 * runtime.width),
            (original_cue, typed_effect, target))
        from .standard_regional_layout import FORMAT as STATE_FORMAT, VERSION as STATE_VERSION
        raw = {"format": STATE_FORMAT + "-state", "version": STATE_VERSION, "owner": runtime.owner_id,
            "geometry": dict(runtime.geometry), "position": before["position"],
            "activity": torch.tensor(before["activity"], dtype=dtype, device=device),
            "recentInput": torch.tensor(before["recentInput"], dtype=dtype, device=device),
            "branches": None if before["branches"] is None else torch.tensor(before["branches"], dtype=dtype, device=device)}
        # restore_state validates the actual owner, declared geometry and
        # admitted original-device state. DATA alone cannot enter the learner.
        state, after, loss, output, conditioned = runtime.restore_state(raw), None, None, None, None
        try:
            inputs = torch.tensor(record["input"], dtype=dtype, device=device)
            prior_context = None if record["context"] is None else torch.tensor(record["context"], dtype=dtype, device=device)
            output, after = runtime.step(inputs, state, context=prior_context, best_pick=record["bestPick"])
            sensory = runtime._modules["sensory"]
            # Existing same-brain feedback, with the actual selected typed
            # effect/cue as its constant conditioning concept; no new head.
            condition = F.normalize(original_cue.to(dtype=dtype) + typed_effect.to(dtype=dtype), dim=-1)
            conditioned = sensory.feedback(output, condition)
            loss = sensory.sensory_loss(target.to(dtype=dtype), conditioned)
            if not bool(torch.isfinite(loss)): raise ValueError("Standard observed-association loss is nonfinite")
            (loss / len(concepts)).backward()
            measured.append(float(loss.detach()))
        finally:
            loss = output = conditioned = None
            if after is not None: after.close()
            state.close()
    context.require_sources()
    return sum(measured) / len(measured)


class StandardOutcomePublication:
    """Same local beforeimage journal, retained through ONE actual Root save."""
    def __init__(self, key, context, step, old_counter):
        if key is not _KEY or context not in _SOURCES: raise TypeError("Standard outcome publication has no original source")
        self.context, self.brain, self.step = context, context.brain, step
        self.running = False
        _PUBLICATIONS.add(self)
        _PUBLICATION_ORIGINS[self] = (context, context.brain, step, old_counter,
            step._epoch, step._source, step._before, step._step, step._raw_policy, step._decoder)
        if step.publication_owner is not None: raise ValueError("Standard association already has a publication owner")
        step.publication_owner = self

    @property
    def settled(self): return self in _SETTLED

    @property
    def published(self): return self in _FILE_ACKS

    @property
    def observation(self): return _OBSERVATIONS.get(self)

    @property
    def receipt(self):
        value = _RECEIPTS.get(self)
        if value is None: return None
        receipt, seal, bound = value
        if metadata_bound(receipt) > bound or data_sha(receipt) != seal:
            raise ValueError("Standard association changed its privately sealed original receipt DATA")
        return receipt

    def require(self):
        step = self.step
        origin = _PUBLICATION_ORIGINS.get(self)
        if (type(self) is not StandardOutcomePublication or self not in _PUBLICATIONS
                or origin is None or origin[:3] != (self.context, self.brain, step)
                or origin[4:] != (step._epoch, step._source, step._before, step._step, step._raw_policy, step._decoder)
                or step.publication_owner is not self
                or self.context.publication is not self or step.brain is not self.brain):
            raise ValueError("Standard observed publication replaced its original source/native journal")
        return self

    def acknowledge(self, proof):
        proof.require(self.brain.engine_path)
        if self.published:
            if (proof.canonical_sha256, data_sha(self.receipt)) != _FILE_ACKS[self]:
                raise ValueError("Standard outcome retry selected another Root payload/receipt")
            return
        self.require()
        metadata = proof.metadata
        source = self.context
        matches = (metadata.get("ingestion_checkpoints", {}).get(self.receipt["sourceIdentity"]),
            *(value for value in metadata.get("training_sources", []) if type(value) is dict
              and value.get("content_hash") == self.receipt["contentSha256"]
              and value.get("source_identity") == self.receipt["sourceIdentity"]))
        if (metadata.get("brain_id") != self.brain.brain_id or not any(type(value) is dict and
                (value.get(CHECKPOINT_FIELD) == self.receipt or value.get(SOURCE_FIELD) == self.receipt) for value in matches)):
            raise ValueError("Standard association is absent from THIS actual selected ingestion Root")
        _FILE_ACKS[self] = proof.canonical_sha256, data_sha(self.receipt)
        source.applied = True

    def close(self):
        if self in _CLOSED_PUBLICATIONS: return
        self.require()
        if not self.settled:
            if self.running: raise RuntimeError("Standard source settlement cannot stack callbacks")
            self.running = True
            try:
                observation = self.observation
                fate = "not-attempted" if observation is None else observation.resolve_fate()
                if fate == "selected":
                    observation.retry_notification()
                    if not observation.acknowledged or not self.published: raise RuntimeError("Standard original observer handoff is pending")
                    _SETTLED.add(self)
                elif fate in ("old", "not-attempted"):
                    if self not in _ROLLBACK_ACKS:
                        with self.step.retry_feedback_publication(self):
                            self.step.rollback()
                        _ROLLBACK_ACKS.add(self)
                    _SETTLED.add(self)
                else:
                    from .offload import NeuralStateResourcePause
                    error = NeuralStateResourcePause("Standard observed association retains the exact unknown Root publication",
                        {"paused": True, "recoverable": True, "sourcePreserved": True, "standardOutcomePublicationPending": True})
                    error.retirement_owner = self.context
                    raise error
            finally: self.running = False
        if self not in _JOURNAL_ACKS:
            self.step.close()
            _JOURNAL_ACKS.add(self)
        if not self.published:
            self.brain.counters["training_steps"] = _PUBLICATION_ORIGINS[self][3]
            self.context.receipt = None
            target = _TARGETS.get(self)
            if target is not None:
                field, value = target
                if value.get(field) == self.receipt: value.pop(field)
            if self.observation is not None and self.observation.fate() == "old": self.observation.retire_old()
        self.step.publication_owner = None
        _CLOSED_PUBLICATIONS.add(self)
        _OBSERVATIONS.pop(self, None)  # No weak-map value -> bound-callback -> key cycle.
        _TARGETS.pop(self, None)
        pending = self.brain.__dict__.get("_standard_regional_learning_cleanup", [])
        if self in pending: pending.remove(self)


def prepare_before_source_commit(brain, *, content_sha256, record_count, partial_window, transaction_id, source_identity):
    context = _ACTIVE.get()
    if context is None or context not in _ELIGIBLE or content_sha256 != _learning_sha(context): return None
    context.require()
    if context.brain is not brain: raise ValueError("Standard observed association entered another Root")
    if partial_window or record_count < 1: return None
    if record_count != 1: raise ValueError("Standard completed effect source must be its one exact evidence record")
    if context in _ASSOCIATIONS: return _association_receipt(context)
    context.require_sources()
    bound = metadata_bound(context.selection) + metadata_bound(context.record)
    from .standard_regional_learning import standard_regional_learning_batch
    old_counter = brain.counters["training_steps"]
    context.old_counter = old_counter
    brain.counters["training_steps"] = old_counter + 1
    owner = None
    context.learning_source_sha = data_sha(["Standard-observed-association", context.sha, content_sha256,
        context.action_ref, transaction_id, source_identity])
    try:
        with torch.enable_grad(), standard_regional_learning_batch(brain, source_sha256=context.learning_source_sha) as step:
            if step is None: raise ValueError("Standard observed effect cannot use an unrelated outer learner")
            owner = StandardOutcomePublication(_KEY, context, step, old_counter)
            context.publication = owner
            previous, step._admitting = step._admitting, True
            try:
                with step._admission_source_fence():
                    context.admit(262144 + 4 * bound + brain.config.d_model * 2048 + brain.config.idea_dim * 512,
                        "Standard observed-association original replay and objective workspace")
            finally: step._admitting = previous
            pager = brain.working_attention_pager
            with pager.activate(), pager.saved_activation_hooks():
                loss = _learn(context, step)
            step.commit()
            receipt = {"format": RECEIPT_FORMAT, "version": 1, "evidenceId": context.evidence_id,
                "executionId": context.execution_id, "evidenceSha256": context.sha, "contentSha256": content_sha256,
                "transactionId": transaction_id, "sourceIdentity": source_identity,
                "selectionSource": dict(context.selection_ref), "registeredActionSource": dict(context.action_ref),
                "selectionSha256": context.selection_sha, "observedAssociationLoss": loss,
                "creditRule": RULE, "targetRepresentation": TARGET_KIND,
                "successReward": False, "historicalBackpropagation": False}
            validate_credit(receipt, content_sha256=content_sha256, transaction_id=transaction_id, source_identity=source_identity)
            _RECEIPTS[owner] = receipt, data_sha(receipt), metadata_bound(receipt)
            _ASSOCIATIONS[context] = _RECEIPTS[owner]
            context.receipt = receipt
            return receipt
    except BaseException:
        # The actual source close owns counter/journal retirement, including
        # a preparation failure which never yielded a publication actor.
        raise


@contextmanager
def source_publication(brain, *, target, final):
    context = _ACTIVE.get()
    if context is None or context.brain is not brain or context.publication is None:
        yield; return
    owner = context.publication
    if owner in _CLOSED_PUBLICATIONS:
        yield; return
    owner.require()
    if owner.settled:
        yield; return
    field = SOURCE_FIELD if final else CHECKPOINT_FIELD
    if target.get(field) != owner.receipt: raise ValueError("Standard original association was not staged in its same ingestion record")
    _TARGETS[owner] = field, target
    from .root_metadata_publication import observe_root_metadata_publication
    with observe_root_metadata_publication(brain, owner.acknowledge) as observation:
        _OBSERVATIONS[owner] = observation
        try: yield
        finally:
            # Same original observer only. No old Source/learner re-execution.
            owner.close()


def current_source_receipt(brain):
    context = _ACTIVE.get()
    return dict(_association_receipt(context)) if context is not None and context.brain is brain and context in _ASSOCIATIONS else None


def _association_receipt(context):
    receipt, seal, bound = _ASSOCIATIONS[context]
    if metadata_bound(receipt) > bound or data_sha(receipt) != seal:
        raise ValueError("Standard original association receipt DATA changed after its exact issuer")
    return receipt


def retained_standard_observed_outcome(brain, params):
    """Exact pending same-evidence owner; cleanup routing, never compute grant."""
    for context in brain.__dict__.get(_PENDING, ()):
        original = _ORIGINS.get(context)
        if (type(context) is not _Outcome or context not in _SOURCES or original is None
                or original[0] is not brain or context.closed or original[3] != threading.get_ident()):
            raise ValueError("Standard retained evidence cleanup contains another actual owner")
        if (original[4] == params.get("evidenceId") and original[5] == params.get("executionId")
                and original[7] == params.get("evidenceSha256")
                and type(params.get("evidencePath")) is str
                and original[6] == Path(params["evidencePath"])): return context
    return None


def pending_standard_observed_outcome(brain):
    """Actual same-Brain/thread pending cleanup owner, not Source authority."""
    pending = brain.__dict__.get(_PENDING, ())
    for context in pending:
        original = _ORIGINS.get(context)
        if (type(context) is not _Outcome or context not in _SOURCES or original is None
                or original[0] is not brain or original[1] is not brain.decoder
                or original[2] is not brain.resource_policy or original[3] != threading.get_ident()
                or context.closed):
            raise ValueError("Standard pending source slot contains another actual Root/thread owner")
        return context
    return None


def retry_standard_observed_outcome_cleanup(brain):
    """Settle original FILE/journal/cleanup only; NEVER replay a learner."""
    pending = brain.__dict__.get(_PENDING, [])
    while pending_standard_observed_outcome(brain) is not None:
        original = pending[0]
        original.close()
        pending.remove(original)


def validate_credit(value, *, content_sha256, transaction_id, source_identity):
    fields = {"format", "version", "evidenceId", "executionId", "evidenceSha256", "contentSha256", "transactionId", "sourceIdentity",
        "selectionSource", "registeredActionSource", "selectionSha256", "observedAssociationLoss", "creditRule",
        "targetRepresentation", "successReward", "historicalBackpropagation"}
    if (type(value) is not dict or set(value) != fields or value["format"] != RECEIPT_FORMAT or type(value["version"]) is not int or value["version"] != 1
            or value["contentSha256"] != content_sha256 or value["transactionId"] != transaction_id or value["sourceIdentity"] != source_identity
            or value["successReward"] is not False or value["historicalBackpropagation"] is not False or value["creditRule"] != RULE
            or value["targetRepresentation"] != TARGET_KIND
            or type(value["observedAssociationLoss"]) not in (int, float) or not math.isfinite(value["observedAssociationLoss"])
            or value["observedAssociationLoss"] < 0):
        raise ValueError("Standard observed association has another closed source/cursor contract")
    for key in ("evidenceId", "evidenceSha256", "contentSha256", "transactionId", "sourceIdentity", "selectionSha256"):
        if type(value[key]) is not str or re.fullmatch("[a-f0-9]{64}", value[key]) is None:
            raise ValueError("Standard observed association lost its actual source digest")
    import uuid
    try: uuid.UUID(value["executionId"])
    except (ValueError, TypeError, AttributeError): raise ValueError("Standard observed execution identity changed") from None
    _reference(value["selectionSource"], "trace:standard-action-selection:")
    _reference(value["registeredActionSource"], "trace:standard-selected-action:")
    return value


def resume_checkpoint_credit(brain, checkpoint):
    context = _ACTIVE.get()
    if context is None or context.brain is not brain or CHECKPOINT_FIELD not in checkpoint: return
    receipt = validate_credit(checkpoint[CHECKPOINT_FIELD], content_sha256=_learning_sha(context),
        transaction_id=checkpoint["transactionId"], source_identity=checkpoint["sourceIdentity"])
    if (checkpoint["committedRecords"] != 1 or receipt["evidenceId"] != context.evidence_id
            or receipt["executionId"] != context.execution_id or receipt["evidenceSha256"] != context.sha
            or receipt["selectionSource"] != context.selection_ref or receipt["registeredActionSource"] != context.action_ref
            or receipt["selectionSha256"] != context.selection_sha):
        raise ValueError("Standard cursor changed its original action/evidence association")
    context.applied, context.receipt = True, dict(receipt)
    _ASSOCIATIONS[context] = context.receipt, data_sha(context.receipt), metadata_bound(context.receipt)


__all__ = ["observed_outcome", "prepare_before_source_commit", "source_publication", "current_source_receipt",
    "validate_credit", "resume_checkpoint_credit", "StandardOutcomePublication", "retained_standard_observed_outcome",
    "pending_standard_observed_outcome", "retry_standard_observed_outcome_cleanup", "bind_selected_image"]
