"""Prepaid original cue/RNG transfer after genuine text/Root publication.

This retained owner has NO execution method/SourceSnapshot. FILEONLY control
cannot turn it into a decoder invocation. A separately qualified normal
serial CURRENT-Parent operation and durable pre-forward attempt are required.
"""
from __future__ import annotations

import threading
import uuid
import weakref
import copy
import hashlib
import os
from pathlib import Path

from .ultra_inherited_imagination_files import digest


_KEY, _ISSUED = object(), weakref.WeakSet()
_BINDINGS = weakref.WeakKeyDictionary()
_OPERATIONS = weakref.WeakSet()
_CURRENT_BINDINGS = weakref.WeakKeyDictionary()
_OPERATION = "_ultra_deferred_media_operation"


class DeferredInheritedImaginationCue:
    def __init__(self, key, job):
        if key is not _KEY: raise TypeError("deferred cue needs its real original native job")
        from .ultra_inherited_imagination_job import require_inherited_imagination_job
        job = require_inherited_imagination_job(job)
        job.require_control()
        if job.started or job.phase not in ("reserved", "authorized"):
            raise RuntimeError("a started/uncertain producer cannot become an unstarted deferred cue")
        self.job, self.worker, self.root = job, job.worker, job.root
        self.thread, self.phase, self.lease = threading.get_ident(), "preparing", None
        self.source_action_id, self.root_action_id = job.source_action_id, job.root_action_id
        self.turn_id, self.execution_id = job.session.root_turn_id, job.session.entry["id"]
        self.binding = self.choice_record = self.intent_record = self.authorization = None
        self.cue_lease = self.intent_lease = self.output_forecast = None
        self.extra_leases, self.transfer = [], None
        self.selection = None
        self.owner_nonce = uuid.uuid4().hex
        self.operation = None
        self.cancel_requested = threading.Event()
        _ISSUED.add(self)

    @property
    def key(self): return self.root.brain_id, self.root_action_id

    def prepare(self):
        job = self.job
        job.require_control(); job.intent.require_selected(job.intent.action)
        if self.phase != "preparing": raise RuntimeError("deferred cue cannot reprepare/rebase")
        from .ultra_host_activity_state import metadata_bound
        with job.snapshot.protocol_admission():
            self.lease = self.root._ultra_native_host.resources.hooks().acquire(
                262144 + metadata_bound(job.intent.record) * 8 + metadata_bound(job.visible_action) * 8,
                "deferred original inherited cue/RNG and exact metadata custody")
        job.intent.require_selected(job.intent.action)
        self.selection = job.intent.selected_participant
        from .ultra_inherited_binding import require_ultra_selected_participant
        require_ultra_selected_participant(self.root, self.selection)
        if self.selection.media_family is None:
            raise RuntimeError("deferred cue has no genuine original committed family owner")
        self.phase = "prepared"

    def activate(self, proof):
        """Observer-only transfer; no allocation, forward or RNG draw."""
        from .root_metadata_publication import RootMetadataPublication
        if (self not in _ISSUED or type(proof) is not RootMetadataPublication or threading.get_ident() != self.thread
                or self.phase not in ("prepared", "transferring", "retained")):
            raise TypeError("deferred cue has no actual prepared Root publisher")
        proof.require(self.root.engine_path)
        entry = next((row for row in proof.metadata.get("connected_executions", {}).get("entries", ())
            if row.get("id") == self.execution_id), None)
        if entry is None or entry.get("status") != "complete" or entry.get("rootTurnId") != self.turn_id:
            raise ValueError("deferred cue transfer precedes actual committed text/Root completion")
        if self.phase == "retained": return
        if self.transfer is None:
            from .ultra_inherited_imagination import _CHOICE_BINDINGS, _RESTORE_ORIGINS, _tensor_sha, _bind_cpu, _CHOICE_PROGRESS
            import torch
            job, intent = self.job, self.job.intent
            choice = intent.choice
            binding = _CHOICE_BINDINGS.get(choice)
            if (job.started or binding is None or choice in _CHOICE_PROGRESS or choice.generator is not binding.generator
                    or digest(choice.record) != intent.record["choiceSha256"]):
                raise ValueError("deferred cue changed its actual unstarted producer/original private RNG")
            for tensor, geometry, expected in ((choice.cue, binding.cue, binding.cue_sha),
                    (choice.generation_cue, binding.generation_cue, binding.generation_cue_sha),
                    (choice.rng_state, binding.rng_state, binding.rng_sha)):
                geometry.require(tensor)
                if _tensor_sha(tensor, geometry) != expected: raise ValueError("deferred original cue/RNG bytes changed")
            current = binding.generator.get_state()
            if _tensor_sha(current, _bind_cpu(current, torch.uint8, binding.rng_state.shape)) != binding.rng_sha:
                raise ValueError("deferred original generator already advanced outside its producer")
            origin = _RESTORE_ORIGINS.get(choice)
            cue_lease = choice.lease if origin is None else origin.lease
            if cue_lease is None: raise RuntimeError("deferred CPU storage has no actual existing allocation lease")
            from .ultra_inherited_imagination_job import _JOB_OPERANDS
            operands = _JOB_OPERANDS.get(job)
            if operands is None: raise ValueError("deferred cue lost its actual selected operand owner")
            self.binding, self.choice_record, self.intent_record = binding, choice.record, intent.record
            self.cue_lease, self.intent_lease, self.output_forecast = cue_lease, intent.lease, job.lease
            self.extra_leases = [] if origin is None else origin.extra_leases
            self.authorization = job.authorization
            _BINDINGS[self] = (self.worker, self.root, self.key, self.owner_nonce, binding, choice.record, digest(choice.record),
                intent.record, digest(intent.record), operands, self.selection, self.turn_id, self.execution_id)
            self.transfer = (choice, intent, origin, job)
            self.phase = "transferring"  # Strong custody BEFORE any old holder is detached.
        choice, intent, origin, job = self.transfer
        if origin is None: choice.lease = None
        else:
            origin.lease = None; origin.extra_leases = []
        intent.lease = None; job.lease = None; job.authorization = None
        if self.authorization is not None: self.authorization.job = self
        self.worker._native_imagination_jobs[self.key] = self
        job.deferred_owner = self
        self.phase = "retained"
        self.transfer = self.job = None  # No old Session/Choice/SourceSnapshot survives this transfer.

    def require_control(self):
        binding = _BINDINGS.get(self)
        if (self not in _ISSUED or self.phase != "retained" or binding is None
                or self.worker is not binding[0] or self.root is not binding[1] or self.key != binding[2]
                or self.owner_nonce != binding[3] or self.binding is not binding[4] or self.choice_record is not binding[5]
                or digest(self.choice_record) != binding[6] or self.intent_record is not binding[7]
                or digest(self.intent_record) != binding[8] or self.selection is not binding[10]
                or self.turn_id != binding[11] or self.execution_id != binding[12]
                or self.worker.brains.get(self.root.brain_id) is not self.root or self.worker._native_imagination_jobs.get(self.key) is not self):
            raise RuntimeError("deferred cue lost its actual loaded Root/retained allocation owner")

    @property
    def started(self):
        return self.operation is not None and self.operation.started

    def require_cue(self, *, initial=True):
        """Actual original tensors/private RNG, never a caller/restored dict."""
        import torch
        from .ultra_inherited_imagination import _tensor_sha, _bind_cpu
        self.require_control()
        if threading.get_ident() != self.thread: raise RuntimeError("deferred original cue belongs to its real neural thread")
        binding = self.binding
        for tensor, expected in ((binding.cue, binding.cue_sha), (binding.generation_cue, binding.generation_cue_sha),
                (binding.rng_state, binding.rng_sha)):
            tensor.require(tensor.tensor)  # Identity/geometry BEFORE any bytes.
            if _tensor_sha(tensor.tensor, tensor) != expected: raise ValueError("deferred original cue/RNG bytes changed")
        if initial:
            state = binding.generator.get_state()
            if _tensor_sha(state, _bind_cpu(state, torch.uint8, binding.rng_state.shape)) != binding.rng_sha:
                raise ValueError("deferred original private RNG already advanced; media must not regenerate")

    def authorize(self, params):
        """File-only original Main journal/claim check, not a compute grant."""
        from .ultra_inherited_imagination_job import _Authorization
        self.require_control()
        if params.get("streamId") != self.turn_id:
            raise ValueError("deferred media authorization changed its original root turn")
        if self.authorization is None:
            if self.started: raise RuntimeError("uncertain started media cannot accept a new execution identity")
            self.authorization = _Authorization(self, params)  # Strong custody BEFORE FD/admission.
        elif self.authorization.execution_id != params.get("executionId"):
            raise ValueError("deferred media cannot replace its original Main authorization")
        if not self.authorization.verified: self.authorization.open(params)
        else: self.authorization.require()

    def continuation_unavailable(self):
        self.require_control()
        from .offload import NeuralStateResourcePause
        error = NeuralStateResourcePause("original deferred media retains its cue/RNG; normal-serial CURRENT-Parent continuation is not yet qualified",
            {"paused": True, "recoverable": True, "deferredImaginationContinuationRequired": True})
        error.retirement_owner = self
        raise error


class _DeferredMediaOperation:
    """One real normal-serial CURRENT operation, not a restored Source wrapper."""
    def __init__(self, key, owner, owner_lease, request_id):
        if key is not _KEY or not is_deferred_cue(owner):
            raise TypeError("deferred media needs its actual transferred original cue")
        owner.require_control()
        self.owner, self.worker, self.root = owner, owner.worker, owner.root
        self.owner_lease, self.thread, self.request_id = owner_lease, threading.get_ident(), request_id
        self.source = owner.selection.original_source(self.root).brain
        self.selection, self.family = owner.selection, owner.selection.media_family
        self.snapshot = self.start_snapshot = self.group = self.publication_state = self.observation = None
        self.root_owner = self.start_receipt = self.artifact_receipt = None
        self.start_state = self.artifact_state = None
        self.attempt = self.artifact_record = self.generated_result = None
        self.file = self.result_file = self.result_lease = self.effects = self.permit = None
        self.artifact_identity = self.result_identity = None
        self.metadata_leases, self.delivery = [], None
        self.phase, self.started, self.busy = "prepared", False, False
        self._publication_kind = self._publication_parent = None
        self.current_root_fd = None
        _OPERATIONS.add(self)

    def require_serial(self):
        from .brain_lease import BrainOwnerLease
        from .brain import AdaptiveBrain
        from .ultra_inherited_binding import require_ultra_selected_participant
        self.owner.require_control()
        if (self not in _OPERATIONS or self.owner.operation is not self or self.worker.brains.get(self.root.brain_id) is not self.root
                or self.root.__dict__.get(_OPERATION) is not self or threading.get_ident() != self.thread
                or self.worker._active_request != ("continue_inherited_imagination", self.request_id)
                or type(self.owner_lease) is not BrainOwnerLease or self.worker._brain_leases.get(self.root.brain_id) is not self.owner_lease
                or self.owner_lease.storage_path != self.root.storage_path.resolve()):
            raise RuntimeError("deferred media lost its SAME loaded serial Worker/exclusive current owner")
        self.owner_lease.assert_exclusive()
        require_ultra_selected_participant(self.root, self.selection)
        if self.selection.original_source(self.root).brain is not self.source or self.selection.media_family is not self.family:
            raise ValueError("deferred media replaced its original registered contributor family")
        if (type(self.root) is not AdaptiveBrain or type(self.source) is not AdaptiveBrain
                or getattr(self.source.generate_modality, "__self__", None) is not self.source
                or getattr(self.source.generate_modality, "__func__", None) is not AdaptiveBrain.generate_modality):
            raise ValueError("deferred media may execute only its actual original same-brain producer")
        if self.owner.authorization is None or not self.owner.authorization.verified:
            raise ValueError("deferred media has no actual original Main authorization")
        self.owner.authorization.require()

    def _pointer(self):
        entry = next((row for row in self.root.connected_executions["entries"] if row["id"] == self.owner.execution_id), None)
        if entry is None or entry.get("status") != "complete" or entry.get("rootTurnId") != self.owner.turn_id:
            raise ValueError("deferred media requires its genuine text-completed original Root entry")
        rows = entry.get("ultraNativeResume", {}).get("imaginationIntents", ())
        matches = [row for row in rows if row["sourceActionId"] == self.owner.source_action_id]
        if len(matches) != 1 or matches[0]["intentSha256"] != digest(self.owner.intent_record):
            raise ValueError("deferred media lost its exact original committed Root intent")
        return matches[0]

    def _capture(self):
        self.require_serial(); self.owner.require_cue(initial=not self.started)
        if self.start_receipt is not None: self.require_current_parent()
        if self.snapshot is None:
            from .ultra_connected_transaction import UltraConnectedSourceSnapshot
            try: self.snapshot = UltraConnectedSourceSnapshot.capture(self.root)
            except BaseException as error:
                retained = getattr(error, "retirement_owner", None)
                if type(retained) is UltraConnectedSourceSnapshot: self.snapshot = retained
                error.retirement_owner = self
                raise
        self.family.require_current(self.snapshot, self.selection)
        if self.start_receipt is not None: self.require_current_parent()
        self.require_serial()

    def _prepare_start(self):
        from .ultra_inherited_imagination_files import validate_attempt, validate_attempt_pointer, native_data_operation_id
        self._capture()
        pointer = self._pointer()
        if pointer.get("artifact") is not None or pointer.get("attempt") is not None:
            # A new process/owner cannot infer an unstarted effect from DATA.
            raise RuntimeError("the original media already has durable started/artifact fate; retain it, never regenerate")
        data, auth = self.owner.intent_record, self.owner.authorization
        record = validate_attempt({"format": "omni-ultra-inherited-imagination-attempt", "version": 1,
            "rootBrainId": self.root.brain_id, "rootExecutionId": self.owner.execution_id, "rootTurnId": self.owner.turn_id,
            "rootActionId": self.owner.root_action_id, "sourceBrainId": data["sourceBrainId"], "sourceTurnId": data["sourceTurnId"],
            "sourceActionId": self.owner.source_action_id, "intentSha256": digest(data), "choiceSha256": data["choiceSha256"],
            "generationFamilySha256": digest(self.family.data), "authorizationExecutionId": auth.execution_id,
            "authorizationIntentSha256": auth.raw_sha,
            "operationId": native_data_operation_id(self.root.brain_id, self.owner.execution_id, self.owner.root_action_id, auth.execution_id),
            "stage": "started", "sourceIntentRef": copy.deepcopy(pointer["sourceRef"]), "rootIntentRef": copy.deepcopy(pointer["rootRef"])})
        self.attempt = {"record": record, "sourceRef": None, "rootRef": None}  # Strong before SQL/body callbacks.
        self.start_snapshot = self.snapshot
        with self.snapshot.mutation():
            for brain, identifier, turn, ref in ((self.source, self.owner.source_action_id, data["sourceTurnId"], "sourceRef"),
                    (self.root, self.owner.root_action_id, self.owner.turn_id, "rootRef")):
                self.snapshot.participant(brain).require(brain)
                row = {"id": "ultra-inherited-imagination-attempt:" + identifier, "kind": "ultra-inherited-imagination-attempt",
                    "turnId": turn, "attention_epoch": brain._attention_epoch(), "attempt": record}
                if brain.conversation.payload_by_id("trace", row["id"]) is not None:
                    raise RuntimeError("an existing native media attempt is uncertain, not permission to execute again")
                brain.conversation.append("trace", (row,))
                self.attempt[ref] = brain.conversation.entry_reference("trace", row["id"])
            validate_attempt_pointer(self.attempt)
            pointer["attempt"] = copy.deepcopy(self.attempt)

    def _observed(self, proof):
        """FILE data match only; the component disposition owns actual fate."""
        proof.require(self.root.engine_path)
        entry = next((row for row in proof.metadata.get("connected_executions", {}).get("entries", ())
            if row.get("id") == self.owner.execution_id), None)
        rows = () if entry is None else entry.get("ultraNativeResume", {}).get("imaginationIntents", ())
        pointer = next((row for row in rows if row.get("sourceActionId") == self.owner.source_action_id), None)
        expected = self.attempt if self._publication_kind == "start" else self.artifact_record
        actual = None if pointer is None else pointer.get("attempt" if self._publication_kind == "start" else "artifact")
        if actual != expected or pointer.get("intentSha256") != digest(self.owner.intent_record):
            raise ValueError("actual Root media publication changed its original staged descriptor")
        parent = self.root.__dict__.get("ultra_state_manifest")
        proof.require_original_parent(parent)
        self._publication_parent = parent  # Identity ACK before proof/serialization cleanup, not a FILE compute grant.
        if self._publication_kind == "start" and self.current_root_fd is None:
            from .ultra_inherited_imagination_job import _identity
            self.current_root_fd = os.dup(proof.file)  # Same actual share-delete capable FD, not a reopened JSON issuer.
            _CURRENT_BINDINGS[self] = (self.current_root_fd, _identity(os.fstat(self.current_root_fd)),
                proof.canonical_sha256, parent, digest(parent))

    def require_current_parent(self):
        """Actual CURRENT filename/FD/raw bytes, independent of fixed receipt DATA."""
        import stat
        from .ultra_inherited_imagination_job import _identity
        binding = _CURRENT_BINDINGS.get(self)
        if (binding is None or self.current_root_fd != binding[0] or self.root.__dict__.get("ultra_state_manifest") is not binding[3]
                or digest(binding[3]) != binding[4] or self.start_receipt is None or self.start_receipt.parent is not binding[3]):
            raise ValueError("original media start is no longer the actual CURRENT Root parent")
        path, descriptor = self.root.engine_path / "brain.json", binding[0]
        before, named = os.fstat(descriptor), path.lstat()
        if (not stat.S_ISREG(before.st_mode) or not stat.S_ISREG(named.st_mode) or stat.S_ISLNK(named.st_mode)
                or before.st_nlink != 1 or _identity(before) != binding[1] or _identity(named) != binding[1]):
            raise ValueError("CURRENT Root start filename no longer owns its original actual descriptor")
        os.lseek(descriptor, 0, os.SEEK_SET)
        checksum, total = hashlib.sha256(), 0
        while True:
            block = os.read(descriptor, 65536)
            if not block: break
            checksum.update(block); total += len(block)
        os.lseek(descriptor, 0, os.SEEK_SET)
        if (total != binding[1][2] or checksum.hexdigest() != binding[2]
                or _identity(os.fstat(descriptor)) != binding[1] or _identity(path.lstat()) != binding[1]):
            raise ValueError("CURRENT Root start bytes changed before the actual original media forward")

    def _publish(self, kind):
        from .ultra_complete_state import owned_complete_state
        from .ultra_complete_group import UltraCompleteStateGroup
        from .ultra_complete_commit import pending_complete_publication, require_complete_publication_disposition
        from .root_metadata_publication import observe_root_metadata_publication
        self.require_serial()
        if self.publication_state is None:
            if self.group is not None:
                raise RuntimeError("the original media publication preparation is retained; no replacement Group is allowed")
            self.root_owner = owned_complete_state(self.root)
            self._publication_kind = kind
            self.snapshot.prepare_publication()
            self.group = UltraCompleteStateGroup(self.root_owner.all_owners())
            try:
                with observe_root_metadata_publication(self.root, self._observed, publisher_owner=self.root_owner) as observation:
                    self.observation = observation
                    with self.group:
                        self.group.stage(self.root_owner)
                        self.publication_state = self.group.publication_state(self.root_owner)
            except BaseException as error:
                if self.publication_state is None:
                    self.publication_state = pending_complete_publication(self.root_owner)
                error.retirement_owner = self
                raise
        state = self.publication_state
        if state is None: raise RuntimeError("media publication lost its actual THIS-stage Complete state")
        from .ultra_complete_abort import settle_complete_enclosing_abort, CompleteEnclosingAbortAcknowledged
        aborted = settle_complete_enclosing_abort(state, self.root_owner, self.snapshot)
        if aborted is not None:
            # Original CURRENT rollback and Group cleanup are acknowledged;
            # this is not a durable start/artifact and must not run generation.
            raise CompleteEnclosingAbortAcknowledged(aborted)
        receipt = state.settle(state.owner)
        require_complete_publication_disposition(receipt, self.root_owner, global_root=True, settled=True, durable=True)
        if receipt.outcome != "selected":
            raise RuntimeError("original media start/artifact Root was not selected; its exact rollback remains required")
        if not self.observation.acknowledged:
            raise RuntimeError("media publication still owns its original FILE observer handoff")
        if self._publication_parent is not receipt.parent:
            raise ValueError("media FILE descriptor and actual Complete component fate disagree")
        return receipt

    def require_generation_boundary(self):
        from .ultra_complete_commit import require_complete_publication_disposition
        self.require_serial()
        require_complete_publication_disposition(self.start_receipt, self.root_owner, global_root=True, settled=True, durable=True)
        if (self.start_receipt.outcome != "selected" or self.snapshot is None or self.snapshot.closed
                or self.snapshot.state != "mutating" or self._publication_kind != "generation"
                or self.attempt is None or self._pointer().get("attempt") != self.attempt):
            raise RuntimeError("deferred media forward precedes its actual Root start/component/current rollback boundary")
        self.snapshot.participant(self.source).require(self.source)
        self.require_current_parent()
        self.family.require_current(self.snapshot, self.selection)
        self.require_current_parent()

    def cancelled(self): return self.owner.cancel_requested.is_set() or self.worker._cooperative_cancel.is_set()

    def run(self):
        self.require_serial()
        if self.busy: raise RuntimeError("deferred media cannot recursively enter its current serial operation")
        if self.started and self.artifact_record is None:
            raise RuntimeError("started native media is uncertain until its original artifact commits; it must not regenerate")
        self.busy = True
        try:
            if self.artifact_record is not None:
                if self.artifact_receipt is None:
                    self.artifact_receipt = self._publish("artifact")
                    self.artifact_state = self.publication_state
                return self._finish_artifact()
            if self.attempt is None: self._prepare_start()
            if self.start_receipt is None:
                self.start_receipt = self._publish("start")
                self.start_state = self.publication_state  # Receipt's weak origin does not retain expired serialization scopes.
            # The pre-start beforeimage is accepted only after real component
            # settlement, never merely after FILE selection or caller flags.
            if self.start_snapshot is not None:
                if not self.start_snapshot.closed: self.start_snapshot.accept()
                elif self.start_snapshot.state != "accepted": raise ValueError("selected media start has no actual accepted current source")
                if self.snapshot is self.start_snapshot: self.snapshot = None
                self.start_snapshot = None
                self.group = self.publication_state = self.observation = None
                self._publication_kind = "generation"
            self._capture()  # Fresh CURRENT cortex/activity/rollback; no old Source or stale selection state.
            return self._generate()
        except BaseException as error:
            if not self.started and self.group is None:
                # No Root publication is in flight. Restore only THIS real
                # current beforeimage so resource review/unrelated text does
                # not stay frozen by a stale pending media family.
                try:
                    self.family.retry_current_reads()
                    if self.snapshot is not None:
                        if not self.snapshot.closed: self.snapshot.close()
                        if self.start_snapshot is self.snapshot: self.start_snapshot = None
                        self.snapshot = None
                    if self.start_receipt is None: self.attempt = None
                    if self.root.__dict__.get(_OPERATION) is self: self.root.__dict__.pop(_OPERATION)
                    if isinstance(error, ValueError): self.phase = "family-changed"
                except BaseException as cleanup:
                    cleanup.retirement_owner = self
                    raise cleanup from error
            error.retirement_owner = self
            if self.phase == "family-changed":
                from .offload import NeuralStateResourcePause
                pause = NeuralStateResourcePause("the original pending media family/current parent changed; its intent is retained for a fresh reviewed choice",
                    {"paused": True, "recoverable": True, "originalImaginationFamilyChanged": True, "freshReviewedChoiceRequired": True})
                pause.retirement_owner = self.owner
                raise pause from error
            raise
        finally: self.busy = False

    def _generate(self):
        """The existing native producer, once, from the actual original cue."""
        from .ultra_state_store import _safe_ancestors
        from .ultra_app_activity import native_activity_call
        from .ultra_inherited_imagination_generation import deferred_imagination_generation
        from .ultra_inherited_imagination_job import _ArtifactEffects
        self.owner.require_cue()
        directory = self.root.engine_path / "inherited-imagination" / self.owner.execution_id / self.owner.root_action_id / "artifacts"
        _safe_ancestors(self.root.engine_path)
        for parent in (directory.parent.parent.parent, directory.parent.parent, directory.parent, directory):
            if not parent.exists(): parent.mkdir()
            _safe_ancestors(parent)
        if (directory.parent / "result.json").exists() or any(directory.iterdir()):
            raise RuntimeError("the exact native artifact namespace is already uncertain; no regeneration is permitted")
        if self.cancelled(): raise InterruptedError("original deferred media was stopped before forward")
        self.effects = _ArtifactEffects(self, directory)
        arguments = self.owner.intent_record["arguments"]
        with self.snapshot.mutation():
            self.require_generation_boundary()
            self.permit = deferred_imagination_generation(self)
            with self.permit.execution():
                self.started = True  # BEFORE the first original media benchmark/forward; never reset.
                result = native_activity_call(self.source, self.source.generate_modality,
                    modality=arguments["modality"], prompt=arguments.get("prompt", ""), concept_ids=arguments.get("conceptIds"),
                    concept_id_view=arguments.get("conceptIdView"), source_turn_id=arguments.get("sourceTurnId", ""),
                    settings={"outputMode": "auto", **arguments.get("settings", {})}, seed=self.owner.binding.seed,
                    cancel_check=self.cancelled, _ultra_inherited_imagination=self.permit)
        self.family.require_current(self.snapshot, self.selection)
        self._seal_artifact(result, directory)
        self.artifact_receipt = self._publish("artifact")
        self.artifact_state = self.publication_state
        return self._finish_artifact()

    def _finish_artifact(self):
        if self.snapshot is not None:
            if not self.snapshot.closed: self.snapshot.accept()
            elif self.snapshot.state != "accepted": raise ValueError("selected native artifact has no actual accepted current source")
            self.snapshot = None
        from .ultra_inherited_imagination_job import deferred_artifact_delivery
        self.delivery = deferred_artifact_delivery(self)
        return self.delivery

    def _seal_artifact(self, result, directory):
        from .ultra_inherited_imagination_job import _identity, _file_hash, _canonical_chunks
        from .ultra_inherited_imagination_files import ARTIFACT_FORMAT, validate_artifact
        from .ultra_host_activity_state import metadata_bound
        path = Path(result["path"])
        if path.parent != directory: raise ValueError("deferred media escaped its actual original artifact namespace")
        self.effects.finalize(path)
        self.file = os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb", buffering=0)
        self.artifact_identity = _identity(os.fstat(self.file.fileno()))
        if path.is_symlink() or _identity(path.lstat()) != self.artifact_identity or _file_hash(self.file) != result["artifactSha256"]:
            raise ValueError("deferred native artifact lost its actual generated bytes")
        self.generated_result = {**result, "path": path.relative_to(self.root.engine_path).as_posix()}
        with self.snapshot.protocol_admission():
            self.metadata_leases.append(self.root._ultra_native_host.resources.hooks().acquire(
                metadata_bound(self.generated_result) * 24 + 262144, "deferred original media canonical result metadata"))
        self.permit.require_origin(self.owner)
        checksum, count = hashlib.sha256(), 0
        for block in _canonical_chunks(self.generated_result): checksum.update(block); count += len(block)
        result_sha = checksum.hexdigest(); result_path = directory.parent / "result.json"
        self.result_lease = self.root.resource_policy.reserve_spill(count + 65536, "deferred original immutable canonical result")
        self.result_file = os.fdopen(os.open(result_path, os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600), "r+b", buffering=0)
        actual, total = hashlib.sha256(), 0
        for block in _canonical_chunks(self.generated_result):
            actual.update(block); total += len(block); view = memoryview(block)
            while view:
                written = self.result_file.write(view)
                if not written: raise OSError("deferred canonical result writer made no progress")
                view = view[written:]
        os.fsync(self.result_file.fileno())
        self.result_identity = _identity(os.fstat(self.result_file.fileno()))
        if (total != count or actual.hexdigest() != result_sha or result_path.is_symlink()
                or _identity(result_path.lstat()) != self.result_identity or _file_hash(self.result_file) != result_sha):
            raise ValueError("deferred result changed across its actual publication admissions")
        self.result_lease.commit(path=result_path, promised_bytes=count, retain_open_backing=True)
        self.artifact_record = validate_artifact({"format": ARTIFACT_FORMAT, "version": 1,
            "sourceActionId": self.owner.source_action_id, "rootActionId": self.owner.root_action_id,
            "intentSha256": digest(self.owner.intent_record), "authorizationExecutionId": self.owner.authorization.execution_id,
            "path": self.generated_result["path"], "bytes": self.artifact_identity[2], "sha256": result["artifactSha256"],
            "mimeType": result["mimeType"], "modality": self.owner.intent_record["arguments"]["modality"],
            "resultPath": result_path.relative_to(self.root.engine_path).as_posix(), "resultBytes": count, "resultSha256": result_sha,
            "randomness": self.permit.randomness.summary()})
        with self.snapshot.mutation():
            for brain, identifier, turn in ((self.source, self.owner.source_action_id, self.owner.intent_record["sourceTurnId"]),
                    (self.root, self.owner.root_action_id, self.owner.turn_id)):
                self.snapshot.participant(brain).require(brain)
                row = {"id": "ultra-inherited-imagination-artifact:" + identifier, "kind": "ultra-inherited-imagination-artifact",
                    "turnId": turn, "attention_epoch": brain._attention_epoch(), "artifact": self.artifact_record}
                if brain.conversation.payload_by_id("trace", row["id"]) is not None:
                    raise ValueError("deferred media cannot replace an existing actual original artifact outcome")
                brain.conversation.append("trace", (row,))
            self._pointer()["artifact"] = copy.deepcopy(self.artifact_record)

    def require_artifact(self):
        from .ultra_inherited_imagination_job import _identity
        if (self not in _OPERATIONS or self.artifact_record is None or self.file is None or self.file.closed
                or _identity(os.fstat(self.file.fileno())) != self.artifact_identity
                or _identity((self.root.engine_path / self.artifact_record["path"]).lstat()) != self.artifact_identity
                or self.result_file is None or self.result_file.closed or _identity(os.fstat(self.result_file.fileno())) != self.result_identity
                or _identity((self.root.engine_path / self.artifact_record["resultPath"]).lstat()) != self.result_identity):
            raise ValueError("deferred artifact lost its exact actual generated FD/result custody")

    def finish_delivery_custody(self, delivery):
        """Cleanup-only after exact private FILE custody; no source reread."""
        from .ultra_inherited_imagination_job import require_inherited_imagination_delivery
        from .ultra_complete_commit import require_complete_publication_disposition
        delivery = require_inherited_imagination_delivery(delivery)
        if self.phase == "retired":
            if self.delivery is not delivery: raise ValueError("deferred cleanup ACK changed its exact file owner")
            return
        if (self not in _OPERATIONS or self.delivery is not delivery or self.snapshot is not None
                or delivery.worker is not self.worker or delivery.root is not self.root
                or self.worker._native_imagination_jobs.get(delivery.key) is not delivery):
            raise ValueError("deferred original cue cleanup precedes its actual same file/RAM handoff")
        require_complete_publication_disposition(self.artifact_receipt, self.root_owner, global_root=True, settled=True, durable=True)
        owner = self.owner
        self.phase, owner.phase = "retiring", "retiring"
        if self.permit is not None:
            self.permit.retire(self); self.permit = None
        if self.current_root_fd is not None:
            from .ultra_inherited_imagination_job import _identity
            binding = _CURRENT_BINDINGS.get(self)
            if binding is None or self.current_root_fd != binding[0] or _identity(os.fstat(self.current_root_fd))[:3] != binding[1][:3]:
                raise ValueError("deferred Root descriptor cleanup lost its original exact FD")
            os.close(self.current_root_fd); self.current_root_fd = None
            _CURRENT_BINDINGS.pop(self, None)
        # Drop every actual tensor/metadata alias BEFORE acknowledging its
        # allocation close. A failed release keeps the SAME cleanup owner.
        _BINDINGS.pop(owner, None)
        owner.binding = owner.choice_record = owner.intent_record = None
        owner.selection = None
        self.generated_result = None
        if owner.authorization is not None:
            owner.authorization.close(); owner.authorization = None
        while owner.extra_leases:
            owner.extra_leases[0].release(); owner.extra_leases.pop(0)
        for name in ("cue_lease", "intent_lease", "lease"):
            lease = getattr(owner, name)
            if lease is not None: lease.release(); setattr(owner, name, None)
        if self.root.__dict__.get(_OPERATION) is self: self.root.__dict__.pop(_OPERATION)
        owner.operation = owner.root = owner.worker = None
        owner.phase = "retired"
        self.owner = self.source = self.selection = self.family = self.root_owner = None
        self.group = self.publication_state = self.observation = self.start_receipt = self.artifact_receipt = None
        self.start_state = self.artifact_state = None
        self.attempt = self.artifact_record = self._publication_parent = None
        self.root = self.worker = self.owner_lease = None
        self.phase = "retired"


def require_deferred_media_operation(value):
    if type(value) is not _DeferredMediaOperation or value not in _OPERATIONS:
        raise TypeError("deferred media operation has no actual original transferred/current owner")
    return value


def continue_deferred_imagination(worker, params, request_id):
    from .ultra_inherited_imagination_files import validate_continuation_request
    from .ultra_inherited_imagination import require_public_inherited_imagination
    from .connected_execution import require_joint_mutation_allowed
    from .brain_lease import BrainOwnerLease
    params = validate_continuation_request(params)
    value = worker._native_imagination_jobs.get((params["brainId"], params["neuralActionId"]))
    from .ultra_inherited_imagination_job import UltraInheritedImaginationDelivery, acknowledge_deferred_continuation
    if type(value) is UltraInheritedImaginationDelivery:
        if Path(params["storagePath"]).resolve() != value.root.storage_path.resolve():
            raise ValueError("completed native continuation changed its actual private brain directory")
        return acknowledge_deferred_continuation(value, params)
    if not is_deferred_cue(value): raise RuntimeError("the exact original deferred cue is unavailable; it must not regenerate")
    value.require_control()
    if (params["streamId"] != value.turn_id or params["ownerNonce"] != value.owner_nonce
            or params["intentSha256"] != digest(value.intent_record) or value.authorization is None
            or params["authorizationExecutionId"] != value.authorization.execution_id
            or Path(params["storagePath"]).resolve() != value.root.storage_path.resolve()):
        raise ValueError("deferred continuation replaced its actual original owner/authorization/private directory")
    require_public_inherited_imagination()  # Product availability; exact owner/commit checks follow.
    worker._require_pending_idle_output_settled(params)  # Loaded scalar guards only, never _get/Load.
    from .idle_speech import require_idle_mutation_allowed
    require_idle_mutation_allowed(value.root, operation="continue original inherited imagination")
    require_joint_mutation_allowed(value.root, operation="continue original inherited imagination")
    lease = worker._brain_leases.get(params["brainId"])
    if type(lease) is not BrainOwnerLease: raise RuntimeError("deferred media requires its existing exclusive neural owner")
    lease.assert_exclusive()
    if value.operation is None:
        if value.root.__dict__.get(_OPERATION) is not None:
            raise RuntimeError("another actual deferred operation still owns current Root settlement")
        operation = _DeferredMediaOperation(_KEY, value, lease, request_id)
        value.operation = operation
        value.root.__dict__[_OPERATION] = operation  # BEFORE the first admission/snapshot callback.
    else:
        operation = require_deferred_media_operation(value.operation)
        if operation.busy: raise RuntimeError("deferred continuation is already active")
        if operation.phase == "family-changed":
            from .offload import NeuralStateResourcePause
            error = NeuralStateResourcePause("the original media family changed; retain its original idea/intent for a fresh reviewed choice",
                {"paused": True, "recoverable": True, "originalImaginationFamilyChanged": True, "freshReviewedChoiceRequired": True})
            error.retirement_owner = value
            raise error
        held = value.root.__dict__.get(_OPERATION)
        if held is not None and held is not operation:
            raise RuntimeError("another actual current operation owns Root settlement")
        value.root.__dict__[_OPERATION] = operation
        operation.request_id = request_id  # New raw correlation, SAME actual retained operation.
    operation.run()
    return {"format": "omni-ultra-inherited-imagination-continuation", "version": 1, "state": "artifact-committed",
        **{name: params[name] for name in ("brainId", "streamId", "neuralActionId", "authorizationExecutionId", "ownerNonce", "intentSha256")}}


def require_no_unsettled_deferred_operation(brain):
    value = brain.__dict__.get(_OPERATION)
    if value is None: return
    if type(value) is not _DeferredMediaOperation or value not in _OPERATIONS or value.root is not brain:
        raise ValueError("current Root has an unknown deferred-operation holder")
    from .offload import NeuralStateResourcePause
    error = NeuralStateResourcePause("the original current media publication/rollback still owns this loaded Root",
        {"paused": True, "recoverable": True, "deferredImaginationSettlementRequired": True})
    error.retirement_owner = value
    raise error


def prepare_deferred_cue(job):
    value = getattr(job, "deferred_owner", None)
    if value is None:
        value = DeferredInheritedImaginationCue(_KEY, job)
        job.deferred_owner = value  # Before first admission, not a serialized ownership flag.
    if type(value) is not DeferredInheritedImaginationCue or value not in _ISSUED:
        raise TypeError("deferred original cue lost its actual prepaid owner")
    if value.phase == "preparing": value.prepare()
    return value


def is_deferred_cue(value):
    return type(value) is DeferredInheritedImaginationCue and value in _ISSUED


def require_deferred_authorization_context(value):
    if not is_deferred_cue(value): raise TypeError("deferred authorization needs its actual transferred cue owner")
    value.require_control()
    binding = _BINDINGS[value]
    operands = binding[9]
    if digest(operands[0]) != operands[1]: raise ValueError("deferred media changed its original visible operands")
    return operands, value.turn_id


__all__ = ["DeferredInheritedImaginationCue", "prepare_deferred_cue", "is_deferred_cue"]
