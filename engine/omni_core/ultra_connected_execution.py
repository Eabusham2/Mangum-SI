"""Native26 inherited execution over real preserved private parent owners.

There is no BorrowedRegionalOwner, shallow brain/model copy, legacy tensor
runtime or process RNG restoration here. Immutable original/current capsules
are decoded only after exact state comparison against the SAME native owners.
The all-source beforeimage is prepaid before generation and owns abort fate.
"""
from __future__ import annotations

import copy
from contextlib import ExitStack, contextmanager
from pathlib import Path
import threading
import weakref

from .connected_execution import (ConnectedExecutionSession, _digest, inherited_action_id,
    _inside, validated_connected_executions)
from .execution_checkpoint import ExecutionCheckpointStore, canonical
from .execution_state_codec import file_digest
from .ultra_connected_transaction import UltraConnectedSourceSnapshot
from .ultra_inherited_binding import actual_inherited_source, matched_inherited_cursor, UltraInheritedAdoptionBaseline


_RETAINED_SESSION = "_ultra_retained_inherited_execution_session"
_COMPLETE_KEY, _COMPLETE_LIFETIMES = object(), weakref.WeakSet()
_COMPLETE_STACK_ACKS, _COMPLETE_STACK_CLOSING = weakref.WeakSet(), weakref.WeakSet()
_COMPLETE_STACK_ERRORS = weakref.WeakKeyDictionary()


def settle_native_inherited_session(root):
    """Retry only the exact session whose previous cleanup/recovery failed.

    A root-side strong reference exists before the first source callback, so
    even a constructor or release failure keeps its actual recovery owner.
    This is not permission to interrupt an active turn or accept a foreign
    retirement object merely because it exposes a ``close`` method.
    """
    session = root.__dict__.get(_RETAINED_SESSION)
    if session is None:
        if root.__dict__.get("_connected_execution_active") is not None:
            raise RuntimeError("another inherited native execution owns the active writer")
        return False
    if (type(session) is not UltraInheritedExecutionSession or session.root is not root
            or root.__dict__.get("_connected_execution_active") != session._execution_id or session.closed):
        raise ValueError("native inherited settlement lost its exact retained root-session custody")
    if not session._settlement_required:
        raise RuntimeError("an active native inherited invocation has no failed settlement to retry")
    session.close()
    return True


class _WorkingPublication:
    """Prove the requested SQL edit already has its real prepaid beforeimage."""
    def __init__(self, source, brain): self.source, self.brain, self.prepared = source, brain, False
    def stage(self):
        self.source.participant(self.brain).require(self.brain)
        live = self.source.snapshot.live_hosts
        records = [record for record in live.records if record.brain is self.brain]
        if (len(records) != 1 or not live._active or records[0].sql[1][1] is not self.brain.paged_working_memory
                or not any(backup.kind == "working" for backup in records[0].sql_backups)):
            raise RuntimeError("native working edit lost its actual prepaid SQLite beforeimage")
        self.prepared = True


class _RootPublicationLifetime:
    """The SAME outer execution-publication context, not a replacement Save."""
    def __init__(self, key, session, owner, *, kind, store=None):
        if key is not _COMPLETE_KEY or owner.brain is not session.root:
            raise TypeError("Root publication lifetime needs its actual native session/owner")
        self.session, self.owner, self.snapshot = session, owner, session.source_snapshot
        self.thread, self.kind, self.store = threading.get_ident(), kind, store
        self.stack = ExitStack() if kind == "resuspend" else None
        self._origin = session, owner, self.snapshot, self.stack, kind
        self._state_origin = None
        self.publication = self.checkpoint = self.group = self.state = self.receipt = self.saved = None
        self.busy, self.closed, self.stack_ack, self.stack_failed = False, False, self.stack is None, False
        self.derived_ack = self.source_ack = False
        _COMPLETE_LIFETIMES.add(self)
        if self.stack is None: _COMPLETE_STACK_ACKS.add(self)
        session._complete_publication_lifetimes.append(self)  # BEFORE any context entry/admission/FS callback.

    def require(self):
        session = self.session
        if (self not in _COMPLETE_LIFETIMES or self.closed or self.thread != threading.get_ident()
                or session is None or self.owner.brain is not session.root or session.source_snapshot is not self.snapshot
                or self._origin != (session, self.owner, self.snapshot, self.stack, self.kind)
                or not any(value is self for value in session._complete_publication_lifetimes)):
            raise ValueError("Root publication lost its SAME outer source/context owner")
        return session

    def bind_state(self, state):
        from .ultra_complete_commit import UltraCompletePublicationState
        self.require()
        if type(state) is not UltraCompletePublicationState:
            raise ValueError("Root publication has no actual THIS-stage Complete state")
        state.require_owner(state.owner)
        if self._state_origin is not None and self._state_origin is not state:
            raise ValueError("Root publication cannot replace its original Complete candidate")
        if state.group is not None and state.group is not self.group:
            raise ValueError("Root publication state belongs to another original Group")
        self.state = self._state_origin = state

    def capture_pending(self):
        from .ultra_complete_commit import pending_complete_publication
        session = self.require()
        state = pending_complete_publication(self.owner)
        if state is None: return False
        state.require_owner(state.owner)
        if self.group is not None and state.group is not self.group:
            raise ValueError("Root outer publication cannot capture another original Group")
        if self.group is None: self.group = state.group
        self.bind_state(state)
        session._settlement_required = True
        return True

    def require_resolution(self, session):
        from .ultra_complete_commit import require_complete_publication_disposition
        if self.require() is not session or not self.busy or session._complete_resolution is not self:
            raise ValueError("Root publication resolution is not its actual fixed-latch boundary")
        if self.state is not self._state_origin or self.state is None or self.receipt is not self.state.receipt:
            raise ValueError("Root publication resolution cannot substitute historical/foreign receipt data")
        require_complete_publication_disposition(self.receipt, self.owner, global_root=True, settled=False, durable=True)
        if self.receipt.outcome != "selected": raise ValueError("an OLD Root has no selected data-handoff boundary")

    def reconcile_selected(self):
        session = self.require()
        self.require_resolution(session)
        session._committed = True  # Actual GLOBAL durable disposition, never exception/JSON flags.
        if self.publication is not None:
            from .ultra_execution_checkpoint import UltraExecutionPublication
            if (type(self.publication) is not UltraExecutionPublication or self.publication.brain is not session.brain
                    or self.publication.store is not self.store):
                raise ValueError("Root disposition changed its original pending execution publication")
            self.publication._global_committed = True
        if self.checkpoint is not None:
            # Replacement-known is NOT retention ACK. The actual core actor
            # acknowledged THIS captured candidate before issuing its receipt.
            self.state.require_checkpoint_ack(self.checkpoint)
        for publication in session._imagination_publications:
            if publication.root_owner is self.owner and publication.group is self.group:
                publication.reconcile_complete_disposition(self.receipt, self.state)
        result = session._root_result_publication
        if self.kind == "result" and result is not None:
            if result.get("lifetime") is not self:
                raise ValueError("Root result cannot reconcile another publication lifetime")
            result["rootKnown"], result["parent"] = True, self.receipt.parent

    def settle(self):
        from .ultra_complete_commit import require_complete_publication_disposition, UltraCompletePublicationPending
        from .ultra_complete_abort import settle_complete_enclosing_abort, CompleteEnclosingAbortAcknowledged
        session = self.require()
        if self.busy: raise RuntimeError("Root publication cannot recursively settle its original scopes")
        if self.state is None and not self.capture_pending():
            raise RuntimeError("Root publication has no actual retained Complete candidate")
        self.busy, session._complete_resolution = True, self
        try:
            aborted = settle_complete_enclosing_abort(self.state, self.owner, self.snapshot)
            if aborted is not None:
                # SAME original Group/beforeimage is now actually restored.
                # Retire only this retained outer publication frame, never
                # emit a successful suspended/finished Root or replay learning.
                self.receipt, self.source_ack = aborted, True
                self.close_stack()
                if self.kind == "result":
                    publication = session._root_result_publication
                    if publication is None or publication.get("lifetime") is not self:
                        raise ValueError("original Root abort lost its SAME retained result publication")
                    publication["enclosingAbort"], publication["lifetime"] = aborted, None
                self.retire()
                raise CompleteEnclosingAbortAcknowledged(aborted)
            self.receipt = self.state.resolve(self.state.owner)
            require_complete_publication_disposition(self.receipt, self.owner, global_root=True, settled=False, durable=True)
            if self.receipt.outcome != "selected":
                # Child-only/OLD enclosing abort needs its original beforeimage
                # protocol; never treat it as a fresh continuation permission.
                raise UltraCompletePublicationPending(self.state, "original Root was not selected; exact enclosing abort is retained")
            self.reconcile_selected()
            self.receipt = self.state.settle(self.state.owner)
            require_complete_publication_disposition(self.receipt, self.owner, global_root=True, settled=True, durable=True)
            if self.kind == "resuspend":
                if self.publication is None or self.saved is None:
                    raise ValueError("selected Root lost its exact original derived-cursor data")
                if not self.derived_ack:
                    result = self.store._publish(self.publication.directory, self.saved)
                    if self.checkpoint is not None: self.checkpoint.derived_published(result)
                    self.derived_ack = True
                self.close_stack()
                if not self.source_ack:
                    if not self.snapshot.closed: self.snapshot.accept()
                    elif self.snapshot.state != "accepted": raise ValueError("selected Root source was not actually accepted")
                    self.source_ack = True
                if self.checkpoint is not None:
                    self.checkpoint.ready()
                    from .chat_output_custody import settle_chat_output_checkpoint
                    settle_chat_output_checkpoint(self.checkpoint.scope, self.checkpoint)
            return self.receipt
        finally:
            session._complete_resolution = None
            self.busy = False

    def close_stack(self):
        if self in _COMPLETE_STACK_ACKS: return
        self.require()
        if self in _COMPLETE_STACK_CLOSING: raise RuntimeError("original outer publication scopes cannot close recursively")
        if self in _COMPLETE_STACK_ERRORS:
            raise RuntimeError("original outer execution-publication cleanup ACK remains unqualified; its owner is retained") from _COMPLETE_STACK_ERRORS[self]
        _COMPLETE_STACK_CLOSING.add(self)
        try: self.stack.close()
        except BaseException as error:
            self.stack_failed = True  # ExitStack consumed its original frame; no generic generator replay.
            _COMPLETE_STACK_ERRORS[self] = error
            raise
        finally: _COMPLETE_STACK_CLOSING.discard(self)
        _COMPLETE_STACK_ACKS.add(self)
        self.stack_ack = True

    def retire(self):
        session = self.require()
        if self not in _COMPLETE_STACK_ACKS or self.kind == "resuspend" and not self.source_ack:
            raise RuntimeError("Root publication outer source/context has not actually retired")
        session._complete_publication_lifetimes.remove(self)
        if not session._complete_publication_lifetimes: session._settlement_required = False
        self.closed = True
        self.session = self.owner = self.snapshot = self.stack = self.publication = self.checkpoint = self.group = None
        self.store = self.saved = self.state = self.receipt = None
        self._origin = self._state_origin = None


class UltraInheritedExecutionSession:
    def __init__(self, root, entry):
        settle_native_inherited_session(root)
        if root.__dict__.get("_connected_execution_active") is not None:
            raise RuntimeError("another inherited native writer already owns this root")
        self.root, self.entry = root, entry
        self._execution_id, self._lifetime_thread = entry["id"], threading.get_ident()
        self._opening, self._call_depth, self._closing, self._settlement_required = True, 0, False, False
        self.root_turn_id, self.original_turn_id = entry["rootTurnId"], entry["originalTurnId"]
        self.closed, self.reader, self.payload, self.source_authority = False, None, None, None
        self.source_snapshot, self._committed, self._finalizing = None, False, False
        self.owner = None
        self._retired_custodies = []
        self._finish_key, self._inward_receipts = object(), {}
        self._effect_phase, self._effect_releasing = False, False
        self._effect_suspension_masks = 0
        self._effect_release_key, self._effect_manifest = object(), None
        self._retained_finalization_cursor = None
        self._effect_events, self._effect_leases = {}, []
        self._effect_sequences, self._stream_sequence_floor = {}, 0
        # Strong invocation-owned media custody exists before any selected
        # producer/admission callback. These are not serialized permissions.
        self._imagination_selection = self._imagination_commit_scope = None
        self._imagination_choices, self._imagination_intents = {}, {}
        self._imagination_choice_custody = []
        self._imagination_restore_custody = []
        self._imagination_artifact_restore_custody = []
        self._imagination_rebind_key, self._imagination_rebind_scope = object(), None
        self._imagination_checkpoint_jobs = {}
        self._imagination_artifact_authorities, self._imagination_source_jobs = {}, {}
        self._imagination_publications = []
        self._root_result_handoff = None
        self._root_result_publication = None
        self._complete_publication_lifetimes = []
        self._complete_resolution = None
        self._deferred_cue_preparations = []
        self.source_actions, self.new_actions, self.aliases = {}, set(), {}
        self.observation_authority = self
        self.source = actual_inherited_source(root, entry)
        self.brain = self.source.brain
        if self.brain.__dict__.get("_ultra_inherited_execution_session") is not None:
            raise RuntimeError("the exact private native source already belongs to another invocation")
        root._connected_execution_active = entry["id"]
        root.__dict__[_RETAINED_SESSION] = self
        # The actual opening session is already the source's lifetime owner;
        # a finished-frontier Store bind must not invent a standalone owner.
        self.brain.__dict__["_ultra_inherited_execution_session"] = self
        try:
            with matched_inherited_cursor(root, entry) as (binding, store, checkpoint):
                self.owner = binding.retain_adoption_baseline()
                self.manifest, self.payload, self.reader = store.restore(self.brain, checkpoint,
                    _ultra_inherited_binding=binding)
                self.source_authority = binding.retain_observation_authority()
            self.worker_state = copy.deepcopy(self.manifest["worker"])
            self.prior_action_ids = {str(action.get("actionId", action.get("id", ""))) for action in self.manifest["worker"]["actions"]}
            proof = entry.get("ultraNativeResume")
            if proof is not None:
                self.aliases = {row["sourceActionId"]: copy.deepcopy(row) for row in proof.get("actionAliases", [])}
                if proof["version"] >= 3:
                    self._effect_sequences = {row["sourceActionId"]: row["streamSequence"] for row in proof["effectOutbox"]}
                    self._stream_sequence_floor = proof["streamSequenceFloor"]
            actions = self._ledger_actions()
            for source_id, alias in self.aliases.items():
                if source_id not in actions:
                    raise ValueError("native inherited effect alias lost its actual decoded source ledger action")
                self.source_actions[alias["rootActionId"]] = copy.deepcopy(actions[source_id])
            self.source_snapshot = UltraConnectedSourceSnapshot.capture(root)
            self.brain.__dict__["_ultra_inherited_execution_session"] = self
            self._opening = False
            if proof is not None and proof["version"] >= 4:
                from .ultra_inherited_imagination_restore import restore_inherited_imagination
                restore_inherited_imagination(self)
            self._restore_effect_outbox()
        except BaseException as operation:
            self._opening = False
            self._retain_refused_owner(operation)
            try: self.close()
            except BaseException as cleanup: raise cleanup from operation
            raise

    def _retain_refused_owner(self, operation):
        from .ultra_private_parent import UltraPrivateParentSource
        retained = getattr(operation, "retirement_owner", None)
        if self.source_snapshot is None and type(retained) is UltraConnectedSourceSnapshot:
            self.source_snapshot = retained
        elif type(retained) is UltraInheritedAdoptionBaseline:
            if self.owner is None: self.owner = retained
            elif retained is not self.owner: self._retired_custodies.append(retained)
        elif (type(retained) is UltraPrivateParentSource and retained._read_only_original and retained.brain is None
                and retained is not self.source):
            self._retired_custodies.append(retained)

    def _ledger_actions(self):
        from .chat_finalization import completed_action_records
        completed = completed_action_records(self.payload)
        if completed is not None: return completed
        continuation = self.payload["continuation"]
        ledger = continuation.get("ledger")
        if type(ledger) is dict and type(ledger.get("actions")) is dict:
            return {row["actionId"]: row for row in ledger["actions"].values()}
        # Best Pick serializes the same closed ledgers inside its branch
        # state. Only real decoded ledger records are collected, not strings
        # from user arguments or inferred new actions.
        found = {}
        def visit(value):
            if type(value) is dict:
                if value.get("turnId") == self.original_turn_id and type(value.get("actions")) is dict:
                    for action in value["actions"].values():
                        if type(action) is dict and type(action.get("actionId")) is str:
                            previous = found.setdefault(action["actionId"], action)
                            if previous != action: raise ValueError("one decoded inherited action has conflicting ledger routes")
                for key, child in value.items():
                    if key != "arguments": visit(child)
            elif type(value) in (list, tuple):
                for child in value: visit(child)
        visit(continuation)
        return found

    def _require(self):
        if self._complete_resolution is not None:
            if type(self._complete_resolution) is not _RootPublicationLifetime:
                raise ValueError("native session has no actual original Complete resolution owner")
            self._complete_resolution.require_resolution(self)
        if (self.closed or self._opening or self._closing or self._settlement_required and self._complete_resolution is None
                or self.root.__dict__.get("_connected_execution_active") != self.entry["id"]
                or self.root.__dict__.get(_RETAINED_SESSION) is not self
                or self.brain.__dict__.get("_ultra_inherited_execution_session") is not self
                or actual_inherited_source(self.root, self.entry) is not self.source):
            raise RuntimeError("native inherited session lost its actual root/source invocation custody")

    @contextmanager
    def invocation(self):
        """Fence cleanup over the real worker call, not over generator waits."""
        self._require()
        if (self._opening or self._closing or self._call_depth or self._settlement_required
                or self._lifetime_thread != threading.get_ident()):
            raise RuntimeError("native inherited invocation is active, foreign or awaiting exact settlement")
        self._call_depth = 1
        try: yield self
        finally: self._call_depth = 0

    def action_id(self, identifier):
        if self.closed: raise RuntimeError("native inherited effect identity belongs to a closed invocation")
        alias = self.aliases.get(identifier)
        return alias["rootActionId"] if alias is not None else inherited_action_id(self.root.brain_id, self.entry["id"], identifier)

    def selected_imagination_producer(self, ledger, emit):
        """Original selected activity/Ponder only; private branches never call."""
        from .ultra_inherited_imagination import selected_inherited_imagination
        return selected_inherited_imagination(self, ledger, emit)

    def prepare_imagination_intent(self, action):
        """Prepare source+root intent only, with NO media/delivery grant."""
        from .ultra_inherited_imagination import prepare_inherited_imagination_intent
        return prepare_inherited_imagination_intent(self, action)

    def bind_selected_imagination(self, ledger, emit, action):
        """Trusted visible emission binds the original cue, not copied flags."""
        if type(action) is dict and action.get("kind") == "imagine":
            with self.selected_imagination_producer(ledger, emit) as producer:
                producer.bind_registered(action)

    def imagination_observation_registered(self, identifier, action):
        """Only a real selected source intent can own this inbox route."""
        self._require()
        participant = self._imagination_intents.get(identifier)
        if participant is None: return False
        from .ultra_inherited_imagination import require_inherited_imagination_intent
        require_inherited_imagination_intent(participant, self).require_selected(participant.action)
        from .ultra_inherited_imagination_files import digest
        if digest(action) != participant.before_action_sha:
            raise ValueError("native imagination inbox registration changed its actual source action")
        return True

    def request_imagination_checkpoint(self, job):
        """Original neural boundary accepts flags from an actual issued job."""
        from .ultra_inherited_imagination_job import require_inherited_imagination_job
        job = require_inherited_imagination_job(job)
        self._require(); job.require_control()
        if job.session is not self or job.phase != "authorized" or not job.checkpoint_requested:
            raise ValueError("imagination checkpoint request lost its actual original invocation")
        self._imagination_checkpoint_jobs[job.source_action_id] = job

    def service_imagination_checkpoints(self):
        """Run ONLY after the current speech cursor has really stopped/rebound."""
        self._require()
        for identifier, job in tuple(self._imagination_checkpoint_jobs.items()):
            if job.phase == "authorized":
                job.rebind_current(self)
                job.generate()
                # No decoder/sampler has run since this exact rebind. Reuse
                # its SAME actual cursor/context, not a stale running frontier.
                self.resuspend(self.payload["context"], self.payload["cursor"], self.payload["continuation"], self.worker_state)
            if job.phase != "artifact-committed":
                raise RuntimeError("unfinished native imagination retains its exact checkpoint/source")
            job.file_delivery()
            if job.source_rebound is None:
                self.rebind_checkpointed_effects()
                from .ultra_inherited_imagination_job import acknowledge_source_rebound
                acknowledge_source_rebound(job, self)
            job.retire_source()
            self._imagination_checkpoint_jobs.pop(identifier)
            self._imagination_source_jobs.pop(identifier, None)

    def ponder_report_id(self, identifier):
        if self.closed: raise RuntimeError("native inherited report identity belongs to a closed invocation")
        return ConnectedExecutionSession.ponder_report_id(self, identifier)
    argument_owner = ConnectedExecutionSession.argument_owner
    _outward_arguments = ConnectedExecutionSession._outward_arguments

    def _outward(self, value):
        if type(value) is list: return [self._outward(item) for item in value]
        if type(value) is not dict: return value
        # Physical dispatch authors and prediction source references are
        # provenance, not current UI routing fields. Never relabel them.
        if value.get("format") in ("omni-ultra-monotonic-tool-interval", "omni-ultra-native-action-prediction"):
            return copy.deepcopy(value)
        result = {key: (copy.deepcopy(item) if key in ("ultraTiming", "ultraPrediction") or str(value.get("toolId", "")).startswith("mcp.")
            else self._outward_arguments(item)) if key == "arguments" and type(item) is dict
            else copy.deepcopy(item) if key in ("ultraTiming", "ultraPrediction") else self._outward(item)
            for key, item in value.items()}
        for key in ("turnId", "turn_id", "sourceTurnId"):
            if result.get(key) == self.original_turn_id: result[key] = self.root_turn_id
        for key in ("brainId", "brain_id"):
            if key in result: result[key] = self.root.brain_id
        for key in ("actionId", "nativeActionId", "neuralActionId", "parentPonderActionId"):
            if type(result.get(key)) is str and (result[key] in self.aliases or result[key] not in self.prior_action_ids): result[key] = self.action_id(result[key])
        if result.get("format") == "omni-ponder-self-report-delta" and type(result.get("reportId")) is str:
            result["reportId"] = self.ponder_report_id(result["reportId"])
        if result.get("format") == "omni-ponder-self-report" and type(result.get("id")) is str:
            result["id"] = self.ponder_report_id(result["id"])
        if "kind" in result and type(result.get("id")) is str and result["id"] not in self.prior_action_ids:
            result["id"] = self.action_id(result["id"])
        return result

    def outward_event(self, kind, value):
        self._require()
        if self._effect_phase or self._effect_releasing:
            raise RuntimeError("native inherited effects cannot recursively reenter admission or publication")
        lease = None
        if ("action" in str(kind) or kind == "ponder-episode") and type(value) is dict:
            action = value.get("action", value)
            if type(action) is dict and type(action.get("actionId", action.get("id"))) is str:
                identifier = action.get("actionId", action.get("id"))
                if identifier in self.prior_action_ids: return None
                if action.get("kind") == "imagine":
                    from .ultra_inherited_imagination import require_public_inherited_imagination
                    require_public_inherited_imagination()
                    self.prepare_imagination_intent(action)
                from .chat_tool_observation import live_observation_protocol
                if kind == "action" and live_observation_protocol(action, imagination=True) is not None:
                    # Reserve duplicate protocol metadata BEFORE copying it or
                    # exposing any new host-executable event. The original
                    # action/permission route still belongs to its real ledger.
                    from .ultra_host_activity_state import _json, metadata_bound
                    _json(value)
                    self._effect_phase = True
                    try:
                        with self.source_snapshot.protocol_admission():
                            lease = self.root._ultra_native_host.resources.hooks().acquire(
                                metadata_bound(value) * 4 + 65536, "Ultra inherited exact pre-effect outbox metadata")
                            visible = self._outward(copy.deepcopy(value))
                            raw = copy.deepcopy(value)
                        previous = self._effect_events.get(identifier)
                        if previous is not None and previous != (kind, raw, visible):
                            raise ValueError("one inherited source effect acquired conflicting outgoing operands")
                    except BaseException:
                        if lease is not None:
                            self._effect_leases.append(lease)
                        raise
                    finally: self._effect_phase = False
                    self._effect_leases.append(lease)
                mapped = self.action_id(identifier)
                alias = {"sourceActionId": identifier, "rootActionId": mapped, "rootBrainId": self.root.brain_id,
                    "rootTurnId": self.root_turn_id, "rootExecutionId": self.entry["id"]}
                prior = self.aliases.setdefault(identifier, alias)
                if prior != alias: raise ValueError("an inherited source effect cannot acquire a second root author")
                self.new_actions.add(identifier)
                self.source_actions[mapped] = copy.deepcopy(action)
                if lease is not None:
                    self._effect_events[identifier] = (kind, raw, visible)
                    return visible
        return self._outward(copy.deepcopy(value))

    @property
    def effect_checkpoint_pending(self):
        return bool(self._effect_events or self._imagination_checkpoint_jobs) and not self._effect_releasing

    @property
    def effect_suspension_requested(self):
        return self.effect_checkpoint_pending and not self._effect_suspension_masks

    @contextmanager
    def finish_selected_activity_before_effect_checkpoint(self):
        """Do not truncate selected Ponder merely to persist its child tool.

        The worker still honors genuine user suspension/Stop. Only the new
        forced pre-tool boundary is delayed until the completed action pass,
        where the real callback captures its exact directive.
        """
        self._require()
        self._effect_suspension_masks += 1
        try: yield
        finally: self._effect_suspension_masks -= 1

    def effect_is_deferred(self, kind, value):
        """The worker records this real action, but cannot notify a tool yet."""
        if kind != "action" or type(value) is not dict: return False
        event = self._effect_events.get(value.get("actionId"))
        return event is not None and event[0] == kind and event[1] == value and not self._effect_releasing

    def release_effect_event(self, key, kind, value):
        """Private worker bridge after CAS; never a generic emit permission."""
        self._require()
        event = self._effect_events.get(value.get("actionId")) if type(value) is dict else None
        if (key is not self._effect_release_key or not self._effect_releasing or event is None
                or event[0] != kind or event[1] != value):
            raise ValueError("native effect publication lost its exact already-sealed local event")
        return copy.deepcopy(event[2])

    def effect_stream_sequence(self, key, kind, value):
        self._require()
        event = self._effect_events.get(value.get("actionId")) if type(value) is dict else None
        if (key is not self._effect_release_key or not self._effect_releasing or event is None
                or event[0] != kind or event[1] != value):
            raise ValueError("native issued stream position belongs to another exact effect")
        return self._effect_sequences[value["actionId"]]

    def next_stream_sequence(self, proposed):
        if type(proposed) is not int or not 0 <= proposed <= (1 << 53) - 1 or self._stream_sequence_floor >= (1 << 53) - 1:
            raise ValueError("native stream allocator needs its exact nonnegative frontier")
        return max(proposed, self._stream_sequence_floor + 1)

    def _issue_effect_sequences(self, state):
        floor = max(self._stream_sequence_floor, state["lastStreamSequence"])
        for identifier in self._effect_events:
            if identifier not in self._effect_sequences:
                floor += 1
                if floor > (1 << 53) - 1:
                    raise ValueError("native issued stream frontier exceeds its exact protocol range")
                self._effect_sequences[identifier] = floor
        self._stream_sequence_floor = floor

    def _restore_effect_outbox(self):
        """Recover only exact current-root issued tools, not historical grants."""
        if not self._effect_sequences: return
        from .ultra_host_activity_state import metadata_bound
        actions = {action["actionId"]: action for action in self.manifest["worker"]["actions"]}
        self._effect_phase = True
        try:
            with self.source_snapshot.protocol_admission():
                for identifier in self._effect_sequences:
                    alias = self.aliases[identifier]
                    if (alias["rootBrainId"], alias["rootTurnId"], alias["rootExecutionId"]) != (
                            self.root.brain_id, self.root_turn_id, self.entry["id"]):
                        continue  # exact foreign terminal evidence can enter; no new permission is inferred.
                    event = {"actionId": identifier, "action": actions[identifier]}
                    lease = self.root._ultra_native_host.resources.hooks().acquire(
                        metadata_bound(event) * 4 + 65536, "Ultra exact sealed inherited effect recovery")
                    self._effect_leases.append(lease)
                    self._effect_events[identifier] = ("action", copy.deepcopy(event), self._outward(copy.deepcopy(event)))
            if self._effect_events: self._effect_manifest = _digest(self.manifest)
        finally: self._effect_phase = False

    def retire_observed_effects(self, inbox):
        from .chat_tool_observation import ChatToolObservationInbox
        self._require()
        if (type(inbox) is not ChatToolObservationInbox or inbox.observation_authority is not self
                or inbox.brain_id != self.brain.brain_id or inbox.turn_id != self.original_turn_id):
            raise ValueError("native outbox acknowledgement needs its actual source-owned inbox")
        with inbox.lock:
            observed = {receipt["neuralActionId"] for receipt in inbox.receipts.values()}
            observed.update(set(inbox.expected) - inbox.awaiting)
            unresolved = set(self._effect_sequences) - observed
        foreign = unresolved - set(self._effect_events)
        if foreign:
            from .offload import NeuralStateResourcePause
            raise NeuralStateResourcePause("historical native tool delivery needs original main-issued effect custody or its exact terminal receipt",
                {"paused": True, "recoverable": True, "historicalNativeEffectsRequireReconciliation": True})
        for identifier in observed: self._effect_events.pop(identifier, None)
        if not self._effect_events:
            self._effect_manifest = None
            self._effect_phase = True
            try:
                while self._effect_leases:
                    self._effect_leases[0].release(); self._effect_leases.pop(0)
            finally: self._effect_phase = False

    def release_checkpointed_effects(self, emit, *, best_work_action_id=None):
        self._require()
        if self._effect_phase or self._effect_releasing or self._effect_manifest is None or not self._effect_events:
            raise RuntimeError("native effect release requires its actual completed cursor/root checkpoint")
        if _digest(self.manifest) != self._effect_manifest:
            raise ValueError("native effect release differs from the exact same-owner rebound cursor")
        if not set(self._effect_events) <= set(self._effect_sequences):
            raise ValueError("native effect release lacks its exact preissued stream positions")
        if not callable(emit): raise TypeError("native effect release requires its worker publication callback")
        if best_work_action_id is not None:
            from .best_work_boundary import pending_best_work_deferred_action
            if (best_work_action_id not in self._effect_events
                    or pending_best_work_deferred_action(self.manifest["worker"]) != best_work_action_id):
                raise ValueError("native Best Work release does not own the original sealed Spawn")
        self._effect_releasing = True
        try:
            for identifier, (kind, raw, _visible) in tuple(self._effect_events.items()):
                if best_work_action_id is not None and identifier != best_work_action_id:
                    continue
                if (best_work_action_id is None and type(raw.get("action")) is dict
                        and raw["action"].get("bestWorkDeferredResult") is True):
                    continue  # An ordinary outbox replay is not authority for a deferred Spawn.
                if type(raw.get("action")) is dict and raw["action"].get("kind") == "imagine":
                    from .ultra_inherited_imagination import require_public_inherited_imagination
                    require_public_inherited_imagination()
                emit(kind, raw, self._effect_release_key)
                self._effect_events.pop(identifier)
        finally: self._effect_releasing = False
        if self._effect_events: return  # Other preissued effects keep their original outbox and admission lease.
        self._effect_manifest = None
        self._effect_phase = True
        try:
            while self._effect_leases:
                self._effect_leases[0].release()
                self._effect_leases.pop(0)
        finally: self._effect_phase = False

    def rebind_checkpointed_effects(self):
        """Continue the same request from its newly committed native frontier."""
        self._require()
        if not self._committed or self._effect_manifest is None or not (self._effect_events or self._imagination_checkpoint_jobs):
            raise RuntimeError("native effect continuation must follow its actual global cursor CAS")
        if self.source_snapshot is None or not self.source_snapshot.closed:
            raise RuntimeError("native effect continuation still owns unsettled prior-source cleanup")
        if self._imagination_choice_custody or self._imagination_restore_custody:
            from .ultra_inherited_imagination import retire_inherited_imagination
            self._imagination_rebind_scope = self._imagination_rebind_key
            try: retire_inherited_imagination(self, _rebind_key=self._imagination_rebind_key)
            finally: self._imagination_rebind_scope = None
        self._dispose_sources()
        if self.source_authority is not None:
            self.source_authority.close(); self.source_authority = None
        self.payload, self.reader, self.source_snapshot = None, None, None
        try:
            with matched_inherited_cursor(self.root, self.entry) as (binding, store, checkpoint):
                self.manifest, self.payload, self.reader = store.restore(self.brain, checkpoint,
                    _ultra_inherited_binding=binding)
                self.source_authority = binding.retain_observation_authority()
            self.worker_state = copy.deepcopy(self.manifest["worker"])
            self.prior_action_ids = {str(action.get("actionId", action.get("id", ""))) for action in self.worker_state["actions"]}
            self.source_snapshot = UltraConnectedSourceSnapshot.capture(self.root)
            if self.entry.get("ultraNativeResume", {}).get("version", 0) >= 4:
                from .ultra_inherited_imagination_restore import restore_inherited_imagination
                restore_inherited_imagination(self)
        except BaseException as error:
            self._retain_refused_owner(error)
            self._committed = False
            raise
        self._committed = False

    def inward_observation(self, value):
        self._require()
        from .chat_tool_observation import FIELDS, FORMAT, _tool, live_observation_protocol
        from .ultra_inherited_tool_timing import observation_identity
        from .ultra_tool_timing import validate_tool_timing
        if (type(value) is not dict or set(value) not in (FIELDS, FIELDS | {"ultraTiming"})
                or value.get("brainId") != self.root.brain_id or value.get("turnId") != self.root_turn_id
                or value.get("format") != FORMAT or observation_identity(value) != value.get("observationId")):
            raise ValueError("inherited observation is not its exact current root delivery receipt")
        source = self.source_actions.get(value["neuralActionId"])
        if source is None or live_observation_protocol(source, imagination=True) != (_tool(value["toolId"]), value["action"]):
            raise ValueError("inherited observation has no actually emitted native source action route")
        if source.get("kind") == "imagine":
            from .ultra_inherited_imagination_job import require_imagination_terminal_route
            require_imagination_terminal_route(self, source["actionId"], value)
        alias = self.aliases[source["actionId"]]
        if "ultraTiming" in value:
            validate_tool_timing(value["ultraTiming"], brain_id=alias["rootBrainId"], execution_id=value["executionId"])
        inward = {**copy.deepcopy(value), "brainId": self.entry["parentId"], "turnId": self.original_turn_id,
            "neuralActionId": source["actionId"]}
        inward["observationId"] = observation_identity(inward)
        closed = {key: part for key, part in inward.items() if key != "payloadJson"}
        previous = self._inward_receipts.setdefault(inward["observationId"], closed)
        if previous != closed: raise ValueError("inherited observation ID acquired conflicting source evidence")
        return inward

    def require_observation_authority(self, observation, *, brain_id, turn_id, brain=None):
        self._require()
        if (brain_id != self.entry["parentId"] or turn_id != self.original_turn_id
                or brain is not None and brain is not self.brain):
            raise ValueError("inherited observation authority belongs to another actual source turn")
        closed = {key: part for key, part in observation.items() if key != "payloadJson"}
        if self._inward_receipts.get(observation.get("observationId")) != closed:
            return self.source_authority.require_observation_authority(observation, brain_id=brain_id, turn_id=turn_id, brain=brain)
        alias = self.aliases.get(observation.get("neuralActionId"))
        timing = observation.get("ultraTiming")
        if alias is None or type(timing) is not dict or timing.get("brainId") != alias["rootBrainId"]:
            raise ValueError("new inherited timing no longer owns its exact root effect author")
        return timing["brainId"], observation["executionId"]

    def require_finish(self, brain, key):
        self._require()
        if brain is not self.brain or key is not self._finish_key or not self._finalizing:
            raise RuntimeError("native inherited finalization requires its exact local source call")
        return self.source_snapshot.participant(brain)

    def _dispose_sources(self):
        for lifetime in self._complete_publication_lifetimes:
            if lifetime.state is not None and not lifetime.state.settled:
                from .ultra_complete_commit import UltraCompletePublicationPending
                raise UltraCompletePublicationPending(lifetime.state, "original outer source must survive unresolved Root publication")
        if self.reader is not None: self.reader.close(); self.reader = None
        if self.payload is not None:
            journal = self.payload["context"].get("before_parameters")
            if journal is not None: journal.close()
            record = self.payload["context"].get("ultra_working_source")
            accepted = self.brain.__dict__.get("_ultra_working_continuation")
            if accepted is not None and record is not None:
                for request in tuple(accepted._requests):
                    if not request._closed and request.namespace == record["namespace"]: request.close()

    def _path_owners(self):
        from .ultra_complete_state import owned_complete_state
        result, current = [], self.root
        for region in self.entry["regionPath"]:
            host = current._ultra_native_host
            child = next(source.brain for source in host._parent_shells if source.region_id == region)
            result.append((region, owned_complete_state(child)))
            current = child
        return tuple(result)

    def _settle_complete_publications(self):
        """Only original fixed Complete/data/cleanup suffixes, never Save."""
        for lifetime in tuple(self._complete_publication_lifetimes):
            if type(lifetime) is not _RootPublicationLifetime or lifetime.session is not self:
                raise ValueError("native session holds an unknown outer Complete publication")
            lifetime.settle()
            if lifetime.kind == "resuspend": lifetime.retire()

    def resuspend(self, context, cursor, continuation, worker_state):
        self._require()
        from .chat_output_custody import require_no_pending_chat_output_checkpoint
        require_no_pending_chat_output_checkpoint(self.brain)
        from .ultra_execution_checkpoint import pending_ultra_execution
        from .ultra_complete_state import owned_complete_state
        from .ultra_complete_group import UltraCompleteStateGroup
        state = copy.deepcopy(worker_state)
        if state.get("brainId") != self.brain.brain_id or state.get("turnId") != self.original_turn_id:
            raise ValueError("native inherited resuspension must retain its original source protocol IDs")
        self._issue_effect_sequences(state)
        self.source_snapshot.prepare_publication()
        store = ExecutionCheckpointStore(self.brain.engine_path, self.brain.brain_id, policy=self.root.resource_policy)
        root_owner, path = owned_complete_state(self.root), self._path_owners()
        lifetime = _RootPublicationLifetime(_COMPLETE_KEY, self, root_owner, kind="resuspend", store=store)
        saved = None
        checkpoint = None
        try:
            publication = lifetime.stack.enter_context(pending_ultra_execution(store, self.brain, context, cursor,
                phase=continuation["phase"], worker_state=state, journal=context["before_parameters"], continuation=continuation))
            lifetime.publication = publication
            from .chat_finalization_checkpoint import prepare_finalization_checkpoint
            checkpoint = prepare_finalization_checkpoint(publication, root_owner, session=self)
            lifetime.checkpoint = checkpoint
            lifetime.group = UltraCompleteStateGroup(root_owner.all_owners())
            from .ultra_complete_abort import bind_complete_enclosing_scopes
            bind_complete_enclosing_scopes(lifetime.group, lifetime)
            with lifetime.group as group:
                saved = self._stage_resuspension(group, root_owner, path, publication, state, checkpoint, _lifetime=lifetime)
                lifetime.bind_state(group.publication_state(root_owner))
            lifetime.settle()
            lifetime.retire()
        except BaseException as error:
            if not lifetime.closed and lifetime.capture_pending():
                error.retirement_owner = self
                raise
            if not lifetime.closed and lifetime.state is not None:
                # A selected component/outer cleanup fault still retains its
                # SAME source/context even if its owner routing slot cleared.
                self._settlement_required = True
                error.retirement_owner = self
                raise
            if not lifetime.closed:
                try: lifetime.close_stack()
                except BaseException as cleanup:
                    self._settlement_required = True
                    cleanup.retirement_owner = self
                    raise cleanup from error
                lifetime.source_ack = True  # No Root candidate exists; normal enclosing recovery still owns Source.
                lifetime.retire()
            if checkpoint is not None and checkpoint.actual_commit_known:
                error.retirement_owner, error.checkpoint_committed = checkpoint, True
                self._settlement_required = True
            elif checkpoint is not None and checkpoint._state == "prepared":
                checkpoint.abandon_prepared()
            raise
        if self._effect_events or self._imagination_checkpoint_jobs: self._effect_manifest = _digest(saved)
        return {"brainId": self.root.brain_id, "turnId": self.root_turn_id, "executionId": self.entry["id"],
            "suspended": True, "turnCommitted": False, "publishedText": saved["presentation"]["publishedText"],
            "resume": {**saved["frontier"], "turnId": self.root_turn_id}, "inheritedNative": True}

    def _stage_resuspension(self, group, root_owner, path, publication, state, checkpoint, *, _lifetime=None):
        from .ultra_connected_complete_header import component_engine_path
        for _region, owner in reversed(path):
            if owner not in group.records: group.stage(owner)
        imagination = tuple(value for value in self._imagination_intents.values()
            if value.phase != "intent-committed" or value._artifact_job is not None
                and value._artifact_job.phase == "artifact-prepared")
        for participant in imagination:
            from .ultra_inherited_imagination import require_inherited_imagination_intent
            require_inherited_imagination_intent(participant, self).stage_child(group, path[-1][1], root_owner)
        saved = publication.record
        if saved is None: raise RuntimeError("native inherited child produced no actual co-saved capsule")
        if _lifetime is not None:
            if (type(_lifetime) is not _RootPublicationLifetime or _lifetime.session is not self
                    or _lifetime.group is not group or _lifetime.publication is not publication):
                raise ValueError("native resuspension changed its actual original outer publication owner")
            _lifetime.saved = saved
        relative = Path("engine")
        for region, owner in path:
            relative /= component_engine_path(region, "current", group.records[owner]["parent"]["pointer"]["generation"])
        child = group.records[path[-1][1]]
        inbox = state.get("inbox")
        observed = set() if inbox is None else ({row["neuralActionId"] for row in inbox["receipts"].values()}
            | (set(inbox["expected"]) - set(inbox["awaiting"])))
        proof = {"format": "omni-ultra-connected-resume-source", "version": 3,
            "currentParent": copy.deepcopy(child["parent"]), "currentMetadataSha256": file_digest(path[-1][1].brain.engine_path / "brain.json"),
            "bindingId": saved["bindingId"], "actionAliases": list(copy.deepcopy(self.aliases).values()),
            "streamSequenceFloor": self._stream_sequence_floor,
            "effectOutbox": [{"sourceActionId": identifier, "streamSequence": sequence}
                for identifier, sequence in sorted(self._effect_sequences.items(), key=lambda row: row[1])
                if identifier not in observed]}
        extended_routes = any(action.get("bestWorkInlineResult") is True or action.get("bestWorkDeferredResult") is True
            for action in state["actions"] if action.get("actionId") in self.aliases)
        if self._imagination_choice_custody or self._imagination_intents or extended_routes:
            from .ultra_inherited_imagination import imagination_source_pointers
            choices, intents = imagination_source_pointers(self)
            proof.update(version=4, imaginationChoices=choices, imaginationIntents=intents)
        from .ultra_connected_execution_files import validate_alias_receipts
        validate_alias_receipts(proof, saved, {"worker": {"actions": [
            {"actionId": identifier} for identifier in self.source_authority.original_action_ids]}}, executing=True)
        self.entry.update(status="suspended", resumeEnginePath=relative.as_posix(), resumeCheckpointId=saved["checkpointId"],
            resumeManifestSha256=_digest(saved), minimumContextTokens=saved["minimumContextTokens"],
            publishedText=saved["presentation"]["publishedText"],
            ultraNativeResume=proof)
        from .ultra_inherited_imagination_publication import prepare_imagination_publication
        from .root_metadata_publication import observe_root_metadata_publication
        handoff = prepare_imagination_publication(self, group, root_owner, imagination) if imagination else None
        def committed():
            self._committed = True
            publication._global_committed = True
            # Only the actual root-CAS callback provides this lexical receipt
            # slot. A saved intent, boolean or JSON field never grants effect
            # permission, even after this real child+root publication.
            self._imagination_commit_scope = (group, root_owner)
            try:
                if handoff is not None: handoff.mark_known()
            finally: self._imagination_commit_scope = None
            if checkpoint is not None: checkpoint.committed(root_owner, group=group)
        if handoff is None:
            group.stage(root_owner, commit_callback=committed)
        else:
            with observe_root_metadata_publication(self.root, handoff.commit, publisher_owner=root_owner) as observation:
                handoff.observation = observation
                group.stage(root_owner, commit_callback=committed)
        return saved

    _adopt_completion = ConnectedExecutionSession._adopt_completion

    def _adopt_native_completion_replay(self, offset):
        """Read the live same-owner reply delta, including committed WAL rows.

        This is inside the real all-source finalization writer, before its
        global CAS; an old committed source binding cannot describe the new
        rows. Only this exact session's prepaid participant grants that live
        boundary. The SQLite marker still precedes every quota callback.
        """
        from .ultra_connected_runtime import _adopt_held_replay
        from .ultra_sqlite_state import sqlite_source_boundary
        self._require()
        if not self._finalizing:
            raise RuntimeError("native reply replay is outside its actual finalization writer")
        self.source_snapshot.participant(self.brain).require(self.brain)
        with sqlite_source_boundary(self.brain.replay, "replay",
                resources=self.root._ultra_native_host.resources.hooks()) as boundary:
            expected = {"count": boundary.count, "highWaterId": boundary.high_water,
                "allocationSequence": boundary.sequence, "rowSha256": boundary.before[3]}
            return _adopt_held_replay(self.root, boundary, expected, "execution-" + self.entry["id"], offset,
                self.brain.config.idea_dim, resources=self.root._ultra_native_host.resources.hooks(),
                after_sequence=self.owner.before_replay_sequence)

    def finish(self, context, *, stream_callback=None, cancel_check=None,
            _chat_finalization_cursor=None, _chat_finalization_published_tokens=0):
        from .chat_finalization import NativeChatFinalizationCursor, capture_chat_finalization_cursor
        from .chat_output_custody import chat_output_materialization, chat_output_finalization_origin
        self._require()
        cursor = (_chat_finalization_cursor if _chat_finalization_cursor is not None else
            capture_chat_finalization_cursor(self.brain, context,
                published_tokens=_chat_finalization_published_tokens, inherited_session=self))
        if type(cursor) is not NativeChatFinalizationCursor or cursor.inherited_session is not self:
            raise ValueError("native root finalization changed its exact original cursor/source")
        cursor.require(self.brain, context)
        self._retained_finalization_cursor = cursor
        with chat_output_materialization(self.brain, context, inherited_finish=self, finalization_cursor=cursor) as permit:
            from .root_result_handoff import prepare_root_result_handoff
            handoff = prepare_root_result_handoff(self, cursor, permit)
            if handoff.result is None:
                from .ultra_inherited_imagination_deferred import prepare_deferred_cue
                for job in tuple(self._imagination_source_jobs.values()):
                    if not job.started and job.phase in ("reserved", "authorized"):
                        cue = prepare_deferred_cue(job)
                        if not any(value is cue for value in self._deferred_cue_preparations):
                            self._deferred_cue_preparations.append(cue)
            result = (handoff.finish() if handoff.result is not None else
                self._finish_admitted(context, stream_callback=stream_callback, cancel_check=cancel_check,
                    _chat_finalization_cursor=cursor, _root_handoff=handoff))
            if handoff.acknowledged:
                pass  # SAME actual permit/cursor were acknowledged by this exact suffix.
            elif result.get("turnCommitted") is True:
                permit.materialized(result)
                cursor.materialized(result)
            else:
                permit.uncommitted_yield(result)
                cursor.uncommitted_yield(result)
        self._retained_finalization_cursor = None
        if chat_output_finalization_origin(self.brain) is None: cursor.close()
        return result

    def _finish_admitted(self, context, *, stream_callback=None, cancel_check=None, _chat_finalization_cursor, _root_handoff):
        self._require()
        if any(type(action) is dict and action.get("kind") == "imagine"
                and action.get("actionId") not in self.prior_action_ids for action in context.get("proposed_actions", ())):
            from .ultra_inherited_imagination import require_public_inherited_imagination
            require_public_inherited_imagination()
        from .brain import AdaptiveBrain
        from .ultra_complete_state import owned_complete_state
        from .ultra_working_continuation import working_owner
        root, source = self.root, self.source_snapshot
        self._working_publication = _WorkingPublication(source, root)
        self._finalization_transaction = source
        self._root_checksum_before_finalization = root.parameter_checksum()
        owner = working_owner(root, create=False)
        if owner is None:
            raise ValueError("native inherited finalization requires the real accepted stream established by connected runtime adoption")
        before_pairs = owner.recent_pairs(root.recent_token_context, root.recent_token_activity)
        before_groups = copy.deepcopy(root.current_context.get("connectedTokenOwners", []))
        self._finalizing = True
        try:
            with source.mutation():
                participant = source.participant(self.brain)
                result = AdaptiveBrain._finish_chat_continuation(self.brain, context, stream_callback=stream_callback,
                    cancel_check=cancel_check, _ultra_source_participant=participant, _ultra_inherited_finish=self._finish_key,
                    _chat_finalization_cursor=_chat_finalization_cursor)
                if not result.get("turnCommitted"): return self._outward(result)
                result = self._adopt_completion(result)
                self._join_accepted_working(owner, before_pairs, before_groups)
                _root_handoff.bind_result(result)  # Held original graph BEFORE FIRST Root FS write.
            return _root_handoff.finish()
        finally: self._finalizing = False

    def _continue_root_result_handoff(self, handoff):
        """Only the original Root DATA publication/observer/settlement suffix."""
        from .root_result_handoff import UltraRootResultHandoff
        from .persistence import atomic_write_json
        from .root_metadata_publication import observe_root_metadata_publication
        from .ultra_complete_state import owned_complete_state
        if type(handoff) is not UltraRootResultHandoff or self._root_result_handoff is not handoff:
            raise TypeError("native Root publication has another actual result handoff")
        if self._complete_publication_lifetimes:
            self._settle_complete_publications()
        result = handoff.result
        source = self.source_snapshot
        if result is None or source is None: raise RuntimeError("native Root publication lost its actual result/source")
        state = self._root_result_publication
        if state is not None and state.get("enclosingAbort") is not None:
            from .ultra_complete_abort import require_complete_enclosing_abort, CompleteEnclosingAbortAcknowledged
            require_complete_enclosing_abort(state["enclosingAbort"], owned_complete_state(self.root), source)
            raise CompleteEnclosingAbortAcknowledged(state["enclosingAbort"])
        if state is None:
            state = {"pathWritten": False, "saveAttempted": False, "observer": None, "parent": None,
                "rootKnown": False, "sourceAccepted": False, "result": result,
                "cues": tuple(self._deferred_cue_preparations), "metadataAdded": False}
            self._root_result_publication = state
        elif state["result"] is not result: raise ValueError("native Root suffix replaced its original result")
        if not state["pathWritten"]:
            path = self.root.engine_path / "connected-executions" / self.entry["id"] / "result.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            self.root.resource_policy.require_disk(len(canonical(result)) * 2 + 65536, "native inherited completion receipt")
            atomic_write_json(path, result)
            self.entry.update(status="complete", completion={"resultPath": path.relative_to(self.root.storage_path).as_posix(),
                "sha256": file_digest(path), "turnId": self.root_turn_id})
            state["pathWritten"] = True
        observer = state["observer"]
        if observer is not None and observer.resolve_fate() in ("old", "not-attempted"):
            handoff.retire_unselected_publication(observer)
            state["observer"] = observer = None
        if observer is None:
            checkpoint = owned_complete_state(self.root)
            from .ultra_complete_group import UltraCompleteStateGroup
            lifetime = _RootPublicationLifetime(_COMPLETE_KEY, self, checkpoint, kind="result")
            state["lifetime"] = lifetime
            def acknowledge(proof):
                proof.require(self.root.engine_path)
                if not state["rootKnown"]:
                    from .offload import NeuralStateResourcePause
                    error = NeuralStateResourcePause("Root file selected; native Complete acknowledgement remains unresolved",
                        {"paused": True, "recoverable": True, "rootFileSelected": True, "completeAcknowledgementUnresolved": True})
                    error.retirement_owner = handoff
                    raise error
                proof.require_original_parent(state["parent"])
                for cue in state["cues"]: cue.activate(proof)
            def committed():
                self._committed, state["rootKnown"] = True, True
                state["parent"] = self.root.__dict__.get("ultra_state_manifest")
            self._dispose_sources()
            if source.state == "retained": source.prepare_publication()
            elif source.state != "publishing": raise RuntimeError("Root result suffix lost its actual retained publication source")
            with observe_root_metadata_publication(self.root, acknowledge, publisher_owner=checkpoint) as observer:
                state["observer"] = observer
                handoff.bind_publication(observer)
                state["saveAttempted"] = True
                lifetime.group = UltraCompleteStateGroup(checkpoint.all_owners())
                from .ultra_complete_abort import bind_complete_enclosing_scopes
                bind_complete_enclosing_scopes(lifetime.group, lifetime)
                try:
                    with lifetime.group as group:
                        group.stage(checkpoint, commit_callback=committed)
                        lifetime.bind_state(group.publication_state(checkpoint))
                    lifetime.settle()
                except BaseException as error:
                    from .ultra_complete_abort import CompleteEnclosingAbortAcknowledged
                    if isinstance(error, CompleteEnclosingAbortAcknowledged):
                        state["enclosingAbort"], state["lifetime"] = error.receipt, None
                        error.retirement_owner = handoff  # Existing original result custody remains, never a fake Root success.
                        raise
                    if not lifetime.closed and (lifetime.state is not None or lifetime.capture_pending()):
                        self._settlement_required = True
                    elif not lifetime.closed:
                        lifetime.retire()  # No actual Root candidate; same held result may retry its DATA suffix.
                        state["lifetime"] = None
                    error.retirement_owner = handoff
                    raise
        else:
            # An actual retained observer, not the old Save or neural callback.
            observer.retry_notification()
        if not observer.acknowledged: raise RuntimeError("native Root publisher has not acknowledged its original data consumers")
        if not state["sourceAccepted"]:
            if not source.closed: source.accept()
            elif source.state != "accepted": raise ValueError("selected Root result has no actual accepted source retirement")
            state["sourceAccepted"] = True
        lifetime = state.get("lifetime")
        if lifetime is not None:
            lifetime.retire(); state["lifetime"] = None
        if not state["metadataAdded"]:
            result["metrics"], result["runtimeCard"] = self.root.metrics(), self.root.runtime_card()
            state["metadataAdded"] = True
        return result

    def _join_accepted_working(self, owner, before_pairs, before_groups):
        from .ultra_working_continuation import working_owner
        from .ultra_native_cortical_runtime import UltraGenerationActivity, _Session, _region_address, execution_read
        source = working_owner(self.brain)
        source_pairs = source.recent_pairs(self.brain.recent_token_context, self.brain.recent_token_activity)
        pairs, offset, inserted = [], 0, False
        for row in before_groups:
            count = row["tokenCount"]
            if row["regionPath"] == self.entry["regionPath"]:
                if not inserted: pairs.extend(source_pairs); inserted = True
            else: pairs.extend(before_pairs[offset:offset + count])
            offset += count
        if not inserted: pairs.extend(source_pairs)
        if tuple(token for token, _identity in pairs) != tuple(self.root.recent_token_context):
            raise ValueError("inherited accepted working replacement differs from actual preserved numeric sources")
        spans, offset = [], 0
        for span in self.root.recent_token_activity.spans:
            count = span["tokenCount"]
            spans.append((span["afterimageId"], tuple(pairs[offset:offset + count]))); offset += count
        candidate, lease = None, None
        with execution_read(self.root.decoder, kind="inherited-working-adoption"), ExitStack() as held:
            for current in sorted((owner, source), key=id): held.enter_context(current._transition("inherited-working-source"))
            before = owner._signature(), source._signature()
            lease = owner.resources.acquire(owner._metadata_bytes(spans) + (0 if owner.activity is None else owner.activity._metadata_bytes()) * 2,
                "Ultra exact inherited accepted working publication")
            try:
                candidate = (UltraGenerationActivity(self.root.decoder, invocation_id="working:" + owner.owner_id)
                    if owner.activity is None else owner.activity.fork())
                with candidate._transition("inherited-region-adoption"):
                    if source.activity is not None:
                        for session in source.activity.sessions.values():
                            address = _region_address(self.root.decoder, session.cursor.region)
                            prior = candidate.sessions.pop(address, None)
                            if prior is not None:
                                candidate._retired.extend(((prior.cursor, None), (prior.history, None)))
                            copied = _Session(session.cursor.fork(), 0, session.exact_ids, session.observation_ids,
                                session.internal_cycle, cycle_origin=session.internal_cycle)
                            candidate.sessions[address] = copied
                            copied.history = session.history.fork(self.root.decoder)
                    candidate.source_prefix, candidate.source_namespace, candidate.pending, candidate._origin = (), None, None, None
                    candidate._cleanup(committed=False)
                if (owner._signature(), source._signature()) != before:
                    raise RuntimeError("accepted inherited source changed through its quota admission")
                previous, previous_lease = owner.activity, owner._lease
                owner.activity, owner.recent_spans, owner._lease = candidate, tuple(spans), lease
                candidate = lease = None
                owner.revision += 1
                owner._retire(previous); owner._retire(previous_lease); owner._cleanup(committed=True)
            finally:
                if candidate is not None: owner._retire(candidate)
                if lease is not None: owner._retire(lease)

    def run(self, *, stream_callback=None, cancel_check=None, steer_check=None,
            tool_observation_provider=None, chat_control_callback=None, suspension_check=None,
            suspend_callback=None, worker_state=None):
        self._require()
        def emit(kind, value):
            mapped = self.outward_event(kind, value)
            if self.effect_is_deferred(kind, value): return
            if mapped is not None and stream_callback is not None: stream_callback(kind, mapped)
        def suspension_boundary():
            # This convenience path owns no worker/Main effect-delivery
            # bridge. A selected tool still needs the genuine pre-effect
            # checkpoint; returning it from ``outward_event`` is not release.
            return self.effect_suspension_requested or bool(suspension_check is not None and suspension_check())
        def suspended(context, cursor, continuation):
            state = worker_state() if callable(worker_state) else copy.deepcopy(self.worker_state)
            if state.get("brainId") != self.brain.brain_id or state.get("turnId") != self.original_turn_id:
                raise ValueError("native inherited worker source IDs cannot be reauthored on suspension")
            receipt = self.resuspend(context, cursor, continuation, state)
            return suspend_callback(receipt) if suspend_callback is not None else receipt
        with self.invocation():
            return self.brain.resume_chat(self.payload, stream_callback=emit, cancel_check=cancel_check,
                steer_check=steer_check, tool_observation_provider=tool_observation_provider,
                chat_control_callback=chat_control_callback, suspension_check=suspension_boundary, suspend_callback=suspended)

    def stop(self):
        from .connected_execution import ConnectedExecutionQueue
        if not self._committed and not self.brain._owned_activity_clock().paused:
            raise RuntimeError("live native Stop must reach its owned token finalization or durable suspension boundary")
        root, identifier = self.root, self.entry["id"]
        self.close()
        return ConnectedExecutionQueue(root).stop(identifier)

    def close(self):
        if self.closed: return
        if self._complete_publication_lifetimes:
            # BEFORE ordinary close/finalizer checks: a true unknown Root
            # publication still owns these exact outer contexts/beforeimage.
            self._settle_complete_publications()
        checkpoint = self.__dict__.get("_finalization_checkpoint_receipt")
        if checkpoint is not None:
            from .chat_finalization_checkpoint import UltraFinalizationCheckpointReceipt
            if type(checkpoint) is not UltraFinalizationCheckpointReceipt or checkpoint._state != "retired":
                error = RuntimeError("the exact committed finalizer checkpoint still owns source settlement")
                error.retirement_owner = checkpoint
                raise error
            self.__dict__.pop("_finalization_checkpoint_receipt")
        from .chat_finalization import retained_session_finalizer
        if retained_session_finalizer(self) is not None:
            error = RuntimeError("the original inherited finalizer still owns this native source; finish or explicitly recover it before cleanup")
            error.retirement_owner = self
            raise error
        if (self._opening or self._call_depth or self._closing or self._effect_phase or self._effect_releasing
                or self._imagination_selection is not None or self._imagination_commit_scope is not None
                or self._imagination_rebind_scope is not None):
            raise RuntimeError("native inherited cleanup cannot recursively interrupt an active or opening invocation")
        if (self._lifetime_thread != threading.get_ident() or self.root.__dict__.get(_RETAINED_SESSION) is not self
                or self.root.__dict__.get("_connected_execution_active") != self._execution_id):
            raise RuntimeError("native inherited cleanup lost its exact retained root/thread custody")
        self._closing = True
        try:
            from .ultra_inherited_imagination_publication import settle_imagination_publications
            settle_imagination_publications(self)
            from .ultra_inherited_imagination_job import settle_imagination_source_retirements
            settle_imagination_source_retirements(self)
            self._dispose_sources()
            if self.source_snapshot is not None and not self.source_snapshot.closed:
                if self._committed: self.source_snapshot.accept()
                else: self.source_snapshot.close()
            if self.source_authority is not None: self.source_authority.close(); self.source_authority = None
            baseline = self.__dict__.get("owner")
            if baseline is not None:
                baseline.close(); self.owner = None
            while self._retired_custodies:
                self._retired_custodies[0].close(); self._retired_custodies.pop(0)
            while self._effect_leases:
                self._effect_leases[0].release()
                self._effect_leases.pop(0)
            self._effect_events.clear(); self._effect_manifest = None
            if (self._imagination_intents or self._imagination_choice_custody or self._imagination_restore_custody
                    or self._imagination_artifact_restore_custody):
                from .ultra_inherited_imagination import retire_inherited_imagination
                retire_inherited_imagination(self)
        except BaseException as error:
            self._settlement_required = True
            error.retirement_owner = self
            raise
        finally: self._closing = False
        if self.brain.__dict__.get("_ultra_inherited_execution_session") is self:
            self.brain.__dict__.pop("_ultra_inherited_execution_session")
        if self.root.__dict__.get("_connected_execution_active") == self._execution_id:
            self.root.__dict__.pop("_connected_execution_active")
        if self.root.__dict__.get(_RETAINED_SESSION) is self:
            self.root.__dict__.pop(_RETAINED_SESSION)
        self._settlement_required = False
        self.closed = True
        # Expired transport/cleanup errors may retain the session object, but
        # no longer own the real brain, its cursor tensors or source lifetime.
        self.root = self.brain = self.source = self.source_snapshot = None
        self.payload = self.manifest = self.owner = self.worker_state = None
        self.source_actions.clear(); self.aliases.clear(); self.new_actions.clear()
        self._inward_receipts.clear()
        self._imagination_artifact_authorities.clear()

    retry_cleanup = close

    def __enter__(self): return self
    def __exit__(self, *_error):
        checkpoint = self.__dict__.get("_finalization_checkpoint_receipt")
        if checkpoint is not None:
            from .chat_finalization_checkpoint import UltraFinalizationCheckpointReceipt
            if type(checkpoint) is not UltraFinalizationCheckpointReceipt:
                raise ValueError("inherited checkpoint cleanup has an unknown retained owner")
            if checkpoint._state != "retired":
                # A close may already have disposed the cursor before a
                # later reader/journal release failed. Preserve the original
                # post-CAS error and receipt, not a second cursor validation.
                return
        from .chat_finalization import retained_session_finalizer
        if retained_session_finalizer(self) is None: self.close()


def stage_native_inherited_observations(root, execution_id, observations):
    """Co-save late inbox evidence; never generate, learn or execute a tool."""
    from .chat_tool_observation import ChatToolObservationInbox
    from .offload import NeuralStateResourcePause
    settle_native_inherited_session(root)
    if type(observations) is not list:
        raise ValueError("native late inherited evidence needs its exact receipt list")
    entries = validated_connected_executions(root.connected_executions)["entries"]
    selected = next((entry for entry in entries if entry["id"] == execution_id), None)
    if selected is None or selected["status"] not in ("queued", "suspended"):
        raise ValueError("native late inherited evidence has no pending exact root queue owner")
    # The metadata-only route may deliver an already issued effect for a later
    # queue member; it does not give that member permission to run out of order.
    entry = next(value for value in root.connected_executions["entries"] if value["id"] == execution_id)
    with UltraInheritedExecutionSession(root, entry) as session:
        state = session.worker_state
        inbox = ChatToolObservationInbox.from_suspension_state(state["inbox"], session.brain.brain_id,
            session.original_turn_id, lambda size: not root.resource_policy.status(estimated_ram_bytes=size).get("memoryPressure"),
            reserve_parse=root.resource_policy.reserve_ram, observation_authority=session)
        try:
            acknowledgements, changed = [], False
            for observation in observations:
                inward = session.inward_observation(observation)
                receipt = inbox.offer(inward)
                if not receipt.get("accepted"):
                    raise NeuralStateResourcePause("late native inherited evidence awaits its admitted inbox boundary",
                        {"paused": True, "recoverable": True, "observationId": observation.get("observationId")})
                changed |= not receipt.get("duplicate", False)
                acknowledgements.append({**receipt, "brainId": root.brain_id, "turnId": entry["rootTurnId"],
                    "observationId": observation["observationId"]})
            if not changed:
                return {"brainId": root.brain_id, "executionId": execution_id, "committed": True,
                    "duplicate": True, "observations": acknowledgements, "neuralEvidenceAdmitted": False}
            result = session.resuspend(session.payload["context"], session.payload["cursor"], session.payload["continuation"],
                {**state, "inbox": inbox.suspension_state()})
            return {**result, "committed": True, "duplicate": False, "observations": acknowledgements,
                "neuralEvidenceAdmitted": False}
        finally: inbox.close()


def stop_native_connected_execution(root, execution_id):
    """Actual loaded-root Stop under all-source rollback and global parent CAS."""
    from .connected_execution import CompletedConnectedExecution, _verify_files
    from .persistence import atomic_write_json
    from .brain import _iso_now
    from .ultra_complete_state import owned_complete_state
    settle_native_inherited_session(root)
    entry = next((value for value in root.connected_executions["entries"] if value["id"] == execution_id), None)
    if entry is None: raise ValueError("native Stop has no owned root queue entry")
    if entry["status"] in ("complete", "stopped"): return CompletedConnectedExecution(root, entry).run()
    if root.__dict__.get("_connected_execution_active") is not None:
        raise RuntimeError("live native inherited Stop must settle its actual invocation before the idle queue transition")
    actual_inherited_source(root, entry)
    engine = _inside(root.storage_path, entry["resumeEnginePath" if "resumeEnginePath" in entry else "sourceEnginePath"])
    manifest = ExecutionCheckpointStore(engine, entry["parentId"], policy=root.resource_policy).current(
        entry.get("resumeCheckpointId", entry["sourceCheckpointId"]))
    if _digest(manifest) != entry.get("resumeManifestSha256", entry["sourceManifestSha256"]):
        raise ValueError("native Stop differs from its exact committed source cursor")
    _verify_files(engine, manifest, require_supported=False)
    source, committed = UltraConnectedSourceSnapshot.capture(root), False
    try:
        with source.mutation():
            prefix = manifest["presentation"]["publishedText"]
            message = None if not prefix else {"id": _digest(["inherited-stopped-prefix-1", entry["id"]]),
                "role": "brain", "content": prefix, "created_at": _iso_now(), "turn_id": entry["rootTurnId"],
                "attention_epoch": root._attention_epoch(), "generation_end": "stopped", "inheritedNative": {
                    "executionId": execution_id, "parentId": entry["parentId"], "originalTurnId": entry["originalTurnId"]}}
            result = {"brainId": root.brain_id, "turnId": entry["rootTurnId"], "executionId": execution_id,
                "text": prefix, "message": message, "stopped": True, "turnCommitted": False, "actions": [],
                "inheritedNative": True, "inputReceiptRetained": True, "learnedRuntimeResident": True,
                "idempotentCompletion": False}
            if message is not None:
                root.conversation.append("message", (message,)); root.messages.append(message)
            path = root.engine_path / "connected-executions" / entry["id"] / "result.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            root.resource_policy.require_disk(len(canonical(result)) * 2 + 65536, "native inherited Stop receipt")
            atomic_write_json(path, result)
            entry.update(status="stopped", completion={"resultPath": path.relative_to(root.storage_path).as_posix(),
                "sha256": file_digest(path), "turnId": entry["rootTurnId"]})
        source.prepare_publication()
        def acknowledge():
            nonlocal committed
            committed = True
        owned_complete_state(root).save_checkpoint(commit_callback=acknowledge)
        source.accept()
        return result
    except BaseException:
        if committed: source.accept()
        else: source.close()
        raise


__all__ = ["UltraInheritedExecutionSession", "settle_native_inherited_session",
    "stage_native_inherited_observations", "stop_native_connected_execution"]
