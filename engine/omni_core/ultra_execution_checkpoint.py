"""Explicit Ultra3 native continuation publication, private RNG only.

The real cursor's closed execution codec carries retained cortical activity,
cache/readout pages and sampler RNG. Its descriptor is committed inside the
complete brain parent before the derived .execution active pointer advances.
Ordinary version2 continuations retain their existing protocol unchanged.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext

import hashlib
import os
from pathlib import Path
import stat
import uuid

import torch

from .execution_checkpoint import canonical
from .execution_state_codec import ExecutionStateWriter, file_digest
from .generation_cursor import NativeGenerationCursor
from .best_work_frontier import NativeSearchCursor
from .persistence import atomic_write_json
from .ultra_complete_state import component_pointer, NEURAL_COMPONENT, MEMORY_COMPONENT


VERSION = 3
PRIVATE_RNG_FORMAT = "omni-ultra-private-execution-rng"


def private_rng_marker(brain_id):
    return {"format": PRIVATE_RNG_FORMAT, "version": 1, "brainId": brain_id,
        "sampler": "typed-native-cursor", "host": "complete-native-parent"}


def require_private_rng(value, brain_id):
    if value != private_rng_marker(brain_id):
        raise ValueError("Ultra continuation lost its private sampler/host RNG owners")


def _fingerprint(value, seen=None, *, device_read=None, gpu_metadata_only=False):
    """Observe closed cursor fields, not process state or arbitrary objects."""
    from .ultra_execution_sources import fingerprint
    return fingerprint(value, device_read=device_read, gpu_metadata_only=gpu_metadata_only)


def execution_tensor_leaves(publication):
    """Original addressed sources for the complete parent's collective fence."""
    if type(publication) is not UltraExecutionPublication or not publication.active:
        raise ValueError("execution source inventory requires its actual active publication")
    from .ultra_execution_sources import tensor_leaves
    return tuple(tensor_leaves(publication._source_tree()))


class UltraExecutionPublication:
    def __init__(self, store, brain, context, cursor, *, phase, worker_state, journal, continuation):
        from .chat_finalization import NativeChatFinalizationCursor, require_finalization_checkpoint_source
        if type(cursor) not in (NativeGenerationCursor, NativeSearchCursor, NativeChatFinalizationCursor):
            raise ValueError("Ultra suspension requires its actual typed native cursor")
        if context.get("turn_id") != worker_state.get("turnId"):
            raise ValueError("Ultra suspended context lost its owned turn")
        if type(cursor) is NativeChatFinalizationCursor:
            require_finalization_checkpoint_source(cursor, brain, context, phase=phase,
                worker_state=worker_state, continuation=continuation)
        self.store, self.brain, self.context, self.cursor = store, brain, context, cursor
        self.phase, self.worker, self.journal, self.continuation = phase, worker_state, journal, continuation
        self.identifier = uuid.uuid4().hex
        store._root(create=True)
        self.directory = store.root / self.identifier
        self.directory.mkdir(mode=0o700)
        self.active, self.record = True, None
        self._source_family, self._source_writer, self._source_phase = None, None, "prepare"
        self.source = None
        try:
            records = execution_tensor_leaves(self)
            gpu = tuple((path, value) for path, value in records if value.device.type != "cpu")
            if gpu:
                from .ultra_native_brain_host import UltraNativeBrainHost
                from .ultra_app_activity import native_module_activity_scope
                from .ultra_device_tensor_state import UltraDeviceTensorFamily
                host = brain.__dict__.get("_ultra_native_host")
                if (type(host) is not UltraNativeBrainHost or host.result is None
                        or host.result.module.decoder is not brain.decoder):
                    raise ValueError("GPU continuation source needs its actual same-host native authority")
                resources = host.resources.hooks()
                with native_module_activity_scope(brain.decoder):
                    self._source_family = UltraDeviceTensorFamily(resources, gpu)
                    # Raw CPU/cold sources and GPU geometry are observed
                    # before the first quota callback. Family freezes every
                    # original GPU storage before its own first admission.
                    before = _fingerprint(self._source_tree(), gpu_metadata_only=True)
                    self._source_family.__enter__()
                    if before != _fingerprint(self._source_tree(), gpu_metadata_only=True):
                        raise ValueError("execution source changed during GPU read admission")
                    with self.read_scope(): self.source = self._source_fingerprint()
                    from .ultra_execution_tensor_writer import UltraExecutionStateWriter
                    self._source_writer = UltraExecutionStateWriter(self.directory,
                        policy=store.policy or brain.resource_policy, resources=resources, family=self._source_family)
                    self._capture_payload(self._source_writer)
            else:
                self.source = self._source_fingerprint()
                self._capture_payload(ExecutionStateWriter(self.directory, policy=store.policy or brain.resource_policy))
        except BaseException as operation:
            self._source_phase, self.active = None, False
            try: self.close_sources()
            except BaseException as cleanup:
                cleanup.operation_error = operation
                raise cleanup from operation
            raise
        finally: self._source_phase = None

    def _source_tree(self):
        return {"cursor": self.cursor,
            "context": {key: value for key, value in self.context.items() if key != "before_parameters"},
            "continuation": self.continuation}

    def _source_fingerprint(self):
        if self._source_family is not None:
            self._source_family.assert_closure(tuple((path, value) for path, value in execution_tensor_leaves(self)
                if value.device.type != "cpu"))
        return _fingerprint(self._source_tree(), device_read=self._source_family)

    def _capture_payload(self, writer):
        self.clock = self.brain._owned_activity_clock().snapshot()
        from .ultra_execution_compatibility import capture_ultra_execution_compatibility
        self.compatibility = capture_ultra_execution_compatibility(self.brain.decoder, self.brain.device)
        self.payload = writer.encode({"context": {key: value for key, value in self.context.items() if key != "before_parameters"},
            "cursor": self.cursor, "continuation": self.continuation,
            "privateRngOwner": private_rng_marker(self.brain.brain_id), "activityClock": self.clock})
        self.files = writer.files
        self._file_signature = _fingerprint(self.files)
        with self.read_scope(): self.validate()

    def read_scope(self):
        return nullcontext() if self._source_family is None else self._source_family.validation_window()

    def validation_window(self):
        return nullcontext() if self._source_family is None else self._source_family.hold_validation_window()

    def close_sources(self):
        if self._source_phase is not None or self.active:
            raise RuntimeError("execution sources retire only after their active publication/fate context")
        self._source_phase = "cleanup"
        had_device_sources = self._source_family is not None
        try:
            from .ultra_app_activity import native_module_activity_scope
            scope = nullcontext() if self._source_family is None else native_module_activity_scope(self.brain.decoder)
            with scope:
                if self._source_writer is not None:
                    self._source_writer.close(); self._source_writer = None
                if self._source_family is not None:
                    self._source_family.retry_cleanup(); self._source_family = None
            if had_device_sources:
                # Expired diagnostic receipts cannot retain the large live
                # GPU cursor/context. Their actual caller still owns these
                # objects; this does not close or alter the caller's cursor.
                self.cursor = self.context = self.continuation = None
        except BaseException as error:
            error.retirement_owner = self
            error.committed = bool(getattr(self, "_global_committed", False))
            raise
        finally: self._source_phase = None

    retry_cleanup = close_sources

    def owned_activity_ids(self):
        from .ultra_native_cortical_runtime import UltraGenerationActivity
        found, seen = set(), set()
        def visit(value):
            if id(value) in seen: return
            seen.add(id(value))
            if type(value) is UltraGenerationActivity:
                found.add(id(value)); return
            if type(value) is NativeGenerationCursor:
                if hasattr(value, "ultra_activity"): visit(value.ultra_activity)
                visit(value.metadata)
            elif type(value) is NativeSearchCursor:
                visit(value.branches)
            else:
                from .chat_finalization import NativeChatFinalizationCursor
                if type(value) is NativeChatFinalizationCursor:
                    # Generation already published its activity into the
                    # canonical accepted owner; no second sampler/activity
                    # authority is invented for the finished output frontier.
                    visit(value.metadata)
                    return
            if type(value) is dict:
                for item in value.values(): visit(item)
            elif type(value) in (list, tuple):
                for item in value: visit(item)
        visit(self.cursor)
        return found

    def validate(self):
        if not self.active or self.source != self._source_fingerprint():
            raise ValueError("Ultra continuation cursor changed before the complete parent publication")
        if self._file_signature != _fingerprint(self.files):
            raise ValueError("Ultra continuation immutable file inventory changed")
        for name, descriptor in self.files.items():
            path = self.directory / name
            handle = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
            try:
                before, digest = os.fstat(handle), hashlib.sha256()
                if not stat.S_ISREG(before.st_mode) or before.st_size != descriptor["bytes"]:
                    raise ValueError("Ultra continuation's immutable activity file changed")
                while True:
                    chunk = os.read(handle, 65536)
                    if not chunk: break
                    digest.update(chunk)
                after, current = os.fstat(handle), path.stat(follow_symlinks=False)
                signature = lambda info: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                if signature(before) != signature(after) or signature(after) != signature(current) or digest.hexdigest() != descriptor["sha256"]:
                    raise ValueError("Ultra continuation's immutable activity file changed")
            finally: os.close(handle)

    def bound_record(self, brain, binding):
        if brain is not self.brain or self.record is not None:
            raise RuntimeError("Ultra continuation publication belongs to one exact complete parent")
        with self.read_scope(): self.validate()
        component_pointer(binding["neural"], NEURAL_COMPONENT)
        component_pointer(binding["memory"], MEMORY_COMPONENT)
        from .trusted_backend_extensions import current_backend_fingerprint
        body = {"brainId": brain.brain_id, "turnId": self.context["turn_id"],
            "mutable": binding["neural"], "substrate": binding["memory"],
            "coreSha256": binding["parameterChecksum"], "attentionEpoch": brain._attention_epoch()}
        backend = current_backend_fingerprint()
        if backend is not None: body["trustedBackendExtensionsSha256"] = backend
        digest = hashlib.sha256(canonical(body)).hexdigest()
        journal = self.journal.export_resume_state(self.directory / "diagnostic", binding_id=digest)
        cursor = self.cursor
        sampled = int(cursor.generated.shape[1]) - cursor.input_length
        published = cursor.emission_start - cursor.input_length
        frontier = {"checkpointId": self.identifier, "turnId": self.context["turn_id"],
            "inputSha256": self.context["input_sha256"], "lastStreamSequence": self.worker["lastStreamSequence"],
            "sampledTokens": sampled, "publishedTokens": published,
            "phase": getattr(cursor, "frontier_kind", "native-text-token-boundary"), "exactSupportedResume": True}
        self.record = {"format": self.store.format, "version": VERSION, "ultraNative": True,
            "brainId": brain.brain_id, "checkpointId": self.identifier, "status": "suspended",
            "bindingId": digest, "binding": body, "phase": self.phase, "frontier": frontier,
            "minimumContextTokens": cursor.minimum_context_tokens(), "journal": journal,
            "files": self.files, "payload": self.payload, "worker": self.worker,
            "presentation": {"input": self.context["clean"], "publishedText": self.worker["publishedText"],
                "actions": self.worker["actions"], "inputReceipt": self.context["admitted_input"]},
            "backend": str(brain.device), "ultraRuntimeCompatibility": self.compatibility,
            "neuralState": {"format": "omni-ultra-execution-neural-binding", "version": 1,
                "neural": binding["neural"], "memory": binding["memory"], "parameterChecksum": binding["parameterChecksum"]}}
        # Immutable descriptor first; only complete brain.json authorizes it.
        manifest_sha = hashlib.sha256(canonical(self.record)).hexdigest()
        (self.store.policy or brain.resource_policy).require_disk(len(canonical(self.record)) + 65536, "Ultra exact continuation descriptor")
        atomic_write_json(self.directory / ("m-" + manifest_sha + ".json"), self.record)
        return self.record


@contextmanager
def pending_ultra_execution(store, brain, context, cursor, *, phase, worker_state, journal, continuation):
    """Hold an actual pending capsule across one component+root Group CAS.

    Install before Group entry so its genuine live activity is in the exact
    snapshot custody. A child-only CAS does not settle the root's outcome.
    The caller must acknowledge global fate before publishing convenience
    pointers; failed/uncertain immutable evidence is always preserved.
    """
    if brain.__dict__.get("_ultra_pending_execution_publication") is not None:
        raise RuntimeError("another exact Ultra continuation is being committed")
    clock = brain._owned_activity_clock()
    paused_before = clock.paused
    clock.pause()
    publication, committed = None, False
    try:
        publication = UltraExecutionPublication(store, brain, context, cursor, phase=phase,
            worker_state=worker_state, journal=journal, continuation=continuation)
        brain.__dict__["_ultra_pending_execution_publication"] = publication
        publication._global_committed = False
        yield publication
        committed = publication._global_committed
    finally:
        if publication is not None: committed = bool(publication._global_committed)
        brain.__dict__.pop("_ultra_pending_execution_publication", None)
        if publication is not None: publication.active = False
        if not committed and not paused_before: clock.resume()
        # Never recursively erase failed-attempt evidence or an uncertain
        # committed descriptor. Unreferenced immutable capsules remain inert.
        if publication is not None:
            try: publication.close_sources()
            except BaseException as error:
                # Source retirement does not change the authoritative root
                # publication's fate or authorize removal of its evidence.
                error.committed = committed
                if getattr(error, "retirement_owner", None) is None:
                    error.retirement_owner = publication
                raise


def save_ultra_execution(store, brain, context, cursor, *, phase, worker_state, journal, continuation):
    from .ultra_complete_state import owned_complete_state
    from .chat_output_custody import require_no_pending_chat_output_checkpoint
    require_no_pending_chat_output_checkpoint(brain)
    root_owner = owned_complete_state(brain)
    checkpoint = None
    try:
        with pending_ultra_execution(store, brain, context, cursor, phase=phase, worker_state=worker_state,
                journal=journal, continuation=continuation) as publication:
            from .chat_finalization_checkpoint import prepare_finalization_checkpoint
            checkpoint = prepare_finalization_checkpoint(publication, root_owner)
            publication._root_commit_owner = root_owner
            brain.save()
            if not publication._global_committed:
                raise RuntimeError("Ultra suspension has no actual authoritative complete-parent acknowledgement")
            # Derived convenience only; complete brain.json is authoritative.
            result = store._publish(publication.directory, publication.record)
            if checkpoint is not None: checkpoint.derived_published(result)
        if checkpoint is not None:
            checkpoint.ready()
            from .chat_output_custody import settle_chat_output_checkpoint
            settle_chat_output_checkpoint(checkpoint.scope, checkpoint)
        return result
    except BaseException as error:
        if checkpoint is not None:
            if checkpoint.actual_commit_known:
                error.retirement_owner, error.checkpoint_committed = checkpoint, True
            elif checkpoint._state == "prepared":
                checkpoint.abandon_prepared()
        raise


def acknowledge_complete_parent(publication, owner, *, group=None):
    """Called ONLY by the exact complete owner's post-replacement callback.

    A component save under another root's pending Group does not settle that
    root. The explicit save workflow binds one actual owner beforehand, not a
    caller-supplied `committed=True` error or a serializable permission flag.
    """
    if publication is None or getattr(publication, "_root_commit_owner", None) is None: return
    from .ultra_complete_state import UltraCompleteState
    from .ultra_connected_complete import UltraConnectedCompleteState
    from .ultra_complete_pending import pending_field, CHAT_SLOT, IDLE_SLOT
    slot = CHAT_SLOT if pending_field(publication) == "ultra_execution" else IDLE_SLOT
    if (publication._root_commit_owner is not owner
            or type(owner) not in (UltraCompleteState, UltraConnectedCompleteState) or owner.brain is not publication.brain
            or owner.brain.__dict__.get("_ultra_complete_state_owner") is not owner or not owner._committed
            or owner.brain.__dict__.get(slot) is not publication
            or publication.record is None or not publication.active):
        raise RuntimeError("Ultra root commit acknowledgement has no exact actual replacement custody")
    publication._global_committed = True
    checkpoint = publication.__dict__.get("_finalization_checkpoint")
    if checkpoint is not None:
        from .chat_finalization_checkpoint import UltraFinalizationCheckpointReceipt
        if type(checkpoint) is not UltraFinalizationCheckpointReceipt:
            raise ValueError("finalizer checkpoint acknowledgement has a foreign custody owner")
        checkpoint.committed(owner, group=group)


def validate_ultra_manifest(value):
    if (type(value) is not dict or value.get("version") != VERSION or value.get("ultraNative") is not True
            or "globalRng" in value or "neuralFiles" in value or "runtimeCompatibility" in value):
        raise ValueError("Ultra execution requires its explicit private-RNG/component-state protocol")
    state = value.get("neuralState")
    if (type(state) is not dict or set(state) != {"format", "version", "neural", "memory", "parameterChecksum"}
            or state["format"] != "omni-ultra-execution-neural-binding" or state["version"] != 1
            or state["neural"] != value["binding"].get("mutable") or state["memory"] != value["binding"].get("substrate")
            or state["parameterChecksum"] != value["binding"].get("coreSha256")):
        raise ValueError("Ultra execution lost its exact complete neural component binding")
    component_pointer(state["neural"], NEURAL_COMPONENT)
    component_pointer(state["memory"], MEMORY_COMPONENT)
    compatibility = value.get("ultraRuntimeCompatibility")
    if (type(compatibility) is not dict or set(compatibility) != {"declaration", "sha256"}
            or hashlib.sha256(canonical(compatibility["declaration"])).hexdigest() != compatibility["sha256"]):
        raise ValueError("Ultra execution implementation seal is invalid")


def require_ultra_static_compatibility(value):
    validate_ultra_manifest(value)
    from .execution_compatibility import capture_execution_compatibility
    from .ultra_execution_compatibility import ULTRA_EXECUTION_SOURCES, _digest
    declaration = value["ultraRuntimeCompatibility"]["declaration"]
    directory = Path(__file__).parent
    if (declaration.get("format") != "omni-ultra-exact-activity-runtime"
            or declaration.get("baseRuntimeSha256") != capture_execution_compatibility(value["backend"])["sha256"]
            or declaration.get("sources") != {name: _digest(directory / name) for name in ULTRA_EXECUTION_SOURCES}):
        raise ValueError("Ultra continuation source/platform/runtime changed; exact execution is not qualified")
