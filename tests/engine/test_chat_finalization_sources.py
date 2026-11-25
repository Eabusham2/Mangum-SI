"""Trusted direct/Store byte-source ownership over real tiny tensors.

No Brain/Decoder constructor, neural forward, sampler, training or Complete
publication executes. The legacy Store component has actual selected capsule
files, a current runtime seal and real parameter-journal import; its six tiny
modules are not a substitute for the separate whole-parent/CAS qualifier.
"""
from contextlib import ExitStack
import hashlib
import importlib
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from omni_core import brain as B, model as M, offload as O, shared_resource_ledger as L


PACKAGE = "omni_core"


C = importlib.import_module(PACKAGE + ".chat_finalization")
S = importlib.import_module(PACKAGE + ".chat_finalization_sources")
R = importlib.import_module(PACKAGE + ".chat_finalization_tensor_reader")
E = importlib.import_module(PACKAGE + ".execution_checkpoint")
K = importlib.import_module(PACKAGE + ".execution_state_codec")
D = importlib.import_module(PACKAGE + ".parameter_diagnostics")
P = importlib.import_module(PACKAGE + ".persistence")
A = importlib.import_module(PACKAGE + ".activity_clock")
V = importlib.import_module(PACKAGE + ".execution_compatibility")
Q = importlib.import_module(PACKAGE + ".chat_output_custody")
DEV = importlib.import_module(PACKAGE + ".device_resources")


class EntryBoundary(Exception): pass


def direct_entry():
    """The real issued wrapper, still checked against AdaptiveBrain.chat."""
    method = B.AdaptiveBrain.chat
    while Path(method.__code__.co_filename).name != "chat_finalization_sources.py":
        method = method.__wrapped__
    return method


class FinalizationSourcesCases(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, {}, clear=True))
        for owner in (B.AdaptiveBrain, M.OmniDecoder):
            self.stack.enter_context(patch.object(owner, "__init__", side_effect=AssertionError("full constructor forbidden")))
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="omni-finalization-sources-"))).resolve()
        self.reading = O.ResourceReading(32 * O.GIB, 30 * O.GIB, O.MIB, 128 * O.GIB, 100 * O.GIB)
        self.ledger = L.SharedResourceLedger(self.root / "quota.sqlite3", process_alive=lambda _pid: True)
        self.policy = O.ResourcePolicy(self.root, reading_provider=lambda: self.reading,
            hardware_tier="personal", shared_resource_owner_id="original-source",
            shared_storage_pool_bytes=8 * O.MIB, shared_ledger=self.ledger, execution_device="cpu")
        self.brain = object.__new__(B.AdaptiveBrain)
        self.brain.brain_id, self.brain.resource_policy = "original-source", self.policy
        self.brain.device, self.brain.config = torch.device("cpu"), SimpleNamespace(hardware_tier="personal", max_seq_len=16)
        self.brain.engine_path = self.root / "engine"; self.brain.engine_path.mkdir()
        self.brain.storage_path = self.root
        self.brain.completed_chat_turns = []
        self.brain._live_paging_cache_directory = self.root / "live-cache"
        self.brain.working_attention_pager = None
        self.brain.fresh_attention_boundary = None
        self.brain.activity_clock = A.ActivityClock(3., paused=True)
        for index, name in enumerate(("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities")):
            module = torch.nn.Module()
            module.register_parameter("marker", torch.nn.Parameter(torch.tensor([index / 8.])))
            setattr(self.brain, name, module)
        self.brain.decoder.last_generation_stop_reason = "token-budget"
        # These are inert component pointers, not a Complete neural/substrate
        # checkpoint claim. The selected capsule and parameter owners ARE real.
        self.brain.mutable_state_manifest = {"component": "six-real-parameter-modules", "revision": 0}
        self.brain.memory = SimpleNamespace(persistence_manifest={"component": "no-memory-operations", "revision": 0})
        self.cursors, self.readers, self.journals = [], [], []
        self.stack.callback(self.retire)

    def retire(self):
        for cursor in reversed(self.cursors): cursor.close()
        for reader in reversed(self.readers): reader.close()
        for journal in reversed(self.journals): journal.close()
        for slot in (S._DIRECT, S._RESTORE):
            owner = self.brain.__dict__.get(slot)
            if owner is not None: owner.close()

    def select_mps(self):
        # Actual allocated Torch tensors report mps:0; exact saved bytes must
        # use that original spelling rather than relabeling a saved backend.
        self.brain.device, self.policy.execution_device = torch.device("mps:0"), "mps"
        self.policy.device_resources = DEV.DeviceResourceManager({"version": 1, "allocations": [],
            "allowStorageSpill": True, "autoIncreaseStorage": False, "storageDirectories": []}, policy=self.policy)

    def context(self, *, journal=None):
        context = dict.fromkeys(C.FINAL_FIELDS)
        context.update(turn_id="original-turn", clean="tiny source", input_sha256=hashlib.sha256(b"tiny source").hexdigest(),
            generated=torch.tensor([[1, 100, 68, 69]], dtype=torch.long, device=self.brain.device),
            prompt_ids=torch.tensor([[1, 100]], dtype=torch.long, device=self.brain.device),
            proposed_actions=[], entropies=[.5, .5], generation_started_at=time.perf_counter(),
            before_parameters=object() if journal is None else journal,
            cue=torch.tensor([[.25, -.5]], device=self.brain.device))
        return context

    def enter_direct(self, callback):
        """Real chat source wrapper/body up to its first activity callback."""
        def boundary():
            callback(S.current_direct_source(self.brain))
            raise EntryBoundary()
        with patch.object(self.brain, "_activity_now", boundary), self.assertRaises(EntryBoundary):
            direct_entry()(self.brain, "tiny source")

    def direct_cursor(self):
        result = []
        def capture(owner):
            self.assertIs(type(owner), S.DirectFinalizationSourceScope)
            self.assertIs(type(owner.source_reader), R.FinalizationSourceReader)
            cursor = C.capture_chat_finalization_cursor(self.brain, self.context())
            self.cursors.append(cursor); result.append((owner, cursor))
        self.enter_direct(capture)
        return result[0]

    def saved_source(self):
        """Actual file-selected Store + exact runtime/journal, no fake permit."""
        journal = self.brain._parameter_copy(); self.journals.append(journal)
        context = self.context(journal=journal)
        worker = SimpleNamespace(worker_role="neural", brains={self.brain.brain_id: self.brain},
            _active_request_lock=threading.RLock(), _active_request=("chat", "original-request"))
        scope = Q.issue_chat_output_request(worker, self.brain, "original-request",
            turn_id=context["turn_id"], input_sha256=context["input_sha256"])
        try:
            scope.prepare_source_reader()
            cursor = C.capture_chat_finalization_cursor(self.brain, context); self.cursors.append(cursor)
            continuation = cursor.continuation()
            store = E.ExecutionCheckpointStore(self.brain.engine_path, self.brain.brain_id, policy=self.policy)
            identifier = "b" * 32
            directory = store._root(create=True) / identifier; directory.mkdir()
            writer = K.ExecutionStateWriter(directory, policy=self.policy)
            payload = writer.encode({"context": {key: value for key, value in context.items() if key != "before_parameters"},
                "cursor": cursor, "continuation": continuation, "globalRng": {},
                "activityClock": self.brain.activity_clock.snapshot()})
            binding = E.binding_for(self.brain, cursor.turn_id)
            receipt = journal.export_resume_state(directory / "diagnostic", binding_id=binding)
            manifest = {"format": store.format, "version": 2, "brainId": self.brain.brain_id,
                "checkpointId": identifier, "status": "suspended", "bindingId": binding,
                "binding": E.binding_state_for(self.brain, cursor.turn_id), "phase": C.PHASE,
                "minimumContextTokens": cursor.input_length, "files": writer.files, "payload": payload,
                "journal": receipt, "backend": str(self.brain.device),
                "runtimeCompatibility": V.capture_execution_compatibility(self.brain.device),
                "frontier": {"checkpointId": identifier, "turnId": cursor.turn_id,
                    "inputSha256": cursor.input_sha256, "lastStreamSequence": 0,
                    "sampledTokens": 2, "publishedTokens": 0, "phase": C.FRONTIER, "exactSupportedResume": True},
                "worker": {"brainId": self.brain.brain_id, "turnId": cursor.turn_id,
                    "lastStreamSequence": 0, "publishedText": "", "actions": []},
                "presentation": {"input": context["clean"], "publishedText": "", "actions": []}}
            store._publish(directory, manifest)
            # Finished cursors are executable only when the learned Root
            # selects this same source; active.json is a derived Store pointer.
            # Seed that on-disk relationship without claiming a Complete CAS.
            P.atomic_write_json(self.brain.engine_path / "brain.json", {"brain_id": self.brain.brain_id,
                "activity_clock": self.brain.activity_clock.snapshot(), "native_execution": manifest,
                "mutable_state": manifest["binding"]["mutable"],
                "substrate": {"persistence": manifest["binding"]["substrate"]}})
        finally:
            if "cursor" in locals(): cursor.close()
            scope.leave()
        return store, manifest

    def restore(self, store, manifest):
        result = store.restore(self.brain, manifest["checkpointId"])
        self.cursors.append(result[1]["cursor"]); self.readers.append(result[2])
        return result

    def assert_only_materialized_tensor_charges_remain(self):
        # Generic activity allocations are conservatively held until a fresh
        # verified RSS observation covers them. That existing actual56-byte
        # charge is not the new metadata/byte-reader workspace promise.
        with self.ledger._transaction() as db:
            rows = db.execute("SELECT bytes,state FROM leases WHERE kind='ram' ORDER BY bytes").fetchall()
        self.assertEqual(rows, [(8, "allocated"), (16, "allocated"), (32, "allocated")])

    def test_actual_direct_entry_prepares_before_callbacks_and_retains_original_reader_until_cursor_cleanup(self):
        reserve, probes = self.policy.reserve_ram, []
        def admitted(size, purpose):
            if purpose == "original chat bounded tensor-source reader":
                owner = S.current_direct_source(self.brain)
                self.assertIs(owner.source_reader.scope, owner)
                with self.assertRaisesRegex(RuntimeError, "active"):
                    owner.close()
                probes.append(True)
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", admitted): owner, cursor = self.direct_cursor()
        self.assertTrue(probes)
        self.assertIs(cursor._source_reader, owner.source_reader)
        pointer = owner.source_reader._buffer.data_ptr()
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("no late source workspace")):
            cursor.require_prepared_source_integrity()
            with cursor.admission_guard():
                with self.assertRaisesRegex(RuntimeError, "read-only"): cursor.generated.data.fill_(7)
        self.assertEqual(owner.source_reader._buffer.data_ptr(), pointer)
        with self.assertRaisesRegex(RuntimeError, "original cursor"): owner.close()
        cursor.close()
        self.assertNotIn(S._DIRECT, self.brain.__dict__)

    def test_selected_store_issues_authenticated_source_and_reuses_same_window_without_rebaseline(self):
        store, manifest = self.saved_source()
        _value, payload, state_reader = self.restore(store, manifest)
        cursor = payload["cursor"]; reader = cursor.verified_source_reader()
        self.assertIs(type(reader.scope), S.RestoreFinalizationSourceScope)
        self.assertIs(reader.scope.reader, state_reader)
        self.assertTrue(reader._restored_live)
        with self.assertRaisesRegex(RuntimeError, "unconsumed"):
            reader.rebind_after_restore(cursor, cursor._verified_restore)
        cursor.generated.data[0, -1] = 111
        with self.assertRaisesRegex(ValueError, "source changed"):
            cursor.require_prepared_source_integrity()

    def test_derived_finished_pointer_is_not_an_authoritative_root_selection(self):
        store, manifest = self.saved_source()
        path = self.brain.engine_path / "brain.json"
        root = P.read_json(path)
        del root["native_execution"]
        P.atomic_write_json(path, root)
        # The same on-disk capsule and active.json still read as DATA, but do
        # not issue a new reader or executable finalization continuation.
        self.assertEqual(store.current(manifest["checkpointId"]), manifest)
        with patch.object(S, "prepare_restore_source", side_effect=AssertionError("must refuse before source setup")), \
                self.assertRaisesRegex(ValueError, "no authoritative ordinary Root selection"):
            self.restore(store, manifest)

    def test_decode_callback_cannot_turn_an_earlier_raw_alias_edit_into_a_new_baseline(self):
        store, manifest = self.saved_source()
        reserve, changed = self.policy.reserve_ram, []
        def mutate(size, purpose):
            scope = self.brain.__dict__.get(S._RESTORE)
            if purpose == "restore exact activity" and scope is not None and scope._created and not changed:
                original = next(iter(scope._created.values()))[0]()
                self.assertIsNotNone(original)
                version, pointer = original._version, original.data_ptr()
                original.data.add_(1)
                self.assertEqual((original._version, original.data_ptr()), (version, pointer))
                changed.append(True)
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", mutate), \
                patch.object(D.ParameterDeltaJournal, "from_resume_state", side_effect=AssertionError("journal must not run")), \
                self.assertRaisesRegex(ValueError, "immutable raw bytes"):
            store.restore(self.brain, manifest["checkpointId"])
        self.assertTrue(changed)
        self.assertNotIn(S._RESTORE, self.brain.__dict__)
        self.assertNotIn(C._SLOT, self.brain.__dict__)
        self.assert_only_materialized_tensor_charges_remain()

    def test_allocation_ack_raw_edit_is_checked_against_file_not_just_returned_tensor_version(self):
        store, manifest = self.saved_source()
        reserve, changed = self.policy.reserve_ram, []
        outer = self
        class Allocation:
            def __init__(self, held): self.held = held
            def __enter__(self): self.held.__enter__(); return self
            def __exit__(self, *args): return self.held.__exit__(*args)
            def mark_allocated(self, size):
                self.held.mark_allocated(size)
                scope = outer.brain.__dict__[S._RESTORE]
                if not changed:
                    original = next(iter(scope._created.values()))[0]()
                    self_version = original._version
                    original.data.fill_(13)
                    outer.assertEqual(original._version, self_version)
                    changed.append(True)
        def allocation(size, purpose):
            held = reserve(size, purpose)
            return Allocation(held) if purpose == "restore exact activity" else held
        with patch.object(self.policy, "reserve_ram", allocation), \
                patch.object(D.ParameterDeltaJournal, "from_resume_state", side_effect=AssertionError("journal must not run")), \
                self.assertRaisesRegex(ValueError, "immutable raw bytes"):
            store.restore(self.brain, manifest["checkpointId"])
        self.assertTrue(changed)
        self.assertNotIn(S._RESTORE, self.brain.__dict__)

    def test_baseline_import_callbacks_are_raw_guarded_and_cannot_change_decoded_family(self):
        store, manifest = self.saved_source()
        original, observed = D.ParameterDeltaJournal.from_resume_state, []
        def import_journal(*args, **options):
            scope = self.brain.__dict__[S._RESTORE]
            value = scope.context["generated"]
            with self.assertRaisesRegex(RuntimeError, "read-only"): value.data.fill_(14)
            version = value._version
            with torch._C._DisableTorchDispatch(): value.data.fill_(15)
            self.assertEqual(value._version, version)
            observed.append(True)
            return original(*args, **options)
        with patch.object(D.ParameterDeltaJournal, "from_resume_state", side_effect=import_journal), \
                self.assertRaisesRegex(ValueError, "raw tensor bytes changed|immutable raw bytes"):
            store.restore(self.brain, manifest["checkpointId"])
        self.assertTrue(observed)
        self.assertNotIn(S._RESTORE, self.brain.__dict__)
        self.assert_only_materialized_tensor_charges_remain()

    def test_live_cleanup_fault_keeps_exact_source_charge_and_retries_without_admission(self):
        store, manifest = self.saved_source()
        _value, payload, state = self.restore(store, manifest)
        cursor = payload["cursor"]; owner = cursor._source_owner
        source = cursor.verified_source_reader(); lease = source._lease
        pointer = source._buffer.data_ptr()
        with patch.object(lease, "release", side_effect=OSError("exact source release refused")), \
                self.assertRaisesRegex(OSError, "release refused"):
            cursor.close()
        self.assertIs(self.brain.__dict__[C._SLOT], cursor)
        self.assertIs(self.brain.__dict__[S._RESTORE], owner)
        self.assertIs(source._lease, lease)
        self.assertEqual(source._buffer.data_ptr(), pointer)
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("cleanup cannot readmit")):
            cursor.close()
        self.assertNotIn(S._RESTORE, self.brain.__dict__)
        self.assert_only_materialized_tensor_charges_remain()

    @unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable; no GPU claim")
    def test_actual_mps_direct_entry_prepares_before_generation_and_reads_original_raw_bytes(self):
        self.select_mps()
        owner, cursor = self.direct_cursor()
        reader = owner.source_reader
        self.assertEqual(cursor.generated.device.type, "mps")
        with reader.read_scope(cursor): before = reader.digest(cursor.generated)
        version, pointer = cursor.generated._version, cursor.generated.data_ptr()
        cursor.generated.data[0, -1] = 113
        self.assertEqual((cursor.generated._version, cursor.generated.data_ptr()), (version, pointer))
        with reader.read_scope(cursor): self.assertNotEqual(reader.digest(cursor.generated), before)
        with self.assertRaisesRegex(ValueError, "source changed"):
            cursor.require_prepared_source_integrity()

    @unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable; no GPU claim")
    def test_actual_mps_selected_store_authenticates_before_real_journal_and_keeps_same_gpu_family(self):
        self.select_mps()
        store, manifest = self.saved_source()
        _value, payload, _state = self.restore(store, manifest)
        cursor = payload["cursor"]; reader = cursor.verified_source_reader()
        self.assertEqual(cursor.generated.device.type, "mps")
        self.assertTrue(reader._restored_live)
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("late source reader allocation")):
            cursor.require_prepared_source_integrity()
            with cursor.admission_guard():
                with self.assertRaisesRegex(RuntimeError, "read-only"): payload["context"]["cue"].data.zero_()

    def test_actual_resume_entries_refuse_live_output_before_any_store_or_session_setup(self):
        from worker_lifecycle import WorkerLifecycle
        calls = []
        def pending(params): calls.append(params); raise EntryBoundary()
        owner = SimpleNamespace(_require_pending_idle_output_settled=pending,
            _get=lambda *_args, **_options: self.fail("must not set up a source session"),
            _brain_id=lambda *_args: self.fail("must not select a Store source"))
        for method in (WorkerLifecycle.resume_chat, WorkerLifecycle.resume_inherited_chat):
            with self.assertRaises(EntryBoundary): method(owner, {"brainId": "original-source"}, "new-transport")
        self.assertEqual(len(calls), 2)

    def test_actual_normal_resume_pressure_retains_real_store_cursor_reader_and_journal(self):
        from worker import Worker
        store, manifest = self.saved_source()
        worker = Worker()
        # No Worker background work is dispatched. The actual Lifecycle and
        # Store are exercised; _chat is a controlled predecode-only endpoint,
        # not a claimed model or complete result/IPC composition.
        self.addCleanup(worker._shutdown_inline_generations)
        self.addCleanup(worker._release_all_owner_leases)
        worker.brains[self.brain.brain_id] = self.brain
        reserve = self.policy.reserve_ram
        def refuse(size, purpose):
            if purpose == "ordinary full-output predecode materialization":
                raise O.NeuralStateResourcePause("actual retained output refusal", {"paused": True})
            return reserve(size, purpose)
        seen = []
        def predecode(_params, _raw, _steer, *, resume_payload, resume_manifest):
            seen.append(resume_payload)
            cursor = resume_payload["cursor"]
            self.cursors.append(cursor)
            return B.AdaptiveBrain._finish_chat_continuation(self.brain, resume_payload["context"],
                _chat_finalization_cursor=cursor)
        with patch.object(self.policy, "reserve_ram", refuse), patch.object(worker, "_chat", side_effect=predecode), \
                self.assertRaises(Q.ChatOutputMaterializationPending) as paused:
            worker.resume_chat({"brainId": self.brain.brain_id, "storagePath": str(self.root),
                "checkpointId": manifest["checkpointId"]}, "new-transport")
        cursor = paused.exception.finalization_cursor
        self.assertIs(seen[0]["cursor"], cursor)
        self.assertFalse(cursor._closed)
        self.assertFalse(cursor.context["before_parameters"].closed)
        self.assertIs(cursor.verified_source_reader(), cursor._source_reader)
        self.assertIs(C.retained_restored_finalization(self.brain, seen[0], cursor._verified_restore.reader), cursor)
        self.assertNotIn((self.brain.brain_id, cursor.turn_id), worker._chat_steering)
        # A raw corruption remains custody, NOT sourcePreserved authority.
        cursor.generated.data[0, -1] = 117
        with self.assertRaisesRegex(ValueError, "source changed"): cursor.require_prepared_source_integrity()
        self.assertIs(C.retained_restored_finalization(self.brain, seen[0], cursor._verified_restore.reader), cursor)

    def test_actual_normal_resume_cancelled_finisher_keeps_failed_source_not_a_new_sampler(self):
        from worker import Worker
        store, manifest = self.saved_source()
        worker = Worker()
        self.addCleanup(worker._shutdown_inline_generations)
        self.addCleanup(worker._release_all_owner_leases)
        worker.brains[self.brain.brain_id] = self.brain
        seen = []
        def cancelled(_params, _raw, _steer, *, resume_payload, resume_manifest):
            cursor = resume_payload["cursor"]
            seen.append(resume_payload); self.cursors.append(cursor)
            with cursor.finishing(self.brain, resume_payload["context"]):
                raise B.ChatGenerationCancelled("controlled cancelled finisher before any learned write")
        with patch.object(worker, "_chat", side_effect=cancelled), \
                self.assertRaisesRegex(B.ChatGenerationCancelled, "controlled cancelled"):
            worker.resume_chat({"brainId": self.brain.brain_id, "storagePath": str(self.root),
                "checkpointId": manifest["checkpointId"]}, "new-transport")
        cursor = seen[0]["cursor"]
        self.assertEqual(cursor._state, "failed")
        self.assertFalse(cursor._closed)
        self.assertFalse(cursor.context["before_parameters"].closed)
        self.assertIs(C.retained_restored_finalization(self.brain, seen[0], cursor._verified_restore.reader), cursor)
        with self.assertRaisesRegex(RuntimeError, "actual source recovery"): cursor.finish()
        # Nothing has terminalized the durable original merely because the
        # live cancelled consumer now needs its exact source recovery.
        self.assertEqual(store.current(manifest["checkpointId"])["status"], "suspended")

    def test_actual_normal_resume_cleanup_fault_does_not_ambiently_discard_retirement_owner(self):
        from worker import Worker
        store, manifest = self.saved_source()
        worker = Worker()
        self.addCleanup(worker._shutdown_inline_generations)
        self.addCleanup(worker._release_all_owner_leases)
        worker.brains[self.brain.brain_id] = self.brain
        seen = []
        def failed_retirement(_params, _raw, _steer, *, resume_payload, resume_manifest):
            cursor = resume_payload["cursor"]
            seen.append(resume_payload); self.cursors.append(cursor)
            source = cursor.verified_source_reader()
            with patch.object(source._lease, "release", side_effect=OSError("exact runtime retirement acknowledgement lost")):
                cursor.close()
            self.fail("the injected source retirement failure must be reported")
        with patch.object(worker, "_chat", side_effect=failed_retirement), \
                self.assertRaisesRegex(OSError, "retirement acknowledgement") as failed:
            worker.resume_chat({"brainId": self.brain.brain_id, "storagePath": str(self.root),
                "checkpointId": manifest["checkpointId"]}, "new-transport")
        cursor = seen[0]["cursor"]
        self.assertFalse(cursor._closed)
        self.assertIs(self.brain.__dict__[C._SLOT], cursor)
        self.assertIs(C.retained_restored_finalization(self.brain, seen[0], cursor._verified_restore.reader), cursor)
        self.assertIs(failed.exception.retirement_owner, cursor._source_owner)
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("retirement cannot allocate another source")):
            cursor.close()
        self.assertNotIn(S._RESTORE, self.brain.__dict__)
        self.assert_only_materialized_tensor_charges_remain()


if __name__ == "__main__": unittest.main()
