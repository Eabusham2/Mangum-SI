"""Native inherited-session cleanup ownership, without a brain constructor.

These are control-boundary regressions, not a generation/whole-owner proof.
The reader/cursor are real activity owners with one tiny private CPU token;
the deliberately minimal root/source stand-ins never execute neural methods.
"""
from __future__ import annotations

import importlib
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
X = importlib.import_module("omni_core.ultra_connected_execution")
T = importlib.import_module("omni_core.ultra_connected_transaction")
Q = importlib.import_module("omni_core.connected_execution")
C = importlib.import_module("omni_core.generation_cursor")
R = importlib.import_module("omni_core.execution_state_codec")


class _FaultingCache:
    def __init__(self): self.calls, self.closed = 0, False
    def close(self):
        self.calls += 1
        if self.calls == 1: raise RuntimeError("injected activity release failure")
        self.closed = True


class _FaultingSlowCleanup:
    def __init__(self): self.accepts, self.retries, self.restores, self.closed = 0, 0, 0, False
    def accept_source(self): self.accepts += 1
    def retry_cleanup(self):
        self.retries += 1
        if self.retries == 1: raise RuntimeError("injected committed retirement failure")
    def close(self): self.closed = True
    def restore(self, _root):
        self.restores += 1
        raise AssertionError("committed native state must never be rewound")


class NativeSessionLifetime(unittest.TestCase):
    def fixture(self):
        root = SimpleNamespace(config=SimpleNamespace(hardware_tier="ultra-workstation"))
        brain, source = SimpleNamespace(), object()
        session = object.__new__(X.UltraInheritedExecutionSession)
        session.root, session.brain, session.source = root, brain, source
        session.entry = {"id": "a" * 64}
        session._execution_id = session.entry["id"]
        session._lifetime_thread = threading.get_ident()
        session.closed, session.reader, session.payload, session.source_authority = False, None, None, None
        session.source_snapshot, session._committed, session._finalizing = None, False, False
        session._opening, session._call_depth, session._closing, session._settlement_required = False, 0, False, False
        session._effect_phase, session._effect_releasing = False, False
        session._effect_suspension_masks = 0
        session._effect_events, session._effect_leases, session._effect_manifest = {}, [], None
        session._effect_sequences, session._stream_sequence_floor = {}, 0
        session.source_actions, session.aliases, session.new_actions, session._inward_receipts = {}, {}, set(), {}
        session._retired_custodies = []
        session._complete_publication_lifetimes, session._complete_resolution = [], None
        session._imagination_selection = session._imagination_commit_scope = None
        session._imagination_choices, session._imagination_intents = {}, {}
        session._imagination_choice_custody, session._imagination_restore_custody = [], []
        session._imagination_artifact_restore_custody = []
        session._imagination_rebind_key, session._imagination_rebind_scope = object(), None
        session._imagination_checkpoint_jobs = {}
        session._imagination_artifact_authorities, session._imagination_source_jobs = {}, {}
        session._imagination_publications = []
        session._root_result_handoff = session._root_result_publication = None
        session._deferred_cue_preparations = []
        root._connected_execution_active = session._execution_id
        root._ultra_retained_inherited_execution_session = session
        brain._ultra_inherited_execution_session = session
        return root, brain, session

    def test_real_reader_release_failure_retains_exact_session_until_retry_ack(self):
        root, brain, session = self.fixture()
        reader = R.ExecutionStateReader(Path("unused-control-only"), {}, pager=None, device="cpu")
        cache = _FaultingCache()
        generator = torch.Generator(device="cpu").manual_seed(17)
        cursor = C.NativeGenerationCursor(torch.tensor([[1]], dtype=torch.long), 1, None, cache, [],
            generator.get_state(), None, 1, 1, 1, {}, {})
        reader._owners.append(cursor)
        session.reader = reader
        with self.assertRaisesRegex(RuntimeError, "injected activity release") as caught:
            session.close()
        self.assertIs(caught.exception.retirement_owner, session)
        self.assertTrue(session._settlement_required)
        self.assertIs(root._ultra_retained_inherited_execution_session, session)
        self.assertIs(brain._ultra_inherited_execution_session, session)
        self.assertEqual(reader._owners, [cursor])
        self.assertTrue(X.settle_native_inherited_session(root))
        self.assertTrue(session.closed)
        self.assertTrue(cache.closed)
        self.assertEqual(reader._owners, [])
        self.assertNotIn("_connected_execution_active", root.__dict__)
        self.assertNotIn("_ultra_retained_inherited_execution_session", root.__dict__)
        self.assertNotIn("_ultra_inherited_execution_session", brain.__dict__)
        self.assertFalse(X.settle_native_inherited_session(root))

    def test_committed_cleanup_retry_keeps_fate_and_never_restores(self):
        root, _brain, session = self.fixture()
        slow = _FaultingSlowCleanup()
        snapshot = object.__new__(T.UltraConnectedSourceSnapshot)
        snapshot._key, snapshot.thread = T._KEY, threading.get_ident()
        snapshot.brain, snapshot.pairs = root, ((root, object()),)
        snapshot.snapshot, snapshot.journal, snapshot.live_hosts, snapshot.memories = slow, None, None, None
        snapshot.closed, snapshot.state = False, "publishing"
        snapshot._participants, snapshot.domains, snapshot._observed = {}, (), []
        root._ultra_connected_source_transaction = snapshot
        session.source_snapshot, session._committed = snapshot, True
        with self.assertRaisesRegex(RuntimeError, "committed retirement"):
            session.close()
        self.assertEqual(snapshot.state, "accepted")
        self.assertEqual(slow.accepts, 1)
        self.assertTrue(X.settle_native_inherited_session(root))
        self.assertEqual(slow.accepts, 1)
        self.assertEqual(slow.restores, 0)
        self.assertTrue(snapshot.closed)
        self.assertTrue(slow.closed)

    def test_active_opening_or_reentrant_callback_cannot_settle_or_close(self):
        for field, value in (("_opening", True), ("_call_depth", 1), ("_closing", True)):
            with self.subTest(field=field):
                root, _brain, session = self.fixture()
                setattr(session, field, value)
                with self.assertRaisesRegex(RuntimeError, "active|recursively|opening"):
                    session.close()
                self.assertFalse(session._settlement_required)
                with self.assertRaisesRegex(RuntimeError, "active|settlement"):
                    X.settle_native_inherited_session(root)
                self.assertIs(root._ultra_retained_inherited_execution_session, session)

    def test_foreign_or_unowned_retirement_pointer_never_becomes_cleanup_authority(self):
        root, _brain, session = self.fixture()
        session._settlement_required = True
        other = SimpleNamespace(_ultra_retained_inherited_execution_session=session,
            _connected_execution_active=session._execution_id)
        with self.assertRaisesRegex(ValueError, "exact|custody|foreign"):
            X.settle_native_inherited_session(other)
        root._ultra_retained_inherited_execution_session = SimpleNamespace(close=lambda: self.fail("forged cleanup ran"))
        with self.assertRaisesRegex(ValueError, "exact|custody|foreign"):
            X.settle_native_inherited_session(root)
        self.assertFalse(session.closed)

    def test_queue_settles_real_retained_reader_before_returning_completed_entry(self):
        root, _brain, session = self.fixture()
        session._settlement_required = True
        root.connected_executions = {"entries": [{"id": session._execution_id, "status": "complete",
            "rootTurnId": "root-turn", "originalTurnId": "original-turn"}]}
        queue = object.__new__(Q.ConnectedExecutionQueue)
        queue.brain = root
        result = queue.prepare(session._execution_id)
        self.assertIs(type(result), Q.CompletedConnectedExecution)
        self.assertTrue(session.closed)

    def test_pure_queue_validation_cannot_detach_a_live_native_entry(self):
        root, _brain, session = self.fixture()
        entry = dict(id=session._execution_id, rootTurnId="root-turn", parentId="source",
            regionPath=["left"], sourceEnginePath="engine/left/source/engine", sourceCheckpointId="b" * 32,
            sourceManifestSha256="c" * 64, sourceBindingId="d" * 64, originalTurnId="original-turn",
            historyParentId="source", historyHumanMessageId="source-human", rootHumanMessageId="root-human",
            status="suspended", backend="cpu", lineage=[])
        root._connected_regions = object()
        root.connected_executions = Q.validated_connected_executions(dict(format=Q.FORMAT, formatVersion=1, entries=[entry]))
        session.entry = root.connected_executions["entries"][0]
        original_queue, original_entry = root.connected_executions, session.entry
        Q.ConnectedExecutionQueue(root)
        self.assertIs(root.connected_executions, original_queue)
        self.assertIs(root.connected_executions["entries"][0], original_entry)
        root.config.hardware_tier = "balanced"
        Q.ConnectedExecutionQueue(root)
        self.assertIsNot(root.connected_executions, original_queue)

    def test_lexical_worker_invocation_refuses_recursive_cleanup_and_clears_on_exception(self):
        root, _brain, session = self.fixture()
        with patch.object(X, "actual_inherited_source", return_value=session.source):
            with self.assertRaisesRegex(LookupError, "body failure"):
                with session.invocation():
                    self.assertEqual(session._call_depth, 1)
                    with self.assertRaisesRegex(RuntimeError, "active"):
                        session.close()
                    with self.assertRaisesRegex(RuntimeError, "active"):
                        X.settle_native_inherited_session(root)
                    with self.assertRaisesRegex(RuntimeError, "active"):
                        with session.invocation(): self.fail("recursive body ran")
                    raise LookupError("body failure")
        self.assertEqual(session._call_depth, 0)
        session.close()
        self.assertTrue(session.closed)


if __name__ == "__main__": unittest.main()
