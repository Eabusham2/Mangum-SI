"""DRAFT, NOT YET RUN: real FS + ResourcePolicy/shared-ledger file controls.

Opaque Root/parent objects here are SYNTHETIC metadata selectors, not Brains,
native models, Source permissions, neural CAS or generation evidence. No Brain
construction/load/train/quiz/sampler, provider, GPU, UI, CI or release is used.
Canonical package imports are subject to Root's separate runtime approval.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import weakref

from omni_core import root_metadata_publication as M
from omni_core import persistence as P
from omni_core.offload import ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.ultra_host_resources import UltraHostResources
from omni_core.ultra_complete_atomic import publish_complete_json
from omni_core.ultra_complete_state import _disk_head
from omni_core.ultra_state_store import _Directory


MiB, GiB = 1024 ** 2, 1024 ** 3


class MetadataRoot:
    """Weakrefable file-fixture selector ONLY; deliberately has no Save API."""
    def __init__(self, engine, policy):
        self.engine_path, self.resource_policy, self.brain_id = engine, policy, "file-fixture-root"


class Cases(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix="omni-root-publication-file-")).resolve()
        self._setup_complete = False
        self.retained, self.rss = [], []
        self.root = self.resources = self.ledger = None
        self.addCleanup(self._partial_setup_cleanup)
        self.engine = self.directory / "engine"
        self.engine.mkdir()
        disk = os.statvfs(self.directory)
        if disk.f_bavail * disk.f_frsize < GiB: self.fail("actual fixture disk is below its test-only 1 GiB reserve")
        self.ledger = SharedResourceLedger(self.directory / "quota.sqlite3")
        self.ledger.register_owner("file-publication-fixture", 64 * MiB, 768 * MiB)
        self.policy = ResourcePolicy(self.directory, disk_reserve_bytes=GiB, hardware_tier="ultra-workstation",
            shared_resource_owner_id="file-publication-fixture", shared_storage_pool_bytes=64 * MiB,
            shared_ledger=self.ledger, include_accelerator_memory=False)
        # ONLY this disposable file fixture changes the adaptive floor. The
        # actual policy/ledger/statfs readings and production 20 GiB rule are
        # untouched; configured_disk_reserve alone would still max with 20 GiB.
        self.policy._adaptive_disk_reserve = lambda _actual_total: GiB
        self.resources = UltraHostResources(self.policy)
        self.root = MetadataRoot(self.engine, self.policy)
        self.sample()
        self.old = {"brain_id": self.root.brain_id, "name": "old actual file"}
        P.atomic_write_json(self.engine / "brain.json", self.old)
        self._setup_complete = True

    def _partial_setup_cleanup(self):
        if self._setup_complete: return
        failures = []
        if self.root is not None:
            try: M.resolve_root_metadata_publications(self.root)
            except BaseException as error: failures.append(error)
        for value in self.retained:
            try: value.release()
            except BaseException as error: failures.append(error)
        if self.resources is not None:
            try: self.resources.close()
            except BaseException as error: failures.append(error)
        if self.ledger is not None:
            try:
                if self.ledger.status()["ramEscrowBytes"] != 0:
                    failures.append(RuntimeError("actual partial-setup RAM custody is not retired"))
            except BaseException as error: failures.append(error)
        # Never replace the original setup error or delete its raw files.
        print("ROOT_METADATA_FILE_SETUP_FAILED", json.dumps({"path": str(self.directory), "preserved": True,
            "cleanupAcknowledged": not failures, "cleanupErrors": [repr(error) for error in failures],
            "actualRssSamples": self.rss, "syntheticMetadataOnly": True}), flush=True)

    def _recorded_success(self):
        result = getattr(self._outcome, "result", None)
        if result is None: return False  # An unknown result is not success.
        for name in ("failures", "errors", "expectedFailures"):
            for case, _detail in getattr(result, name, ()):
                if case is self or getattr(case, "test_case", None) is self: return False
        return True

    def sample(self):
        actual = self.policy.status(fresh_memory_sample=True)
        self.assertTrue(actual["ramAdmissionVerified"])
        self.rss.append(actual["admissionResidentMemoryBytes"])
        self.assertLess(self.rss[-1], 512 * MiB, "actual observed fixture family crossed 512 MiB")

    def tearDown(self):
        cleanup = False
        try:
            M.resolve_root_metadata_publications(self.root)
            for value in self.retained: value.release()
            self.resources.close()
            self.sample()
            self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)
            cleanup = True
        finally:
            passed = self._recorded_success()
            print("ROOT_METADATA_FILE_FIXTURE", json.dumps({"path": str(self.directory), "passed": passed,
                "cleanupAcknowledged": cleanup, "actualRssSamples": self.rss, "syntheticMetadataOnly": True}), flush=True)
            # Successful evidence only, after exact close/RAM ACK. Failed
            # files and uncertain ledger state remain available to Root.
            if passed and cleanup:
                import shutil
                shutil.rmtree(self.directory)

    def metadata(self, **extra):
        return {"brain_id": self.root.brain_id, "name": "new original €𐐀", "counters": {"steps": 1},
            "connected_executions": {"entries": [{"id": "synthetic", "status": "complete"}]}, **extra}

    def standard(self, metadata, mark):
        attempt = M.begin_root_metadata_save_attempt(self.root)
        try:
            with M.ordinary_root_metadata_publication(self.root, metadata, committed=mark):
                P.atomic_write_json(self.engine / "brain.json", metadata)
        finally: M.end_root_metadata_save_attempt(attempt)
        return attempt

    def test_actual_standard_writer_latches_first_and_uses_no_file_json_reparse(self):
        data, order = self.metadata(), []
        def consume(proof):
            self.assertEqual(order, ["known-selected"])
            self.assertIs(proof.require(self.engine), proof)
            self.assertEqual(proof.metadata, data)
            self.assertIsNot(proof.metadata, data)
            self.assertEqual(proof.canonical_sha256, hashlib.sha256((self.engine / "brain.json").read_bytes()).hexdigest())
            order.append("observer-ack")
        with M.observe_root_metadata_publication(self.root, consume) as observed:
            attempt = M.begin_root_metadata_save_attempt(self.root)
            try:
                with M.ordinary_root_metadata_publication(self.root, data, committed=lambda: order.append("known-selected")):
                    with patch.object(json, "load", side_effect=AssertionError("no file parse")), patch.object(json, "loads", side_effect=AssertionError("no file parse")):
                        P.atomic_write_json(self.engine / "brain.json", data)
            finally: M.end_root_metadata_save_attempt(attempt)
            self.assertTrue(observed.acknowledged)
            self.assertEqual(observed.fate(), "selected")
        self.assertEqual(order, ["known-selected", "observer-ack"])

    def test_ultra_callback_has_exact_parent_file_proof_before_any_group_registration(self):
        owner, parent, records, order = object(), {"syntheticParent": "DATA ONLY"}, {}, []
        data = self.metadata(ultra_state=parent)
        def consume(proof):
            self.assertEqual(records, {})
            self.assertEqual(order, ["known-selected"])
            self.assertIs(M.require_complete_publication(self.engine, parent), proof)
            proof.require_original_parent(parent)
            self.assertEqual(proof.metadata["ultra_state"], parent)
            with self.assertRaises(ValueError): proof.require_original_parent(dict(parent))
            with self.assertRaises(ValueError): proof.require(self.engine, dict(data))
            with self.assertRaises(ValueError): proof.require(self.directory)
        with _Directory.root(self.engine) as directory: before = _disk_head(directory)
        with M.observe_root_metadata_publication(self.root, consume, publisher_owner=owner) as observed:
            publish_complete_json(self.engine, data, lambda: None, before, lambda: order.append("known-selected"),
                resources=self.resources, retain=self.retained.append, root=self.root, publisher_owner=owner)
            self.assertTrue(observed.acknowledged)
        records["root"] = "only after actual publisher returned"

    def test_wrong_root_and_publisher_cannot_consume_another_actual_publication(self):
        data, called = self.metadata(), []
        foreign = MetadataRoot(self.engine, self.policy)
        with M.observe_root_metadata_publication(foreign, lambda proof: called.append(proof)) as observed:
            self.standard(data, lambda: None)
            self.assertIsNone(observed.proof())
            self.assertFalse(observed.acknowledged)
        owner = object()
        with _Directory.root(self.engine) as directory: before = _disk_head(directory)
        raw = (self.engine / "brain.json").read_bytes()
        with M.observe_root_metadata_publication(self.root, lambda proof: called.append(proof), publisher_owner=object()):
            with self.assertRaisesRegex(ValueError, "publisher/parent"):
                publish_complete_json(self.engine, data, lambda: None, before, lambda: None, resources=self.resources,
                    retain=self.retained.append, root=self.root, publisher_owner=owner)
        self.assertEqual(called, [])
        self.assertEqual((self.engine / "brain.json").read_bytes(), raw)

    def test_private_constructor_and_copied_instance_do_not_issue_file_proof(self):
        with self.assertRaises(TypeError):
            M.RootMetadataPublication(object(), self.engine, self.metadata(), self.policy.reserve_ram, None, policy=self.policy)
        def consume(proof):
            copied = object.__new__(M.RootMetadataPublication)
            copied.__dict__.update(vars(proof))
            with self.assertRaises(ValueError): copied.require(self.engine)
            with self.assertRaises(ValueError): M.require_complete_publication(self.engine, {"committed": True})
        with M.observe_root_metadata_publication(self.root, consume):
            self.standard(self.metadata(), lambda: None)

    def test_old_selected_receipt_cannot_classify_a_new_prepublication_failure(self):
        with M.observe_root_metadata_publication(self.root, lambda proof: None) as old:
            self.standard(self.metadata(), lambda: None)
        self.assertEqual(old.fate(), "selected")
        attempt = M.begin_root_metadata_save_attempt(self.root)
        try:
            self.assertIsNone(M.root_metadata_publication_fate(attempt))
            attempt._proof = old.proof()  # Ordinary attributes cannot replace private attempt binding.
            self.assertIsNone(M.root_metadata_publication_fate(attempt))
            with M.observe_root_metadata_publication(self.root, lambda proof: self.fail("fake Save emitted proof")) as fresh:
                self.assertEqual(fresh.fate(), "not-attempted")
                with self.assertRaises(ValueError): M.require_root_metadata_publication(self.engine)
        finally: M.end_root_metadata_save_attempt(attempt)

    def test_actual_replace_return_ack_loss_still_marks_selected_before_error(self):
        actual, order, data = os.replace, [], self.metadata()
        def lost(*args, **kwargs):
            actual(*args, **kwargs)
            raise OSError("injected actual rename RETURN ACK loss")
        with M.observe_root_metadata_publication(self.root, lambda proof: order.append("observer")) as observed:
            with patch.object(os, "replace", lost):
                with self.assertRaisesRegex(OSError, "RETURN ACK"):
                    self.standard(data, lambda: order.append("known-selected"))
            self.assertEqual(observed.resolve_fate(), "selected")
            self.assertTrue(observed.acknowledged)
        self.assertEqual(order, ["known-selected", "observer"])
        self.assertEqual(P.read_json(self.engine / "brain.json"), data)

    def test_unknown_selection_retains_exact_candidate_then_resolves_callback_free(self):
        actual_stat, data, marks = M.RootMetadataPublication._stat, self.metadata(), []
        attempted = False
        def no_ack(*_args, **_kwargs):
            nonlocal attempted
            attempted = True
            raise OSError("injected no replacement; selection temporarily unreadable")
        def unreadable(proof, name):
            if attempted and name == "brain.json": raise OSError("selected name temporarily unreadable")
            return actual_stat(proof, name)
        with M.observe_root_metadata_publication(self.root, lambda proof: self.fail("unknown cannot notify")) as observed:
            with patch.object(os, "replace", no_ack), patch.object(M.RootMetadataPublication, "_stat", unreadable):
                with self.assertRaises(M.RootMetadataPublicationUncertain): self.standard(data, lambda: marks.append("mark"))
            proof = observed.proof()
            self.assertFalse(proof.closed)
            self.assertEqual(observed.fate(), "unknown")
            self.assertTrue((self.engine / proof.candidate_name).exists())
            self.assertEqual(observed.resolve_fate(), "old")
            self.assertEqual(marks, [])
        self.assertEqual(P.read_json(self.engine / "brain.json"), self.old)

    def test_observer_retry_uses_original_snapshot_after_shared_counter_change_and_later_save(self):
        counters, receipts, calls = {"steps": 1}, [], []
        data = self.metadata(counters=counters)
        def consume(proof):
            calls.append(1)
            self.assertEqual(proof.metadata["counters"], {"steps": 1})
            if not receipts:
                receipts.append({"sha": proof.canonical_sha256})
                raise OSError("injected consumer handoff RETURN ACK loss")
            self.assertEqual(receipts[0]["sha"], proof.canonical_sha256)
        marks = []
        with M.observe_root_metadata_publication(self.root, consume) as observed:
            with self.assertRaisesRegex(OSError, "handoff RETURN"):
                self.standard(data, lambda: marks.append("known-selected"))
        self.assertFalse(observed.acknowledged)
        counters["steps"] = 999
        data["connected_executions"]["entries"].append({"id": "later unrelated progress"})
        P.atomic_write_json(self.engine / "brain.json", self.metadata(name="genuinely later publication"))
        self.assertEqual(observed.fate(), "selected")
        observed.retry_notification()
        self.assertTrue(observed.acknowledged)
        self.assertEqual(len(receipts), 1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(marks, ["known-selected"])  # No mark/Basic/learning replay.

    def test_actual_canonical_ram_reserve_return_fault_reconciles_its_real_lower_lease(self):
        before = self.ledger.status()["ramEscrowBytes"]
        def fault(frame, event, _arg):
            if (event == "return" and frame.f_code is ResourcePolicy.reserve_ram.__code__
                    and frame.f_locals.get("self") is self.policy
                    and frame.f_locals.get("operation") == "actual Root metadata candidate and bounded selected-file publication witness"):
                sys.setprofile(None)
                raise OSError("injected canonical reserve RETURN ACK loss")
        with M.observe_root_metadata_publication(self.root, lambda proof: self.fail("no publication")) as observed:
            sys.setprofile(fault)
            try:
                with self.assertRaisesRegex(OSError, "reserve RETURN"):
                    self.standard(self.metadata(), lambda: self.fail("no selection"))
            finally: sys.setprofile(None)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], before)
        self.assertTrue(observed.proof().closed)
        self.assertEqual(observed.fate(), "old")

    def test_successful_observer_publisher_and_root_have_no_global_weak_map_cycle(self):
        def cycle(lose_release_ack=False):
            root = MetadataRoot(self.engine, self.policy)
            class Consumer:
                def commit(self, proof): self.proof = proof
            consumer = Consumer()
            with M.observe_root_metadata_publication(root, consumer.commit) as observed:
                consumer.observer = observed  # Deliberate local callback/observer cycle.
                attempt = M.begin_root_metadata_save_attempt(root)
                try:
                    def publish():
                        with M.ordinary_root_metadata_publication(root, self.metadata(), committed=lambda: None):
                            P.atomic_write_json(self.engine / "brain.json", self.metadata())
                    if lose_release_ack:
                        def fault(frame, event, _arg):
                            if (event == "return" and frame.f_code is M.RootMetadataPublication.release.__code__
                                    and frame.f_locals.get("self") is getattr(consumer, "proof", None)):
                                sys.setprofile(None)
                                raise OSError("injected actual metadata release RETURN ACK loss")
                        sys.setprofile(fault)
                        try:
                            with self.assertRaisesRegex(OSError, "release RETURN ACK"): publish()
                        finally: sys.setprofile(None)
                        self.assertTrue(consumer.proof.closed)
                        self.assertIsNone(consumer.proof.root)
                        self.assertIn(consumer.proof, root.__dict__["_root_metadata_publication_custodies"])
                        M.resolve_root_metadata_publications(root)
                        self.assertEqual(root.__dict__["_root_metadata_publication_custodies"], [])
                    else: publish()
                finally: M.end_root_metadata_save_attempt(attempt)
                return tuple(weakref.ref(value) for value in (root, observed, consumer.proof, consumer, attempt))
        # Both calls must use the SAME original candidate object.
        original = self.metadata()
        for lose_release_ack in (False, True):
            with self.subTest(releaseReturnAckLost=lose_release_ack):
                with patch.object(self, "metadata", return_value=original): references = cycle(lose_release_ack)
                gc.collect()
                self.assertTrue(all(reference() is None for reference in references))


if __name__ == "__main__": unittest.main()
