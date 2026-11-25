"""NEW explicit fixed-trit LOCAL publication/fault controls, not training.

Tiny actual policy/SQLite/pager/CPU tensors, real OS readings and existing MSS
files are used. The disk floor is fixture-only1GiB and the pool8MiB. One
separate temporary ABI3 build serves only a post-replacement inference check.
No Brain/Decoder constructor, sampler/RNG recipe, optimizer or root CAS runs.
"""
from contextlib import ExitStack
import ctypes
import hashlib
import importlib.util
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch

import torch

from omni_core import brain as B, model as M, offload as O
from omni_core import basic_group_update as G
from omni_core.basic_packed_owner import BasicPackedOwner, BasicReadSource, BasicOwnerCleanupPending, BasicSourceIntegrityError
from omni_core.basic_ternary_layout import BasicOwnerLayout, group_bit_span
from omni_core.basic_ternary_codec import iter_pack_trits, iter_pack_scales, iter_unpack_trits
from omni_core.bounded_tensor_io import BoundedTensorFile
from omni_core.native_core_paging import NativeCorePager
from omni_core.shared_resource_ledger import SharedResourceLedger


ROOT = Path(__file__).resolve().parents[2]


class BasicGroupUpdateCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = tempfile.TemporaryDirectory(prefix="omni-basic-group-abi3-")
        cls.addClassCleanup(cls.native.cleanup)
        cls.kernel_directory = Path(cls.native.name)
        spec = importlib.util.spec_from_file_location("omni_basic_group_component_build", ROOT / "scripts/build-basic-native-kernels.py")
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        builder.build(cls.kernel_directory)

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="omni-basic-groups-")))
        for kind in (B.AdaptiveBrain, M.OmniDecoder):
            self.stack.enter_context(patch.object(kind, "__init__", side_effect=AssertionError("full constructor forbidden")))
        self.stack.enter_context(patch.object(O.ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _total: O.GIB)))
        self.ledger = SharedResourceLedger(self.directory / "quota.sqlite3")
        self.policy = O.ResourcePolicy(self.directory, ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB,
            shared_resource_owner_id="basic-group-update", shared_storage_pool_bytes=8 * O.MIB,
            shared_ledger=self.ledger, execution_device="cpu")
        self.assertIsNone(self.policy.reading_provider)
        if shutil.disk_usage(self.directory).free < O.GIB + 8 * O.MIB:
            self.skipTest("actual disk does not cover fixture1GiB floor plus tiny pool")
        if self.policy.status(estimated_ram_bytes=2 * O.MIB, fresh_memory_sample=True)["memoryPressure"]:
            self.skipTest("actual OS/ResourcePolicy refused tiny group component headroom")
        self.owners, self.pagers, self.transactions = [], [], []
        self.stack.callback(self.retire)

    def retire(self):
        for tx in reversed(self.transactions): tx.close()
        for owner in reversed(self.owners):
            owner.retry_cleanup()
            owner.close()
        for pager in reversed(self.pagers): pager.close()
        with self.ledger._transaction() as db:
            self.assertEqual(db.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0], 0)

    def owner(self, name="matrix", *, rows=3, width=73, bias=True, loading=False, hot=O.MIB):
        layout = BasicOwnerLayout(rows, width, bias)
        values = [index % 3 - 1 for index in range(layout.weights.count)]
        scales = [0.25 * (group + 1) for group in range(layout.weights.groups)]
        arguments = {} if loading else {"codes": b"".join(iter_pack_trits(values, len(values))),
            "scales": b"".join(iter_pack_scales(scales, len(scales)))}
        if bias and not loading:
            arguments.update(bias_codes=b"".join(iter_pack_trits([0] * rows, rows)),
                bias_scales=b"".join(iter_pack_scales([0.125] * layout.bias_stream.groups, layout.bias_stream.groups)))
        pager = NativeCorePager(self.directory / (name + "-pages"), resource_policy=self.policy,
            cpu_hot_bytes=hot, chunk_bytes=65536)
        self.pagers.append(pager)
        with pager.construction(from_checkpoint=loading):
            owner = BasicPackedOwner(layout, policy=self.policy, owner_id=name,
                kernel_directory=self.kernel_directory, **arguments)
        pager.bind_names(((name, owner),))
        self.owners.append(owner)
        return owner, pager, values, scales

    def request(self, owner, groups=(0, 1), *, bias=False):
        entries = []
        for index in groups:
            span = group_bit_span(owner.layout.weights, index)
            entries.append(G.BasicGroupReplacement("weights", index, tuple([1 if index % 2 == 0 else -1] * span.trits)))
        if bias:
            span = group_bit_span(owner.layout.bias_stream, 0)
            entries.append(G.BasicGroupReplacement("bias", 0, tuple([1] * span.trits)))
        return tuple(entries)

    def prepare(self, owner, request=None):
        with torch.no_grad():
            tx = owner.prepare_group_update(self.request(owner) if request is None else request,
                expected_epoch=owner.mutation_epoch)
        self.transactions.append(tx)
        return tx

    @staticmethod
    def codes(owner, name="_basic_codes"):
        tensor = owner._buffers[name]
        return bytes(owner._read_bytes(tensor, 0, tensor.numel()))

    def test_overlap_tail_bias_neighbors_actual_versions_epoch_and_postupdate_inference(self):
        owner, pager, values, scales = self.owner(rows=3, width=385)
        before_scales = self.codes(owner, "_basic_scales_le")
        original = self.codes(owner)
        request = self.request(owner, (0, 1, 7, 8, 9), bias=True)
        revision = pager.mutation_revision
        versions = {name: value._version for name, value in owner._canonical()}
        tx = self.prepare(owner, request)
        self.assertTrue(all(len(item.before) <= 203 for item in tx._unions))
        self.assertTrue(any(len(item.before) > 27 for item in tx._unions))
        for union in tx._unions:
            self.assertTrue(all(not ((old ^ new) & ~mask) for old, new, mask in zip(union.before, union.after, union.mask)))
        self.assertEqual(owner.mutation_epoch, 0)
        self.assertEqual(self.codes(owner), original)
        with torch.no_grad(): receipt = owner.apply_group_update(tx)
        self.assertEqual(receipt.format, "omni-basic-local-group-publication-v1")
        self.assertEqual((receipt.before_epoch, receipt.after_epoch), (0, 1))
        self.assertGreater(receipt.changed_bytes, 0)
        self.assertEqual(owner.mutation_epoch, 1)
        self.assertEqual(self.codes(owner, "_basic_scales_le"), before_scales)
        for item in request:
            if item.stream == "weights":
                start = item.group * 128
                values[start:start + len(item.trits)] = item.trits
        self.assertEqual(tuple(iter_unpack_trits(owner.layout.weights, self.codes(owner))), tuple(values))
        self.assertGreater(pager.mutation_revision, revision)
        self.assertEqual(owner._basic_codes._version, versions["_basic_codes"] + 1)
        self.assertEqual(owner._basic_bias_codes._version, versions["_basic_bias_codes"] + 1)
        self.assertEqual(owner._basic_scales_le._version, versions["_basic_scales_le"])
        tx.close()
        weights = torch.tensor([value * scales[index // 128] for index, value in enumerate(values)]).reshape(3, 385)
        activity = torch.arange(385, dtype=torch.float32).reshape(1, 385) / 1024
        with torch.no_grad(): result = owner(activity)
        self.assertTrue(torch.allclose(result, activity @ weights.T + 0.125, atol=1e-5, rtol=1e-5))
        del result
        owner.retry_cleanup()

    def test_noop_consumes_capability_without_fake_epoch_or_version_advance(self):
        owner, _pager, values, _scales = self.owner()
        span = group_bit_span(owner.layout.weights, 0)
        request = (G.BasicGroupReplacement("weights", 0, tuple(values[:span.trits])),)
        before, version = owner._canonical_state, owner._basic_codes._version
        tx = self.prepare(owner, request)
        with torch.no_grad(): receipt = tx.apply()
        self.assertEqual(receipt.changed_bytes, 0)
        self.assertEqual(receipt.after_epoch, 0)
        self.assertIs(owner._canonical_state, before)
        self.assertEqual(owner._basic_codes._version, version)
        tx.close()

    def test_partial_copy_failure_restores_only_same_union_and_keeps_old_pair(self):
        owner, _pager, _values, _scales = self.owner()
        before, pair = owner._digests(), owner._canonical_state
        tx = self.prepare(owner, self.request(owner, (0,), bias=True))
        copy, calls = G._write_bytes, []
        def fail_after_first(destination, source):
            copy(destination, source)
            calls.append(True)
            if len(calls) == 1: raise OSError("controlled partial native byte publication")
        with patch.object(G, "_write_bytes", side_effect=fail_after_first), torch.no_grad():
            with self.assertRaisesRegex(OSError, "partial"): tx.apply()
        self.assertEqual(tx.phase, "aborted")
        self.assertEqual(owner._digests(), before)
        self.assertIs(owner._canonical_state, pair)
        self.assertEqual(owner.mutation_epoch, 0)
        with self.assertRaises(RuntimeError): tx.receipt
        tx.close()

    def test_failed_rollback_retains_original_preimages_pin_and_noadmission_exact_retry(self):
        owner, pager, _values, _scales = self.owner()
        before, pair = owner._digests(), owner._canonical_state
        tx = self.prepare(owner, self.request(owner, (0,), bias=True))
        copy, calls = G._write_bytes, []
        def fail_both(destination, source):
            calls.append(True)
            if len(calls) == 1:
                copy(destination, source)
                raise OSError("controlled partial apply")
            raise OSError("controlled rollback write refusal")
        with patch.object(G, "_write_bytes", side_effect=fail_both), torch.no_grad():
            with self.assertRaisesRegex(OSError, "rollback") as raised: tx.apply()
        self.assertIs(raised.exception.retirement_owner, tx)
        self.assertEqual(tx.phase, "incomplete")
        self.assertIs(owner._active_update, tx)
        self.assertEqual(pager._owners[owner].pins, 1)
        self.assertIsNotNone(tx._lease)
        with self.assertRaises(BasicOwnerCleanupPending): tx.close()
        with torch.no_grad(), self.assertRaises(RuntimeError): owner.read_source(torch.ones((1, 73)))
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("exact recovery cannot reserve")):
            tx.rollback()
            self.assertEqual(owner._digests(), before)
            self.assertIs(owner._canonical_state, pair)
            tx.close()

    def test_known_local_pair_marker_ack_then_lease_pin_ack_retry_never_republishes_or_stop_undo(self):
        owner, pager, _values, _scales = self.owner()
        tx = self.prepare(owner)
        acknowledge, once = tx._acknowledge_pair, [True]
        def lose_marker_ack():
            acknowledge()
            if once.pop() if once else False: raise OSError("controlled local pair marker ACK loss")
        with patch.object(tx, "_acknowledge_pair", side_effect=lose_marker_ack), torch.no_grad():
            with self.assertRaisesRegex(OSError, "marker ACK"): tx.apply()
        self.assertEqual(owner.mutation_epoch, 1)
        expected = owner._digests()
        receipt = tx.receipt
        with patch.object(G, "_write_bytes", side_effect=AssertionError("known local result cannot recopy")), \
                patch.object(self.policy, "reserve_ram", side_effect=AssertionError("known local result cannot reserve")):
            self.assertIs(tx.apply(), receipt)
            with self.assertRaisesRegex(RuntimeError, "Stop-undone"): tx.rollback()
        lease, pin = tx._lease, tx._pin
        release, unpin = lease.release, pin.close
        faults = {"lease": True, "pin": True}
        def release_ack():
            release()
            if faults["lease"]:
                faults["lease"] = False
                raise OSError("controlled staging lease ACK loss")
        def pin_ack():
            unpin()
            if faults["pin"]:
                faults["pin"] = False
                raise OSError("controlled pin close ACK loss")
        with patch.object(lease, "release", side_effect=release_ack), patch.object(pin, "close", side_effect=pin_ack), \
                patch.object(G, "_write_bytes", side_effect=AssertionError("close cannot undo/reapply")), \
                patch.object(self.policy, "reserve_ram", side_effect=AssertionError("close cannot reserve")):
            with self.assertRaises(BasicOwnerCleanupPending): tx.close()
            self.assertEqual(pager._owners[owner].pins, 1)
            with self.assertRaises(BasicOwnerCleanupPending): tx.close()
            self.assertEqual(pager._owners[owner].pins, 0)
            tx.close()
            self.assertIs(tx.apply(), receipt)
        self.assertEqual(owner._digests(), expected)

    def test_read_active_foreign_stale_forged_bad_schema_and_callback_reentry_refuse_without_effect(self):
        owner, pager, _values, _scales = self.owner()
        foreign, _other_pager, _unused, _unused_scales = self.owner("foreign")
        request = self.request(owner)
        with torch.no_grad(): source = owner.read_source(torch.ones((1, 73)))
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("read-active cannot admit")), torch.no_grad():
            with self.assertRaises(RuntimeError): owner.prepare_group_update(request, expected_epoch=0)
        source.close()
        actual = self.policy.reserve_ram
        entered = []
        def callback(count, operation="native RAM allocation"):
            if operation == "Basic explicit group union staging":
                entered.append(True)
                tx = owner._active_update
                self.assertEqual(pager._owners[owner].pins, 1)
                with self.assertRaises(RuntimeError): tx.close()
                with self.assertRaises(RuntimeError): tx.apply()
                with self.assertRaises(RuntimeError): owner.prepare_group_update(request, expected_epoch=0)
                with self.assertRaisesRegex(RuntimeError, "read-only"): owner._basic_codes.data.add_(1)
            return actual(count, operation)
        with patch.object(self.policy, "reserve_ram", side_effect=callback): tx = self.prepare(owner)
        self.assertEqual(entered, [True])
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("invalid capability cannot admit")):
            with self.assertRaises(TypeError): foreign.apply_group_update(tx)
            forged = object.__new__(G.BasicGroupUpdate)
            with self.assertRaises(TypeError): owner.apply_group_update(forged)
            with self.assertRaises(RuntimeError): tx.apply()  # Grad-enabled call cannot silently drop gradients.
        with torch.no_grad(): tx.apply()
        tx.close()
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("bad/stale input cannot admit")), torch.no_grad():
            with self.assertRaises(RuntimeError): owner.prepare_group_update(request, expected_epoch=0)
            for bad in ((G.BasicGroupReplacement("weights", 0, (True,) * 128),),
                    (G.BasicGroupReplacement("unknown", 0, (0,) * 128),),
                    (G.BasicGroupReplacement("weights", 999, (0,) * 128),)):
                with self.assertRaises(ValueError): owner.prepare_group_update(bad, expected_epoch=1)

    def test_raw_admission_callback_edit_never_becomes_candidate_source_or_new_seal(self):
        owner, pager, _values, _scales = self.owner()
        pair, version = owner._canonical_state, owner._basic_codes._version
        actual = self.policy.reserve_ram
        def callback(count, operation="native RAM allocation"):
            lease = actual(count, operation)
            if operation == "Basic explicit group union staging":
                ctypes.c_ubyte.from_address(owner._basic_codes.data_ptr()).value ^= 1
            return lease
        with patch.object(self.policy, "reserve_ram", side_effect=callback), torch.no_grad():
            with self.assertRaises(BasicSourceIntegrityError): owner.prepare_group_update(self.request(owner), expected_epoch=0)
        self.assertIs(owner._canonical_state, pair)
        self.assertEqual(owner.mutation_epoch, 0)
        self.assertEqual(owner._basic_codes._version, version)
        self.assertIsNone(owner._active_update)
        self.assertEqual(pager._owners[owner].pins, 0)
        with self.assertRaises(BasicSourceIntegrityError): owner._validate_packed()

    def test_updated_bytes_use_existing_mss_deferred_restore_without_recreating_live_update_authority(self):
        owner, pager, _values, _scales = self.owner(hot=0)
        tx = self.prepare(owner, self.request(owner, (0,), bias=True))
        with torch.no_grad(): receipt = tx.apply()
        tx.close()
        expected = owner._digests()
        pager.flush()
        replay = O.DurableReplayBuffer(self.directory / "replay.sqlite3", self.policy)
        store = O.MutableStateStore(self.directory / "state", "fixed-data-only", self.policy)
        pointer = store.stage_generation(core={"matrix." + name: value for name, value in owner.state_dict().items()},
            plasticity={}, optimizer_state={}, replay=replay,
            metadata={"component": "explicit-local-fixed-trits-not-training", "localEpochAtCapture": receipt.after_epoch})
        store.publish(pointer)
        destination = self.directory / "restored"
        store.recover(pointer, destination, replay)
        checkpoint = destination / "core.safetensors"
        before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        target, target_pager, _unused, _unused_scales = self.owner("restored", loading=True, hot=0)
        target.load_bounded(BoundedTensorFile(checkpoint, chunk_bytes=64), "matrix.")
        target_pager.finish_load()
        self.assertEqual(target._digests(), expected)
        self.assertEqual(target.mutation_epoch, 0)  # New runtime; imported DATA is not an old live receipt.
        with self.assertRaises(TypeError): target.apply_group_update(tx)
        self.assertEqual(hashlib.sha256(checkpoint.read_bytes()).hexdigest(), before)

    def test_real_pager_budget_callback_and_publication_follow_pager_then_owner_lock_order(self):
        owner, pager, _values, _scales = self.owner()
        tx = self.prepare(owner)
        entered, attempting, errors, available = threading.Event(), threading.Event(), [], []
        actual_lock, main = pager._lock, threading.get_ident()
        class LockProbe:
            def __enter__(self):
                if threading.get_ident() == main: attempting.set()
                return actual_lock.__enter__()
            def __exit__(self, *args): return actual_lock.__exit__(*args)
        def budget(_status):
            entered.set()
            if not attempting.wait(5): raise AssertionError("actual publication never attempted pager entry")
            acquired = owner._claim_lock.acquire(blocking=False)
            available.append(acquired)
            if acquired: owner._claim_lock.release()
            return {"liveCoreHotBytes": O.MIB, "acceleratorCoreHotBytes": 0}
        def refresh():
            try: pager.refresh_budget(force=True)
            except BaseException as error: errors.append(error)
        with patch.object(pager, "_lock", LockProbe()), patch.object(pager, "budget_provider", side_effect=budget):
            worker = threading.Thread(target=refresh)
            worker.start()
            self.assertTrue(entered.wait(5))
            with torch.no_grad(): tx.apply()
            worker.join(timeout=5)
            self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(available, [True])
        self.assertEqual(owner.mutation_epoch, 1)
        tx.close()
        # Now pause REAL read entry after its guarded checks but before its
        # active-source assignment. Close must wait for that actual claim and
        # then refuse, never retire/clear an owner underneath the new source.
        checked, continue_init, close_attempt, close_done = (threading.Event() for _ in range(4))
        original_init, original_claim = BasicReadSource.__init__, owner._claim_lock
        reader_errors, close_errors, close_thread = [], [], []
        class ClaimProbe:
            def __enter__(self):
                if close_thread and threading.get_ident() == close_thread[0]: close_attempt.set()
                return original_claim.__enter__()
            def __exit__(self, *args): return original_claim.__exit__(*args)
            def acquire(self, *args, **kwargs): return original_claim.acquire(*args, **kwargs)
            def release(self): return original_claim.release()
        def paused_init(actual_source, *args, **kwargs):
            original_init(actual_source, *args, **kwargs)
            if actual_source._owner is owner and actual_source._operation == "forward":
                checked.set()
                if not continue_init.wait(5): raise AssertionError("read claim was never released")
        def read():
            try:
                with torch.no_grad(): source = owner.read_source(torch.ones((1, 73)))
                if not close_done.wait(5): raise AssertionError("concurrent close never settled")
                source.close()
            except BaseException as error: reader_errors.append(error)
        def close():
            close_thread.append(threading.get_ident())
            try: owner.close()
            except BaseException as error: close_errors.append(error)
            finally: close_done.set()
        with patch.object(owner, "_claim_lock", ClaimProbe()), patch.object(BasicReadSource, "__init__", new=paused_init):
            reader = threading.Thread(target=read)
            reader.start()
            self.assertTrue(checked.wait(5))
            closer = threading.Thread(target=close)
            closer.start()
            self.assertTrue(close_attempt.wait(5))
            self.assertFalse(owner._closed)
            self.assertIn(owner, pager._owners)
            continue_init.set()
            reader.join(timeout=5); closer.join(timeout=5)
            self.assertFalse(reader.is_alive()); self.assertFalse(closer.is_alive())
        self.assertEqual(reader_errors, [])
        self.assertEqual(len(close_errors), 1)
        self.assertIsInstance(close_errors[0], BasicOwnerCleanupPending)
        self.assertFalse(owner._closed)
        self.assertIsNone(owner._active_source)


if __name__ == "__main__": unittest.main()
