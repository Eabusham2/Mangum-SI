"""Real private quota for CPU feature restore; no decoder or brain objects."""
import gc
import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


PACKAGE = "owned_feature_retirement_fixture"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine/omni_core")]
sys.modules[PACKAGE] = package
F = importlib.import_module(PACKAGE + ".prefix_feature_bank")
C = importlib.import_module(PACKAGE + ".cached_activity_snapshot")
H = importlib.import_module(PACKAGE + ".generation_history")
O = importlib.import_module(PACKAGE + ".offload")
R = importlib.import_module(PACKAGE + ".shared_resource_ledger")
W = importlib.import_module(PACKAGE + ".working_attention_paging")


class FeatureRetirementCases(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="omni-owned-feature-retirement-"))).resolve()
        self.ledger = R.SharedResourceLedger(root / "quota.sqlite")
        self.policy = O.ResourcePolicy(root, shared_ledger=self.ledger, shared_resource_owner_id="feature-retirement",
            shared_storage_pool_bytes=16 << 20, execution_device="cpu")
        status = self.policy.status(fresh_memory_sample=True)
        if not status["ramAdmissionVerified"] or status["memoryPressure"]:
            self.skipTest("Real bounded quota is unavailable on this host")
        self.pager = W.WorkingAttentionPager(root / "pages", resource_policy=self.policy,
            resident_budget_bytes=0, scratch_budget_bytes=2 << 20, device_tile_budget_bytes=1 << 20, page_tokens=4)
        self.addCleanup(self.pager.close)
        self.bank = F.FeatureBank(self.pager, self.policy, 4, 4)
        self.addCleanup(self.bank.close)
        self.bank.append(0, torch.arange(16, dtype=torch.float32).reshape(1, 4, 4), None, None)
        self.before = self.ledger.status()["ramEscrowBytes"]

    def test_restore_owner_allocation_failure_cannot_leave_a_real_ram_reservation(self):
        original = self.policy.reserve_ram
        issued = []

        def reserve(amount, label):
            lease = original(amount, label)
            issued.append(lease)
            return lease

        failure = MemoryError("feature restore owner allocation denied")
        try:
            with patch.object(self.policy, "reserve_ram", side_effect=reserve), \
                    patch.object(H, "_HistoryPromise", side_effect=failure):
                with self.assertRaises(MemoryError) as caught:
                    self.bank.materialize()
            self.assertIs(caught.exception, failure)
            self.assertEqual(issued, [])
            self.assertEqual(self.ledger.status()["ramEscrowBytes"], self.before)
        finally:
            for lease in issued:
                lease.release()

    def test_original_restore_stop_outlives_a_refused_memory_release(self):
        original = self.policy.reserve_ram
        stop = InterruptedError("original saved CPU image Stop")
        refusal = OSError("materialized feature RAM acknowledgement refused")
        releases = []

        def reserve(amount, label):
            lease = original(amount, label)
            if label == "pure prefix complete CPU feature materialization":
                releases.append((lease, lease.release))
                def fail(): raise refusal
                lease.release = fail
            return lease

        try:
            with patch.object(self.policy, "reserve_ram", side_effect=reserve), \
                    patch.object(self.pager, "reserve_owned_spill", side_effect=stop):
                with self.assertRaises(InterruptedError) as caught:
                    self.bank.materialize()
            self.assertIs(caught.exception, stop)
            self.assertIs(stop.cleanup_error.operation_error, refusal)
            self.assertGreater(self.ledger.status()["ramEscrowBytes"], self.before)
            [(lease, real_release)] = releases
            lease.release = real_release
            stop.activity_retirement_owner.close()
            self.assertEqual(self.ledger.status()["ramEscrowBytes"], self.before)
            self.assertTrue(self.bank.complete())  # The admitted source still belongs to the bank.
        finally:
            for lease, release in releases:
                lease.release = release
                lease.release()
            H.retry_generation_history_cleanup()

    def test_live_delivery_stop_retires_unpublished_data_but_keeps_the_exact_ack(self):
        result = self.bank.materialize()
        fork = C.CacheFork(result)
        lease = self.policy.reserve_ram(1024, "exact prefix COW cache containers")
        fork.leases.append(lease)
        token = lease._lease.token
        owner = types.SimpleNamespace(resource_policy=self.policy)
        scope = types.SimpleNamespace(brain=owner)
        stop = InterruptedError("Stop at original release acknowledgement")
        release = self.ledger.release
        acknowledgements = []

        def observed(actual):
            value = release(actual)
            if actual == token:
                acknowledgements.append(actual)
                raise stop
            return value

        try:
            with patch.object(self.ledger, "release", side_effect=observed):
                with self.assertRaises(InterruptedError) as interrupted:
                    F.common._settle_prefix_delivery(scope, fork)
                self.assertIs(interrupted.exception, stop)
                self.assertEqual(acknowledgements, [token])
                self.assertEqual(owner._exact_prefix_retirements, [fork])
                self.assertEqual(fork.leases, [lease])
                self.assertIsNone(fork.cache)
                self.assertIsNone(result.promise)
                self.assertFalse(result.rows)
            fork.close()
            self.assertTrue(fork.closed)
            self.assertFalse(fork.leases)
        finally:
            stop.__traceback__ = None
            fork.close()
            result.close()
            H.retry_generation_history_cleanup()

    def test_deferred_data_stop_and_code_refusal_attempt_each_original_owner_once(self):
        common = F.common
        brain = types.SimpleNamespace(resource_policy=self.policy)
        scope = common.ExactPrefixRequest(brain)
        code = common.PrefixCodeMetadataOwner(self.policy)
        data_lease = self.policy.reserve_ram(1024, "prefix test data retirement")
        code_lease = self.policy.reserve_ram(1024, "prefix test independent code retirement")
        data_owner = common._PrefixEntry(None, None, None, None, None, [data_lease])
        code_owner = common._PrefixCodeMetadata(code_lease)
        scope.entry, code.code_metadata = data_owner, code_owner
        data_token, code_token = (lease._lease.token for lease in (data_lease, code_lease))
        stop = InterruptedError("Stop in original deferred data ACK")
        refusal = OSError("independent deferred code ACK refused")
        marker = stop.retirement_owner = object()
        calls, release = [], self.ledger.release

        def observe(actual):
            if actual in (data_token, code_token):
                calls.append(actual)
                self.assertFalse(common.reclaim_optional_prefixes(self.policy))
                self.assertFalse(common._prepare_prefix_delivery(scope, types.SimpleNamespace()))
                raise stop if actual == data_token else refusal
            return release(actual)

        @common.optional_prefix_work
        def publish():
            self.assertFalse(common.reclaim_optional_prefixes(self.policy))
            code.reclaim_requested = True
            common._prepare_prefix_delivery(scope, types.SimpleNamespace(pager=self.pager))

        token = common._REQUEST.set(scope)
        try:
            with code.activate(), patch.object(self.ledger, "release", side_effect=observe):
                with self.assertRaises(InterruptedError) as interrupted:
                    publish()
            self.assertIs(interrupted.exception, stop)
            self.assertIs(stop.retirement_owner, marker)
            self.assertIs(stop.cleanup_error, refusal)
            self.assertEqual(calls, [data_token, code_token])
            self.assertEqual(brain._exact_prefix_retirements, [data_owner])
            self.assertEqual(code.retirements, [code_owner])
            self.assertEqual(scope.hits, 0)
            self.assertFalse(scope.reclaim_requested or code.reclaim_requested)
            with self.ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM leases WHERE token IN (?,?)",
                    (data_token, code_token)).fetchone(), (2,))
            data_owner.close()
            code_owner.close()
            with self.ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM leases WHERE token IN (?,?)",
                    (data_token, code_token)).fetchone(), (0,))
        finally:
            common._REQUEST.reset(token)
            scope.close()
            code.close()
            data_owner.close()
            code_owner.close()
            stop.__traceback__ = refusal.__traceback__ = None

    def test_connected_disk_scratch_ack_keeps_exact_stop_and_one_real_retry_owner(self):
        codec = importlib.import_module(PACKAGE + ".connected_prefix_codec")
        brain = types.SimpleNamespace(resource_policy=self.policy)
        stage = codec.DecodedStage(types.SimpleNamespace(brain=brain, policy=self.policy, state=lambda value: value))
        closed = []
        stage.cache, stage.outputs = types.SimpleNamespace(close=lambda: closed.append(True)), (torch.ones(1),)
        stage.decoder.tensor(dict(dtype="float32", shape=(2,), endianness="little", data=bytes(8)))
        owner = stage.decoder.owners[-1].promise
        token = owner.lease._lease.token
        release = self.ledger.release
        stop = InterruptedError("exact Stop on durable decoded scratch release")
        attempts = []

        def observe(actual):
            if actual == token:
                attempts.append(actual)
                raise stop
            return release(actual)

        try:
            with patch.object(self.ledger, "release", side_effect=observe):
                with self.assertRaises(InterruptedError) as error:
                    stage.prepare_delivery()
                self.assertIs(error.exception, stop)
                self.assertIsNone(stage._prepared)
                stage.close()
                self.assertEqual(attempts, [token])
            self.assertEqual(closed, [True])
            self.assertIs(stop.retirement_owner, owner)
            [retry] = brain._exact_prefix_retirements
            retry.close()
            H.retry_generation_history_cleanup()
            self.policy.status(fresh_memory_sample=True)
            with self.ledger._transaction() as db:
                self.assertIsNone(db.execute("SELECT token FROM leases WHERE token=?", (token,)).fetchone())
        finally:
            stage.close()
            for retry in getattr(brain, "_exact_prefix_retirements", ()): retry.close()
            stop.__traceback__ = None

    def test_store_borrow_retirement_does_not_replace_original_stop(self):
        disk = importlib.import_module(PACKAGE + ".persistent_prefix_reuse")
        stop, cleanup = InterruptedError("Store read stopped"), InterruptedError("deferred Store release stopped")
        def retire(): raise cleanup
        bank = types.SimpleNamespace(busy=1, revoked=False, retire=retire)
        read = disk.RecordRead(None, bank, types.SimpleNamespace(setup_ns=0), {"computeNs": 1, "body": {}}, None)
        try:
            with self.assertRaises(InterruptedError) as result:
                with read:
                    bank.revoked = True
                    raise stop
            self.assertIs(result.exception, stop)
            self.assertIs(stop.cleanup_error, cleanup)
            self.assertIsNone(read.bank)
            self.assertEqual(bank.busy, 0)
        finally:
            stop.__traceback__ = cleanup.__traceback__ = None

    def test_small_copy_stages_its_owner_before_requesting_real_ram(self):
        original = self.policy.reserve_ram
        issued = []
        failure = MemoryError("small prefix copy owner allocation denied")
        ops = types.SimpleNamespace(policy=self.policy)

        def reserve(amount, label):
            lease = original(amount, label)
            issued.append(lease)
            return lease

        try:
            with patch.object(self.policy, "reserve_ram", side_effect=reserve), \
                    patch.object(H, "_HistoryPromise", side_effect=failure):
                with self.assertRaises(MemoryError) as caught:
                    F.common.NativePrefixOps.copy_tensor(ops, torch.arange(32))
            self.assertIs(caught.exception, failure)
            self.assertEqual(issued, [])
            self.assertEqual(self.ledger.status()["ramEscrowBytes"], self.before)
        finally:
            for lease in issued: lease.release()

    def test_small_copy_stop_keeps_its_real_ram_charged_while_a_view_lives(self):
        original = self.policy.reserve_ram
        original_clone = torch.Tensor.clone
        source = torch.arange(64, dtype=torch.int64)
        stop = InterruptedError("small copy allocation acknowledgement interrupted")
        issued, views, retired = [], [], []
        ops = types.SimpleNamespace(policy=self.policy)

        def clone(tensor, *args, **kwargs):
            value = original_clone(tensor, *args, **kwargs)
            if tensor.data_ptr() == source.data_ptr(): views.append(value.detach()[1:])
            return value

        def reserve(amount, label):
            lease = original(amount, label)
            release = lease.release
            assert label == "exact prefix owned small tensor"
            issued.append((lease, release))
            def interrupted(_size): raise stop
            def track():
                retired.append(lease)
                return release()
            lease.mark_allocated = interrupted
            lease.release = track
            return lease

        try:
            with patch.object(self.policy, "reserve_ram", side_effect=reserve), \
                    patch.object(torch.Tensor, "clone", new=clone):
                with self.assertRaises(InterruptedError) as caught:
                    F.common.NativePrefixOps.copy_tensor(ops, source)
            self.assertIs(caught.exception, stop)
            self.assertEqual(len(views), 1)
            self.assertTrue(torch.equal(views[0], source[1:]))
            H.retry_generation_history_cleanup()
            self.assertEqual(retired, [])
            self.assertEqual(self.ledger.status()["ramEscrowBytes"], self.before + source.numel()*source.element_size())
            views.clear()
            gc.collect()
            H.retry_generation_history_cleanup()
            self.assertEqual(retired, [issued[0][0]])
            self.assertEqual(self.ledger.status()["ramEscrowBytes"], self.before)
        finally:
            views.clear()
            for lease, release in issued:
                lease.release = release
                lease.release()
            H.retry_generation_history_cleanup()

    def test_small_copy_preserves_clone_stop_when_the_real_ram_release_refuses(self):
        original = self.policy.reserve_ram
        stop = InterruptedError("original small prefix copy Stop")
        refusal = OSError("small prefix reservation release refused")
        issued = []
        ops = types.SimpleNamespace(policy=self.policy)

        def reserve(amount, label):
            lease = original(amount, label)
            issued.append((lease, lease.release))
            def fail(): raise refusal
            lease.release = fail
            return lease

        try:
            with patch.object(self.policy, "reserve_ram", side_effect=reserve), \
                    patch.object(torch.Tensor, "clone", side_effect=stop):
                with self.assertRaises(InterruptedError) as caught:
                    F.common.NativePrefixOps.copy_tensor(ops, torch.arange(32))
            self.assertIs(caught.exception, stop)
            self.assertIs(stop.cleanup_error.operation_error, refusal)
            self.assertGreater(self.ledger.status()["ramEscrowBytes"], self.before)
            [(lease, release)] = issued
            self.assertIs(stop.retirement_owner.lease, lease)
            lease.release = release
            H.retry_generation_history_cleanup()
            self.assertEqual(self.ledger.status()["ramEscrowBytes"], self.before)
        finally:
            for lease, release in issued:
                lease.release = release
                lease.release()
            H.retry_generation_history_cleanup()


if __name__ == "__main__":
    unittest.main()
