"""ONE NEW resource-envelope case, not a repeat of six semantic cases.

Reuse setup/helpers ONLY from the frozen Norm4 fixture. Original backing,
actual MSS-fresh owners and a live issued COW namespace coexist. This is tiny
numeric component learning/resource custody, not a model/corpus/load/quality
or production physical allocator-isolation claim. Never run on moving Conv5.
"""
from contextlib import ExitStack
import gc
import json
from unittest.mock import patch
import unittest

import torch

import test_basic_gains as _fixture_basic_gains
from omni_core import basic_gains as V, basic_native_state as C
from omni_core.basic_learning import basic_packed_online_step
from omni_core.basic_packed_owner import BasicOwnerCleanupPending
from omni_core.basic_training_namespace import BasicTrainingNamespace


class BasicGainEnvelopeCases(unittest.TestCase):
    # No inheritance/alias of any old test method; exactly ONE new selector.
    setUpClass = classmethod(_fixture_basic_gains.BasicGainCases.setUpClass.__func__)
    retire_native = classmethod(_fixture_basic_gains.BasicGainCases.retire_native.__func__)
    setUp, retire = _fixture_basic_gains.BasicGainCases.setUp, _fixture_basic_gains.BasicGainCases.retire
    pager, activity, born = _fixture_basic_gains.BasicGainCases.pager, _fixture_basic_gains.BasicGainCases.activity, _fixture_basic_gains.BasicGainCases.born
    raw, delta, save = staticmethod(_fixture_basic_gains.BasicGainCases.raw), _fixture_basic_gains.BasicGainCases.delta, _fixture_basic_gains.BasicGainCases.save

    def test_original_restored_private_overlap_strided_stats_aliases_and_exact_ack_envelope(self):
        domain, (norm, scalar) = self.born("envelope-original")
        store, replay, pointer = self.save(domain, "envelope-saved")
        target = C.restore_basic_component(store, pointer, self.pager("envelope-restored"), replay,
            self.directory / "envelope-restored-engine", kernel_directory=self.native)
        self.domains.append(target); self.activity(target, "envelope-restored-activity")
        restored = target._nodes[V.require_basic_gain(norm)[0].module_name]
        self.assertIsNot(restored.gain_owner, norm.gain_owner)
        self.assertEqual(restored.gain_owner._digests(), norm.gain_owner._digests())
        source_rng, restored_rng = domain._rng_state(), target._rng_state()
        x = (torch.arange(2 * 3 * 137, dtype=torch.float32).view(2, 137, 3).transpose(1, 2) / 173 - 1).requires_grad_()
        dy = torch.arange(2 * 3 * 137, dtype=torch.float32).view(2, 137, 3).transpose(1, 2) / 239 - .5
        self.assertFalse(x.is_contiguous()); self.assertFalse(dy.is_contiguous())
        with torch.no_grad(): original_output = norm(x.detach())
        original_promise = norm.gain_owner._outputs[-1]
        original_token = original_promise.lease._lease.token
        original_alias = original_output[..., :1]; original_output = None

        namespace = BasicTrainingNamespace.prepare(domain, self.directory / "envelope-private", cancelled=lambda: False)
        self.namespaces.append(namespace)
        private = namespace.private_domain
        self.assertIsNot(private.pager, domain.pager)
        # Actual original U8 storage survives under namespace custody while
        # the SAME original module objects point to their real private pages.
        original_storage = next(record[3][0][1] for record in namespace._records if record[1] is norm.gain_owner)
        self.assertNotEqual(original_storage.untyped_storage()._cdata, norm.gain_owner._basic_codes.untyped_storage()._cdata)
        with torch.no_grad():
            reader = V.BasicGainReadSource.prepare(restored, x.detach())
            restored_output = reader.compute()
        restored_promise = restored.gain_owner._outputs[-1]
        restored_token = restored_promise.lease._lease.token
        restored_alias = restored_output[..., :1]; restored_output = None
        release, lost = reader._lease.release, []
        def lost_ack():
            release()
            if not lost: lost.append(True); raise RuntimeError("envelope actual Source release return ACK lost")
        with patch.object(reader._lease, "release", side_effect=lost_ack), self.assertRaises(BasicOwnerCleanupPending): reader.close()
        self.assertIs(restored.gain_owner._active_source, reader)
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("same-owner ACK retry cannot admit")):
            reader.close()
        self.assertIsNone(restored.gain_owner._active_source)

        def require_rows(*tokens):
            with self.ledger._transaction() as db:
                rows = {row[0]: row[1:] for row in db.execute("SELECT token,owner,kind,bytes,state,pid,session FROM leases WHERE kind='ram'")}
            for token in tokens:
                self.assertIn(token, rows)
                owner, kind, amount, state, pid, session = rows[token]
                self.assertEqual((owner, kind, pid, session), (self.policy.shared_resource_owner_id, "ram", self.ledger.pid, self.ledger.session))
                self.assertEqual(state, "pending"); self.assertGreater(amount, 0)
            return rows

        observed, allocate = [], torch.empty
        def allocation(*args, **kwargs):
            current = norm.gain_owner._active_source
            if (type(current) is V.BasicGainReadSource and current.gradient is not None
                    and kwargs.get("dtype") == torch.float64):
                self.assertIs(current.step.domain, private)
                self.assertEqual(tuple(args[0]), (6,))
                token = current._lease._lease.token
                rows = require_rows(original_token, restored_token, token)
                self.assertGreaterEqual(rows[token][2], 6 * 8 + 128 * 4 + 160)
                self.assertIsNotNone(private._batch_snapshot)
                observed.append({"originalOutputToken": original_token, "restoredOutputToken": restored_token,
                    "liveStatsSourceToken": token, "heldRamRows": len(rows), "statsBytes": 48})
            return allocate(*args, **kwargs)

        with patch.object(torch, "empty", side_effect=allocation):
            with basic_packed_online_step((private.root,), learning_rate=.04) as step:
                value, gain = norm(x), scalar()
                loss = (value * dy).sum() + gain * .25
                try:
                    loss.backward()
                    require_rows(original_token, restored_token)
                    self.assertIsNone(step.snapshot.outer_owner)
                    self.assertTrue(torch.isfinite(x.grad).all())
                finally: value = gain = loss = None; x.grad = None
        self.assertEqual(len(observed), 1)
        self.assertIsNone(private._learning_step); self.assertIsNone(private._batch_snapshot)
        require_rows(original_token, restored_token)
        namespace.close()
        self.assertTrue(torch.equal(source_rng, domain._rng_state()))
        self.assertTrue(torch.equal(restored_rng, target._rng_state()))
        # Both original and restored output aliases still own their complete
        # native storage, not just the one-channel Python view size.
        norm.gain_owner.retry_cleanup(); restored.gain_owner.retry_cleanup()
        rows = require_rows(original_token, restored_token)
        self.assertGreaterEqual(rows[original_token][2], 2 * 3 * 137 * 4 + 4096)
        original_alias = restored_alias = None
        gc.collect()
        norm.gain_owner.retry_cleanup(); restored.gain_owner.retry_cleanup()
        with self.ledger._transaction() as db:
            self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token IN (?,?)", (original_token, restored_token)).fetchone())
        status = self.ledger.status()
        self.assertLessEqual(status["physicalSpillUsageBytes"] + status["pendingSpillBytes"], 8 * 1024 ** 2)
        print("BASIC_GAIN_RESOURCE_ENVELOPE " + json.dumps({"simultaneousOriginalRestoredPrivate": True,
            "nativeNumericLearning": True, "originalReturnedAliasBytes": 2 * 3 * 137 * 4,
            "inverseRmsBytes": 48, "sourceReleaseAckRetries": len(lost), "statsAllocationObservations": observed,
            "physicalSpillUsageBytes": status["physicalSpillUsageBytes"], "pendingSpillBytes": status["pendingSpillBytes"],
            "sourceFallback": False, "wholeBrain": False}), flush=True)


if __name__ == "__main__": unittest.main()
