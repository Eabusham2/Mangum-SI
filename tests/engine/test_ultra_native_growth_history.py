"""Exact interleaved growth replay over constructor-free native decoders."""
from __future__ import annotations

import copy
import importlib
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

import test_ultra_native_growth as F


PR = importlib.import_module(F.PACKAGE + ".ultra_private_restore")
H = importlib.import_module(F.PACKAGE + ".ultra_native_brain_host")
A = importlib.import_module(F.PACKAGE + ".ultra_native_topology")


class GrowthHistoryCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def setUp(self): self.ledger = F.Ledger()

    def fixture(self):
        with F.M.native_packed_initialization(torch.Generator(device="cpu").manual_seed(7)):
            source = F.source_fixture()
        source.decoder = source.primary
        result = F.F.build_ultra_native_tree(source, owner_id="fixture:journal", resources=self.ledger.hooks())
        self.addCleanup(result.close)
        return result, result.module.decoder

    def plan(self, result):
        # The real private custody methods run, but neither brain nor decoder
        # constructors execute. Only their exact tiny module owner is supplied.
        host = object.__new__(H.UltraNativeBrainHost)
        host.result = result
        pointer = F.S.StatePointer("fixture:journal", "gen-" + "0" * 32, 0, "0" * 64)
        plan = PR.verified_restore_plan(brain_id="fixture", engine_path=Path("/tmp/ultra-growth-history/engine"),
            config=SimpleNamespace(hardware_tier="ultra-workstation"), pointer=pointer)
        plan.host, plan.root, plan.brain, plan._constructed = host, result.module, SimpleNamespace(), True
        host.__dict__[PR._FIELD] = plan
        plan.brain.__dict__[PR._FIELD] = plan
        return plan

    def state(self, result):
        return {owner.owner_id: owner.get_extra_state() for owner in result.owners}

    def test_interleaved_exact_namespaces_constructor_counters_and_rng_rebuild_actual_owners(self):
        original, decoder = self.fixture()
        before_global = torch.get_rng_state().clone()
        with original.quiescent_growth():
            decoder.grow_expert(torch.tensor([1., -1., .01, 0.]))
            decoder.grow_depth(2)
            # Actual learning may advance the same PRIVATE RNG between growth
            # operations; replay does not infer this gap from adjacent records.
            torch.randint(0, 100, (7,), generator=original.registry_domain.generator)
            decoder.grow_expert()
            decoder.grow_depth(1)
        history = F.G.capture_growth_history(decoder)
        self.assertEqual([record["kind"] for record in history["records"]], ["expert", "depth", "expert", "depth"])
        self.assertEqual([record["constructorCounter"] for record in history["records"]], [4, 12, 4, 6])
        rebuilt, target = self.fixture()
        plan = self.plan(rebuilt)
        receipt = F.G.restore_growth_history(target, history, restore_plan=plan)
        self.assertTrue(receipt["exactNamespacesReplayed"])
        self.assertFalse(receipt["learnedNeuralStateRestored"])
        self.assertEqual(self.state(rebuilt), self.state(original))
        self.assertEqual(F.G.capture_growth_history(target), history)
        self.assertTrue(torch.equal(original.registry_domain.generator.get_state(), rebuilt.registry_domain.generator.get_state()))
        self.assertTrue(torch.equal(before_global, torch.get_rng_state()))
        self.assertIs(rebuilt.module.alias, target)
        with self.assertRaises(PR.UltraPrivateRestoreError): F.G.restore_growth_history(target, history, restore_plan=plan)

    def test_admission_failure_and_committed_cleanup_keep_journal_at_exact_canonical_boundary(self):
        result, decoder = self.fixture()
        empty = F.G.capture_growth_history(decoder)
        self.ledger.deny = "atomic adopted subtree registries"
        try:
            with result.quiescent_growth(), self.assertRaises(MemoryError): decoder.grow_expert()
        finally: self.ledger.deny = None
        self.assertEqual(F.G.capture_growth_history(decoder), empty)
        self.ledger.fail_release = "staged native expert source"
        try:
            with result.quiescent_growth(), self.assertRaises(F.C.UltraNativeCheckpointCleanupError) as caught:
                decoder.grow_expert()
            self.assertTrue(caught.exception.committed)
        finally: self.ledger.fail_release = None
        result.retry_cleanup()
        self.assertEqual(F.G.capture_growth_history(decoder)["constructionCounter"], 1)

    def test_all_closed_record_validation_precedes_first_growth_and_forged_custody_refuses(self):
        result, decoder = self.fixture()
        with result.quiescent_growth(): decoder.grow_expert(); decoder.grow_depth(1)
        valid = F.G.capture_growth_history(decoder)
        target_result, target = self.fixture()
        plan = self.plan(target_result)
        before = self.state(target_result)
        for mutation in (lambda value: value["records"][1].update(unexpected=True),
                         lambda value: value["records"][1].update(rngAfter="00"),
                         lambda value: value["records"][1].update(ordinal=0),
                         lambda value: value["records"][1]["geometry"].__setitem__(0, "not-an-integer"),
                         lambda value: value["records"][1].update(targetPath="other")):
            broken = copy.deepcopy(valid); mutation(broken)
            with self.assertRaises((ValueError, RuntimeError)):
                F.G.restore_growth_history(target, broken, restore_plan=plan)
            self.assertEqual(self.state(target_result), before)
            self.assertEqual((len(target.experts), len(target.blocks)), (0, 0))
        with self.assertRaises(ValueError): F.G.restore_growth_history(target, valid, restore_plan=True)
        self.assertEqual(self.state(target_result), before)

    def test_native_topology_anchor_restores_journal_prefix_and_private_counter_atomically(self):
        result, decoder = self.fixture()
        with result.quiescent_growth(): decoder.grow_expert()
        before = F.G.capture_growth_history(decoder)
        domain = result.registry_domain
        with domain.slow_transaction():
            anchor = A.UltraDomainTopologyAnchor.capture(domain, (decoder,))
            self.addCleanup(anchor.close)
            with result.quiescent_growth(): decoder.grow_depth(1); decoder.grow_expert()
            self.assertEqual(domain._growth_counter, 3)
            with domain._execution_gate.exclusive("restore"):
                with F.F._domain_learned_locks(domain), domain.registry_read():
                    stage = anchor.stage_restore()
                    publication = anchor.joint_publish_plan(stage)
                    publication.apply()
            domain.retry_cleanup()
            self.assertEqual(F.G.capture_growth_history(decoder), before)
            self.assertEqual(domain._growth_counter, 1)
            self.assertEqual((len(decoder.experts), len(decoder.blocks)), (1, 0))


if __name__ == "__main__": unittest.main()
