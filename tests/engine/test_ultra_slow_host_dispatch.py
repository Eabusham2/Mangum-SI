"""Actual AdaptiveBrain methods on constructor-free tiny native owners.

No AdaptiveBrain/OmniDecoder constructor, training folder, saved instance, UI,
provider or package is used. Imports execute the actual brain module including
its frozen-curriculum checks; this test never substitutes extracted methods.
"""
from __future__ import annotations

import importlib
import types
import unittest
from unittest.mock import patch

import torch

import test_ultra_slow_state_snapshot as F


BRAIN = importlib.import_module(F.PACKAGE + ".brain")
LIQUID = importlib.import_module(F.PACKAGE + ".liquid")


class ActualSlowHostCases(unittest.TestCase):
    setUp = F.UltraSlowCases.setUp
    cleanup = F.UltraSlowCases.cleanup
    neural = staticmethod(F.UltraSlowCases.neural)
    mutate = staticmethod(F.UltraSlowCases.mutate)

    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def actual(self, *, paged=False):
        pool = None
        if paged:
            pool = F.P.UltraPagePool(self.directory / "actual-host-pages", "actual:host", page_bytes=4096,
                cache_bytes=12288, resources=self.ledger.hooks()); self.pools.append(pool)
        backend = F.B.UltraNativeConstruction("actual:host-components", seed=17, resources=self.ledger.hooks(),
            page_pool=pool, auxiliary_budget_bytes=16384); self.backends.append(backend)
        def source():
            root = F.source()
            root.liquid = LIQUID.LiquidController(4)
            root.modalities = F.M.PackedAdaptiveBitLinear(4, 4)
            root.decoder.tool_route_head, root.decoder.action_argument_head = F.M.ToolRouteHead(4), F.M.ActionArgumentHead(4)
            root.decoder._ultra_cortical_region = backend.construct_cortical_region(1)
            root.decoder.blocks.append(F.M.DecoderBlock(root.decoder.config))
            return root
        result = backend.build(source); self.results.append(result)
        fixture = F.Host(result)
        brain = object.__new__(BRAIN.AdaptiveBrain)
        brain.__dict__.update(fixture.__dict__)
        brain.liquid, brain.modalities = result.module.liquid, result.module.modalities
        brain.config, brain.device = brain.decoder.config, torch.device("cpu")
        brain.resource_policy = types.SimpleNamespace(reserve_spill=lambda _size, _purpose: None)
        brain._live_paging_cache_directory = self.directory
        brain._configure_packed_stability()
        return brain, result

    def snapshot(self, brain):
        snapshot = brain._snapshot_slow_transaction_state()
        self.snapshots.append(snapshot)
        return snapshot

    def test_actual_snapshot_restore_dispatch_uses_complete_native_scope_before_legacy_rng_or_pager(self):
        brain, result = self.actual()
        brain.core_pager = types.SimpleNamespace(flush=lambda: self.fail("Ultra must not flush a legacy pager"))
        before = brain._slow_parameter_checksum()
        original_rng = torch.random.get_rng_state().clone()
        blocked = {"side_effect": AssertionError("global RNG must not enter Ultra integrity")}
        with patch.object(torch.random, "get_rng_state", **blocked), patch.object(torch.random, "set_rng_state", **blocked), \
             patch.object(torch.cuda, "get_rng_state_all", **blocked), patch.object(torch.cuda, "set_rng_state_all", **blocked):
            snapshot = self.snapshot(brain)
            self.assertEqual(snapshot["module_scope"], ("decoder", "memory_bridge", "idea_adapter", "liquid"))
            self.assertEqual(result.registry_domain.execution_status()["exclusiveKind"], "slow")
            self.mutate(brain, result.registry_domain)
            brain.decoder.tool_route_head.register_route("calendar", "read")
            brain.decoder.action_argument_head.register_route("calendar", "read")
            brain._restore_slow_transaction_state(snapshot)
            self.assertEqual(brain._slow_parameter_checksum(), before)
            F.A.UltraSlowStateSnapshot.finish_execution(snapshot)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), original_rng))
        self.assertEqual(brain.decoder.tool_route_head.route_keys.shape[0], 0)
        self.assertIsNone(result.registry_domain.execution_status()["exclusiveKind"])

    def test_actual_growth_dispatch_and_restore_use_same_pool_and_retained_module_identities(self):
        brain, result = self.actual(paged=True)
        brain.config.growth_patience = 1
        brain.novelty_streak = 0
        brain._allow_substrate_growth = lambda _size: True
        before, owners = brain._slow_parameter_checksum(), result.owners
        snapshot = self.snapshot(brain)
        self.assertTrue(brain._maybe_grow(1., torch.ones(4)))
        self.assertEqual(brain.decoder.expert_count, 1)
        self.assertTrue(all(owner.paged_state_pool is result.owners[0].paged_state_pool for owner in result.owners))
        brain._restore_slow_transaction_state(snapshot)
        self.assertEqual(result.owners, owners); self.assertEqual(brain.decoder.expert_count, 0)
        self.assertEqual(brain._slow_parameter_checksum(), before)
        snapshot.finish_execution()

    def test_actual_scope_rejects_unmapped_persistent_auxiliary_before_any_slow_side_effect(self):
        brain, result = self.actual()
        brain.liquid.register_buffer("unknown", torch.zeros(1))
        before = dict(self.ledger.held)
        with self.assertRaises(ValueError): brain._snapshot_slow_transaction_state()
        self.assertEqual(self.ledger.held, before)
        self.assertIsNone(result.registry_domain.execution_status()["exclusiveKind"])

    def test_actual_ingestion_guard_pauses_before_growth_and_preserves_original_source_and_novelty(self):
        brain, result = self.actual()
        brain.config.growth_patience = 1
        brain.ingestion_checkpoints = {"record": {"activeRecordWindowCursor": "retained", "windowOffset": 3}}
        before, streak = brain._slow_parameter_checksum(), brain.novelty_streak
        brain._allow_substrate_growth = lambda _size: self.fail("must not allocate before retained record guard")
        with self.assertRaises(F.H.NeuralStateResourcePause) as paused: brain._maybe_grow(1., torch.ones(4))
        self.assertTrue(paused.exception.status["deferred"])
        self.assertEqual(brain.ingestion_checkpoints["record"]["windowOffset"], 3)
        self.assertEqual(brain.novelty_streak, streak); self.assertEqual(brain._slow_parameter_checksum(), before)
        self.assertEqual(brain.decoder.expert_count, 0)


if __name__ == "__main__": unittest.main()
