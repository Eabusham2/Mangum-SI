"""Actual tiny multi-domain rollback; no brain/decoder ctor, load or corpus."""
from __future__ import annotations

from contextlib import ExitStack
import importlib
from types import SimpleNamespace
import unittest

from . import test_ultra_native_connected as fixture


torch = fixture.torch
A = importlib.import_module(fixture.PACKAGE + ".ultra_slow_state_snapshot")
O = importlib.import_module(fixture.PACKAGE + ".optimizers")
R = importlib.import_module(fixture.PACKAGE + ".recent_token_activity")


class ConnectedSlowCases(unittest.TestCase):
    setUp = fixture.UltraNativeConnectedTests.setUp
    backend = fixture.UltraNativeConnectedTests.backend
    parent = fixture.UltraNativeConnectedTests.parent
    compose = fixture.UltraNativeConnectedTests.compose

    def cleanup(self):
        self.ledger.deny = self.ledger.callback = self.ledger.release_failure = None
        for snapshot in reversed(getattr(self, "snapshots", ())): snapshot.retry_cleanup(); snapshot.close()
        fixture.UltraNativeConnectedTests.cleanup(self)

    def actual_scope(self):
        forest = self.compose((self.parent("slow:duplicate", "left", width=2), self.parent("slow:duplicate", "right", width=2)))
        modules = {name: getattr(forest.root, name) for name in ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities")}
        host = SimpleNamespace(**modules, _ultra_native_host=SimpleNamespace(result=forest),
            _connected_regions=SimpleNamespace(decoder=forest.decoder), _optimizer=O.PackedOnlyOptimizer(),
            _optimizer_offloaded=False, _optimizer_scratch_pointer=None, slow_anchors={}, slow_importance={},
            counters={"training_steps": 0}, novelty_streak=3, growth_pause=None,
            recent_token_context=[4, 8], recent_token_activity=R.RecentTokenActivity([{"tokenCount": 2, "afterimageId": "source"}]),
            current_context={"tokenCount": 2, "connectedTokenOwners": [{"regionPath": ["left"], "tokenCount": 2}]})
        self.snapshots = []
        return forest, host, modules

    def snapshot(self, forest, host, modules):
        snapshot = A.UltraSlowStateSnapshot.capture(host, modules=modules, resources=self.ledger.hooks(), allow_growth=True, prepay_restore=True)
        self.snapshots.append(snapshot)
        return snapshot

    def grow(self, forest):
        with forest.domain.quiescent_growth() as receipts:
            forest.decoder.grow_expert(torch.ones(4))
            forest._refresh_under_topology(receipts)

    def test_prepaid_all_domain_growth_and_learning_restore_without_new_resource_admission(self):
        forest, host, modules = self.actual_scope()
        before = forest.learned_checksum()
        original_ids = tuple((owner, forest.domain.qualified_address(owner)) for owner in forest.owners)
        rng = tuple(domain.generator.get_state().clone() for domain in forest.domain.domains)
        with ExitStack() as stack:
            for domain in forest.domain.domains: stack.enter_context(domain.slow_transaction())
            snapshot = self.snapshot(forest, host, modules)
            forest.root.memory_bridge.owner.learn_from_gradient(torch.ones(1, 64), torch.full((1, 4), -200.))
            self.grow(forest)
            host.counters["training_steps"] = 17
            self.assertEqual(forest.decoder.expert_count, 1)
            self.ledger.callback = lambda _purpose: (_ for _ in ()).throw(AssertionError("source recovery made a new resource admission"))
            snapshot.restore(host)
            self.ledger.callback = None
        self.assertTrue(snapshot.recovery_restored)
        self.assertEqual(forest.decoder.expert_count, 0)
        self.assertEqual(len(forest.decoder.experts), 0)
        self.assertEqual(forest.learned_checksum(), before)
        self.assertEqual(tuple((owner, forest.domain.qualified_address(owner)) for owner in forest.owners), original_ids)
        self.assertEqual(host.counters["training_steps"], 0)
        self.assertEqual(host.current_context["connectedTokenOwners"], [{"regionPath": ["left"], "tokenCount": 2}])
        for domain, expected in zip(forest.domain.domains, rng): self.assertTrue(torch.equal(domain.generator.get_state(), expected))
        self.assertTrue(fixture.R.ultra_generation_signature(forest.decoder))

    def test_refused_prepaid_connected_metadata_leaves_original_authority_and_charges_recoverable(self):
        forest, host, modules = self.actual_scope()
        before, held = forest.learned_checksum(), dict(self.ledger.held)
        self.ledger.deny = "prepaid replacement connected"
        with ExitStack() as stack:
            for domain in forest.domain.domains: stack.enter_context(domain.slow_transaction())
            with self.assertRaises(fixture.T.UltraTemporalPause): self.snapshot(forest, host, modules)
        self.ledger.deny = None
        self.assertEqual(forest.learned_checksum(), before)
        self.assertEqual(self.ledger.held, held)
        self.assertTrue(all(domain.execution_status()["exclusiveKind"] is None for domain in forest.domain.domains))

    def test_postpublication_composite_retirement_failure_keeps_committed_recovery_and_retry_owner(self):
        forest, host, modules = self.actual_scope()
        before = forest.learned_checksum()
        with ExitStack() as stack:
            for domain in forest.domain.domains: stack.enter_context(domain.slow_transaction())
            snapshot = self.snapshot(forest, host, modules)
            self.grow(forest)
            self.ledger.release_failure = "replacement qualified"
            with self.assertRaises(fixture.NS.UltraNativeNeuralCleanupError) as raised: snapshot.restore(host)
            self.assertTrue(snapshot.recovery_restored)
            self.assertTrue(raised.exception.committed)
            self.assertIs(raised.exception.retirement_owner, snapshot)
            self.ledger.release_failure = None
            snapshot.retry_cleanup()
        self.assertEqual(forest.learned_checksum(), before)
        self.assertEqual(forest.decoder.expert_count, 0)

    def test_nested_five_domain_restore_preserves_original_exchanges_and_rejects_admission_reentry(self):
        inner = self.compose((self.parent("nested-slow:duplicate", "old-left", width=2), self.parent("nested-slow:duplicate", "old-right", width=2)))
        component = fixture.D.UltraConnectedComponent("prior", ("prior:parent",), inner,
            inner.learned_checksum(), "a" * 64)
        outer = self.compose((fixture.J.UltraNativeParent(component, fixture._config(4), torch.zeros(1, 4)),
            self.parent("nested-slow:third", "new", width=2)))
        modules = {name: getattr(outer.root, name) for name in ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities")}
        host = SimpleNamespace(**modules, _ultra_native_host=SimpleNamespace(result=outer),
            _connected_regions=SimpleNamespace(decoder=outer.decoder), _optimizer=O.PackedOnlyOptimizer(),
            _optimizer_offloaded=False, _optimizer_scratch_pointer=None, slow_anchors={}, slow_importance={},
            counters={"training_steps": 0}, novelty_streak=0, growth_pause=None,
            recent_token_context=[], recent_token_activity=R.RecentTokenActivity(), current_context={"tokenCount": 0})
        self.snapshots = []
        before, old_exchange = outer.learned_checksum(), inner.decoder.cortical_exchange
        calls = []
        def callback(purpose):
            if "retained connected maps" in purpose:
                with self.assertRaises(RuntimeError): inner.owners[0].configure_packed_stability(enabled=True, strength=.025)
                calls.append(True)
        self.ledger.callback = callback
        with ExitStack() as stack:
            for domain in outer.domain.domains: stack.enter_context(domain.slow_transaction())
            snapshot = self.snapshot(outer, host, modules)
            self.ledger.callback = None
            with outer.domain.quiescent_growth() as receipts:
                outer.decoder.grow_expert(torch.ones(6))
                outer._refresh_under_topology(receipts)
            self.assertEqual(outer.decoder.expert_count, 1)
            snapshot.restore(host)
        self.assertTrue(calls)
        self.assertEqual(len(outer.domain.domains), 5)
        self.assertEqual(outer.decoder.expert_count, 0)
        self.assertIs(inner.decoder.cortical_exchange, old_exchange)
        self.assertEqual(outer.learned_checksum(), before)
        self.assertTrue(fixture.R.ultra_generation_signature(outer.decoder))


if __name__ == "__main__": unittest.main()
