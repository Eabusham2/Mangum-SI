"""Tiny real paged memories + native operators, never a brain constructor."""
from __future__ import annotations

from contextlib import ExitStack
import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import test_ultra_substrate_mutation as fixture


torch, P = fixture.torch, fixture.P
PACKAGE = fixture.fixture.PACKAGE
G = importlib.import_module(PACKAGE + ".ultra_substrate_mutation_group")
A = importlib.import_module(PACKAGE + ".ultra_slow_state_snapshot")
O = importlib.import_module(PACKAGE + ".optimizers")
R = importlib.import_module(PACKAGE + ".recent_token_activity")
F = importlib.import_module(PACKAGE + ".ultra_native_fingerprint")


class UltraMemoryGroupCases(unittest.TestCase):
    setUp = fixture.UltraSubstrateMutationCases.setUp
    host = fixture.UltraSubstrateMutationCases.host
    memory = fixture.UltraSubstrateMutationCases.memory
    dirty = fixture.UltraSubstrateMutationCases.dirty

    def source(self, host):
        # The full-neural participant needs the actual guarded native router,
        # not the simpler host inventory fixture's unregistered LIF buffer.
        native, spiking = fixture.fixture.N, fixture.fixture.S
        root = torch.nn.Module(); root.decoder = torch.nn.Module()
        root.decoder.embedding = native.PackedAdaptiveTernaryEmbedding(4, 2)
        root.decoder.projection = native.PackedAdaptiveBitLinear(2, 2)
        root.decoder._ultra_cortical_region = host.backend.construct_cortical_region(2)
        root.memory_bridge, root.idea_adapter = native.PackedAdaptiveBitLinear(2, 2), native.PackedAdaptiveBitLinear(2, 2)
        root.router = spiking.AssociativeSpikingRouter(2, 2)
        root.liquid, root.modalities = torch.nn.Sequential(native.PackedAdaptiveBitLinear(2, 2)), torch.nn.Sequential(native.PackedAdaptiveBitLinear(2, 2))
        root.memory = fixture.fixture.NC.construct_native_substrate(fixture.fixture.V.NeuralSubstrate, (16,), {"seed": 41})
        return root

    def cleanup(self):
        try:
            for snapshot in reversed(getattr(self, "joint", ())):
                if snapshot.memories is not None and not (snapshot.memories.restored or snapshot.memories.accepted):
                    snapshot.restore(snapshot.brain)
                snapshot.retry_cleanup(); snapshot.close()
            for group in reversed(getattr(self, "groups", ())):
                if group.closed: continue
                if group._active and not (group.restored or group.accepted):
                    with group.fence("test-recovery") as capability: group.publication_plan(capability).apply()
                group.close()
        finally: fixture.fixture.UltraNativeBrainHostTests.cleanup(self)

    def group(self, memories, reserve):
        group = G.UltraMemoryMutationGroup(memories, self.directory / "group-beforeimages", reserve_spill=reserve)
        if not hasattr(self, "groups"): self.groups = []
        self.groups.append(group)
        return group

    def test_all_peers_fenced_before_first_admission_and_all_roots_publish_before_cleanup(self):
        host, root, left = self.memory()
        _other, other_root, right = self.memory()
        group = self.group((left, right), host.resources.reserve_spill)
        originals = tuple(P._full_digest(owner) for owner in group.memories)
        acquire, calls = type(left.resources).acquire, []
        def observe(resources, size, purpose):
            if "beforeimage" in purpose:
                for owner in group.memories:
                    with self.assertRaises(RuntimeError): owner.neurons.edit_by_id("a", lambda row: row.update(exposures=100))
                    with self.assertRaises(RuntimeError): owner.clear_attention_activity(20)
                calls.append(purpose)
            return acquire(resources, size, purpose)
        with group.fence("test-capture") as capability, patch.object(type(left.resources), "acquire", new=observe):
            group.capture_fenced(capability)
        group.activate()
        self.assertTrue(calls)
        self.dirty(left); self.dirty(right)
        dirty = tuple(owner._paged_authority for owner in group.memories)
        release, retired = type(dirty[0]).release, []
        def observe_release(bundle):
            if any(bundle is value for value in dirty):
                self.assertTrue(all(owner._paged_authority is not old for owner, old in zip(group.memories, dirty)))
                for owner in group.memories:
                    with self.assertRaises(RuntimeError): owner.neurons.edit_by_id("a", lambda row: row.update(exposures=100))
                retired.append(bundle)
            return release(bundle)
        with group.fence("test-restore") as capability:
            plan = group.publication_plan(capability)
            with patch.object(type(left.resources), "acquire", side_effect=AssertionError("rollback admitted new RAM")):
                plan.apply()
            with patch.object(type(dirty[0]), "release", new=observe_release): group.retry_cleanup()
        self.assertEqual(len(retired), 2)
        self.assertEqual(tuple(P._full_digest(owner) for owner in group.memories), originals)
        self.assertIs(root.memory, left); self.assertIs(other_root.memory, right)

    def test_refused_later_beforeimage_keeps_both_sources_and_retires_earlier_candidate(self):
        host, _root, left = self.memory()
        _other, _other_root, right = self.memory()
        group = self.group((left, right), host.resources.reserve_spill)
        originals = tuple(P._full_digest(owner) for owner in group.memories)
        acquire, seen = type(left.resources).acquire, []
        def refuse(resources, size, purpose):
            if "retained rollback metadata" in purpose:
                seen.append(True)
                if len(seen) == 2: raise MemoryError("later beforeimage quota refused")
            return acquire(resources, size, purpose)
        with group.fence("test-refusal") as capability, patch.object(type(left.resources), "acquire", new=refuse):
            with self.assertRaisesRegex(MemoryError, "later beforeimage"): group.capture_fenced(capability)
        self.assertEqual(tuple(P._full_digest(owner) for owner in group.memories), originals)
        self.assertTrue(all(owner.__dict__.get("_ultra_mutation_snapshot") is None for owner in group.memories))

    def joint_scope(self):
        host, root, memory = self.memory()
        root.decoder.expert_count = 0
        modules = {name: getattr(root, name) for name in ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities")}
        brain = SimpleNamespace(**modules, memory=memory, _ultra_native_host=host, _connected_regions=None,
            _optimizer=O.PackedOnlyOptimizer(), _optimizer_offloaded=False, _optimizer_scratch_pointer=None,
            slow_anchors={}, slow_importance={}, counters={"training_steps": 0}, novelty_streak=0, growth_pause=None,
            recent_token_context=[], recent_token_activity=R.RecentTokenActivity(), current_context={"tokenCount": 0})
        group = self.group((memory,), host.resources.reserve_spill)
        domain = host.result.registry_domain
        before, learned = P._full_digest(memory), F.ultra_native_checksum(tuple(modules.values()))
        self.joint = []
        return host, root, memory, modules, brain, group, domain, before, learned

    def test_joint_neural_and_memory_prepaid_restore_has_no_new_admission_or_replacement_source(self):
        host, root, memory, modules, brain, group, domain, before, learned = self.joint_scope()
        with domain.slow_transaction():
            snapshot = A.UltraSlowStateSnapshot.capture(brain, modules=modules, resources=host.resources.hooks(),
                prepay_restore=True, _fast_memories=group)
            self.joint.append(snapshot)
            root.memory_bridge.owner.learn_from_gradient(torch.ones(1, 2), torch.full((1, 2), -200.))
            self.dirty(memory)
            brain.counters["training_steps"] = 9
            with patch.object(type(memory.resources), "acquire", side_effect=AssertionError("recovery admitted RAM")), \
                    patch.object(host.resources.policy, "reserve_spill", side_effect=AssertionError("recovery admitted disk")):
                snapshot.restore(brain)
        self.assertTrue(snapshot.recovery_restored)
        self.assertTrue(group.restored)
        self.assertTrue(snapshot.inventory()["fastSubstrateIncluded"])
        self.assertEqual(P._full_digest(memory), before)
        self.assertEqual(F.ultra_native_checksum(tuple(modules.values())), learned)
        self.assertEqual(brain.counters["training_steps"], 0)
        self.assertIs(root.memory, memory)

    def test_joint_publication_failure_rolls_all_fields_back_and_retains_actual_recovery_writer(self):
        host, root, memory, modules, brain, group, domain, before, learned = self.joint_scope()
        with domain.slow_transaction():
            snapshot = A.UltraSlowStateSnapshot.capture(brain, modules=modules, resources=host.resources.hooks(),
                prepay_restore=True, _fast_memories=group)
            self.joint.append(snapshot)
            root.memory_bridge.owner.learn_from_gradient(torch.ones(1, 2), torch.full((1, 2), -200.))
            self.dirty(memory)
            dirty = memory._paged_authority
            apply = A._SlowPublication.apply
            def fail_after_swap(plan):
                apply(plan)
                raise OSError("inert joint publication acknowledgement failure")
            with patch.object(A._SlowPublication, "apply", new=fail_after_swap):
                with self.assertRaisesRegex(OSError, "joint publication"): snapshot.restore(brain)
            self.assertIs(memory._paged_authority, dirty)
            self.assertFalse(group.restored)
            self.assertFalse(snapshot.recovery_restored)
            with self.assertRaises(Exception):
                with domain.execution_read(kind="must-wait-for-recovery"): pass
            with self.assertRaises(RuntimeError): memory.clear_attention_activity(7)
            with patch.object(type(memory.resources), "acquire", side_effect=AssertionError("retry admitted RAM")):
                snapshot.resume_recovery()
        self.assertTrue(snapshot.recovery_restored)
        self.assertTrue(group.restored)
        self.assertEqual(P._full_digest(memory), before)
        self.assertEqual(F.ultra_native_checksum(tuple(modules.values())), learned)
        self.assertFalse(domain.execution_status()["recoveryRequired"])


if __name__ == "__main__": unittest.main()
