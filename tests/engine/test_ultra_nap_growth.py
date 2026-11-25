"""Real native26 receiving contacts on a constructor-free tiny decoder shell.

No Brain/OmniDecoder constructor, corpus, training, sampling, or saved-instance
load is used. Journal round trips are component evidence, not full reopen proof.
"""
from dataclasses import replace
import importlib
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from tests.engine import test_ultra_native_growth as F

N = importlib.import_module(F.PACKAGE + ".nap_memory")
J = importlib.import_module(F.PACKAGE + ".ultra_native_growth_journal")
H = importlib.import_module(F.PACKAGE + ".ultra_geometry_journal")
R = importlib.import_module(F.PACKAGE + ".nap_native_reset")


class UltraNapGrowthCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def setUp(self):
        self.ledger = F.Ledger()
        def source():
            root = F.source_fixture()
            root.primary.blocks.append(F.M.DecoderBlock(root.primary.config))
            root.primary.config.n_layers = 1
            return root
        self.built = F.F.build_ultra_native_tree(source(), owner_id="fixture:nap-growth", resources=self.ledger.hooks())
        self.addCleanup(self.built.close)
        self.decoder = self.built.module.primary

    def grow(self, level=0, interval=2, rank=2):
        with self.built.quiescent_growth():
            return F.G.grow_ultra_nap_expert(self.decoder, 0, level, interval=interval, rank=rank)

    def test_actual_registered_attachment_preserves_parent_and_zero_initial_function(self):
        ffn = self.decoder.blocks[0].feed_forward
        original_up, original_down = ffn.up, ffn.down
        originals = {owner: owner.generation_signature() for owner in self.built.owners}
        global_rng = torch.random.get_rng_state().clone()
        result = self.grow()
        self.assertIs(ffn.up, original_up); self.assertIs(ffn.down, original_down)
        self.assertEqual({owner: owner.generation_signature() for owner in originals}, originals)
        self.assertEqual(len(self.built.owners), len(originals) + 3)
        self.assertEqual(result["a"].matrix.shape, (2, 4))
        self.assertEqual(result["b"].matrix.shape, (4, 2))
        self.assertTrue(all(type(owner) is F.U.UltraTorchMatrixOwner for owner in (result["a"], result["b"])))
        activity = torch.tensor([[[1., 2., -1., .5]]])
        with torch.no_grad():
            self.assertTrue(torch.equal(N.apply_nap_memory(ffn, activity), activity))
        self.built.registry_domain._current()
        for module in ffn.nap_levels.modules():
            self.assertIs(module.__dict__[F.F.REGISTRY_DOMAIN], self.built.registry_domain)
        self.assertTrue(torch.equal(global_rng, torch.random.get_rng_state()))

    def test_later_expert_and_level_appends_keep_exact_existing_contact_identities(self):
        self.grow(); ffn = self.decoder.blocks[0].feed_forward
        chain, first_level = ffn.nap_levels, ffn.nap_levels[0]
        expert, route = first_level.experts[0], first_level.routes[0]
        second = self.grow(); later = self.grow(level=1, interval=8)
        self.assertIs(ffn.nap_levels, chain); self.assertIs(chain[0], first_level)
        self.assertIs(first_level.experts[0], expert); self.assertIs(first_level.routes[0], route)
        self.assertEqual((second["expert"], later["expert"]), (1, 0))
        self.assertEqual(F.G._nap_layout(self.decoder), {0: ((2, 2, 2), (8, 2, 1))})
        history = F.G.capture_growth_history(self.decoder)
        self.assertEqual(len(history["records"]), 3)
        for raw, record in zip(history["records"], self.built.registry_domain._growth_history):
            self.assertEqual(raw["napMemory"]["version"], 1)
            self.assertEqual(J.decode_record(raw), record)
        self.assertEqual(J.nap_history_layout(tuple(J.decode_record(raw) for raw in history["records"])),
            F.G._nap_layout(self.decoder))
        self.assertEqual(tuple(event.kind for event in self.built.registry_domain._geometry_history),
            ("nap-expert",) * 3)

    def test_invalid_append_frontiers_do_not_change_owned_topology_or_rng(self):
        self.grow()
        domain = self.built.registry_domain
        original = tuple((owner.owner_id, owner.generation_signature()) for owner in self.built.owners)
        rng, history = domain.generator.get_state().clone(), domain._growth_history
        for kwargs in ({"level": 2, "interval": 8}, {"level": 0, "interval": 4},
                       {"level": 1, "interval": 3}, {"rank": 5}, {"rank": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, RuntimeError)): self.grow(**kwargs)
        self.assertEqual(tuple((owner.owner_id, owner.generation_signature()) for owner in self.built.owners), original)
        self.assertEqual(domain._growth_history, history)
        self.assertTrue(torch.equal(domain.generator.get_state(), rng))
        domain._current()

    def test_resource_refusal_occurs_before_attachment(self):
        domain = self.built.registry_domain
        original, held, rng = self.built.owners, dict(self.ledger.held), domain.generator.get_state().clone()
        self.ledger.deny = "actual Nap A/B construction"
        try:
            with self.assertRaisesRegex(MemoryError, "injected growth admission"): self.grow()
        finally: self.ledger.deny = None
        self.assertIs(self.built.owners, original)
        self.assertNotIn("nap_levels", self.decoder.blocks[0].feed_forward._modules)
        self.assertEqual(self.ledger.held, held)
        self.assertTrue(torch.equal(domain.generator.get_state(), rng))

    def test_closed_journal_and_chronology_reject_inconsistent_receiving_memory(self):
        result = self.grow(); record = result["record"]
        encoded = J.encode_record(record)
        self.assertEqual(J.decode_record(encoded), record)
        event = H.GeometryEvent("nap-expert", 4, record)
        self.assertEqual(H.decode_event(H.encode_event(event, 0), 0), event)
        for changed in (replace(record, nap_memory=(1, 0, 2, 2, 0)),
                        replace(record, nap_memory=(0, 0, 2, 5, 0)),
                        replace(record, nap_memory=[0, 0, 2, 2, 0])):
            with self.subTest(changed=changed), self.assertRaises(ValueError): J.validate_record(changed)
        with self.assertRaisesRegex(ValueError, "ordered divisible"):
            J.nap_history_layout((replace(record, nap_memory=(0, 0, 2, 2, 1)),))
        changed = dict(encoded, napMemory={**encoded["napMemory"], "unowned": True})
        with self.assertRaises(ValueError): J.decode_record(changed)

    def test_reset_retains_registered_slot_and_owner_identity_and_clears_real_native_history(self):
        self.grow(); self.grow()
        domain = self.built.registry_domain
        level = self.decoder.blocks[0].feed_forward.nap_levels[0]
        expert, route = level.experts[1], level.routes[1]
        owners = expert.a.owner, expert.b.owner, route.owner
        with domain.execution_write(kind="learning"):
            for owner in owners:
                with owner._mutation("test-reset-history"):
                    owner._eligibility[0] = 1024
                    owner._row_stability[0] = 7
                    owner._pending_stability_events = 3
        before_rng = domain.generator.get_state().clone()
        history = domain._growth_history
        result = R.reset_ultra_nap_expert(self.decoder, 0, 0, 1)
        self.assertIs(level.experts[1], expert); self.assertIs(level.routes[1], route)
        self.assertEqual((expert.a.owner, expert.b.owner, route.owner), owners)
        self.assertEqual(level.active_indices(), (0,)); self.assertEqual(level.reset_count, 1)
        self.assertIs(domain._growth_history, history)
        self.assertFalse(torch.equal(domain.generator.get_state(), before_rng))
        for owner in owners:
            self.assertTrue(all(value == 0 for value in owner._eligibility))
            self.assertTrue(all(value == 0 for value in owner._row_stability))
            self.assertEqual(owner._pending_stability_events, 0)
        self.assertTrue(all(owners[1].matrix.contact(row, column).sign == 0
            for row in range(owners[1].matrix.rows) for column in range(owners[1].matrix.columns)))
        self.assertTrue(all(owners[2].matrix.contact(row, column).sign == 0
            for row in range(owners[2].matrix.rows) for column in range(owners[2].matrix.columns)))
        self.assertEqual(result["record"]["ownerEpochsAfter"], [value + 1 for value in result["record"]["ownerEpochsBefore"]])
        self.assertEqual(R.require_native_nap_reset_grant(result["resetGrant"], self.decoder, 0, 0, 1), owners)
        with self.assertRaises(TypeError):
            R.require_native_nap_reset_grant(result["record"], self.decoder, 0, 0, 1)
        domain._current()
        R.reset_ultra_nap_expert(self.decoder, 0, 0, 1, activate=True)
        self.assertEqual(level.active_indices(), (0, 1)); self.assertEqual(level.reset_count, 2)
        with self.assertRaisesRegex(RuntimeError, "superseded"):
            R.require_native_nap_reset_grant(result["resetGrant"], self.decoder, 0, 0, 1)

    def test_reset_resource_refusal_restores_native_bytes_rng_and_activation(self):
        self.grow(); self.grow()
        domain = self.built.registry_domain
        level = self.decoder.blocks[0].feed_forward.nap_levels[0]
        owners = level.experts[1].a.owner, level.experts[1].b.owner, level.routes[1].owner
        original = tuple(owner.get_extra_state() for owner in owners)
        rng, active = domain.generator.get_state().clone(), level.active_indices()
        self.ledger.deny = "native Nap contact reset candidate"
        try:
            with self.assertRaisesRegex(MemoryError, "injected growth admission"):
                R.reset_ultra_nap_expert(self.decoder, 0, 0, 1)
        finally: self.ledger.deny = None
        self.assertEqual(tuple(owner.get_extra_state() for owner in owners), original)
        self.assertTrue(torch.equal(domain.generator.get_state(), rng))
        self.assertEqual(level.active_indices(), active); self.assertEqual(level.reset_count, 0)
        domain._current()

    def test_existing_width_coordinate_plan_covers_added_contacts_without_reparenting(self):
        self.grow()
        layout = importlib.import_module(F.PACKAGE + ".ultra_native_width_layout")
        ffn = self.decoder.blocks[0].feed_forward
        level = ffn.nap_levels[0]; expert, route = level.experts[0], level.routes[0]
        plan = layout._Plan(self.built.module, {}, {})
        plan.feed_forward(ffn, "decoder.blocks.0.feed_forward", 4, 8,
            ffn.down.in_features, ffn.down.in_features * 2)
        coordinates = {value.path: value for value in plan.owners.values()}
        base = "decoder.blocks.0.feed_forward.nap_levels.0"
        self.assertEqual(coordinates[base + ".experts.0.a"].after, (2, 8))
        self.assertEqual(coordinates[base + ".experts.0.b"].after, (8, 2))
        self.assertEqual(coordinates[base + ".routes.0"].after, (1, 8))
        self.assertEqual(coordinates[base + ".experts.0.b"].initial_level, 0)
        self.assertEqual(coordinates[base + ".routes.0"].initial_level, 0)
        self.assertEqual({(id(target), name, old, new) for target, name, old, new in plan.attrs.values()},
            {(id(level), "width", 4, 8), (id(expert), "width", 4, 8)})
        self.assertEqual(level.width, 4); self.assertEqual(expert.width, 4)

    def test_paged_reset_uses_same_real_page_pool_and_preserves_native_owner_identity(self):
        temporary = tempfile.TemporaryDirectory(prefix="ultra-nap-paged-reset-")
        self.addCleanup(temporary.cleanup)
        pool = F.P.UltraPagePool(Path(temporary.name).resolve() / "pages", "nap:reset-pool", page_bytes=33,
            cache_bytes=99, resources=self.ledger.hooks())
        self.addCleanup(pool.close)
        backend = F.B.UltraNativeConstruction("nap:paged-reset", seed=7, resources=self.ledger.hooks(),
            page_pool=pool, auxiliary_budget_bytes=8192)
        self.addCleanup(backend.close)
        def source():
            root = F.source_fixture()
            root.primary.blocks.append(F.M.DecoderBlock(root.primary.config)); root.primary.config.n_layers = 1
            return root
        built = backend.build(source); self.addCleanup(built.close)
        decoder = built.module.primary
        with built.quiescent_growth():
            F.G.grow_ultra_nap_expert(decoder, 0, 0, interval=2, rank=2)
            F.G.grow_ultra_nap_expert(decoder, 0, 0, interval=2, rank=2)
        level = decoder.blocks[0].feed_forward.nap_levels[0]
        owners = level.experts[1].a.owner, level.experts[1].b.owner, level.routes[1].owner
        R.reset_ultra_nap_expert(decoder, 0, 0, 1)
        for owner in owners:
            self.assertIs(owner.paged_state_pool, pool)
            self.assertEqual(owner.activity_state_format, "paged-integer-v3")
            self.assertIn(owner, built.owners)
            owner.get_extra_state()  # Validates actual page/vector bindings.
        self.assertEqual(level.active_indices(), (0,))
        self.assertTrue(all(owners[1].matrix.contact(row, column).sign == 0
            for row in range(owners[1].matrix.rows) for column in range(owners[1].matrix.columns)))
        built.registry_domain._current()

    def test_permanent_base_zero_cannot_reset(self):
        self.grow()
        domain = self.built.registry_domain
        level = self.decoder.blocks[0].feed_forward.nap_levels[0]
        owners = level.experts[0].a.owner, level.experts[0].b.owner, level.routes[0].owner
        before = tuple(owner.generation_signature() for owner in owners)
        rng = domain.generator.get_state().clone()
        with self.assertRaisesRegex(ValueError, "permanent base 0"):
            R.reset_ultra_nap_expert(self.decoder, 0, 0, 0)
        self.assertEqual(tuple(owner.generation_signature() for owner in owners), before)
        self.assertTrue(torch.equal(domain.generator.get_state(), rng))
        self.assertEqual(level.active_indices(), (0,)); self.assertEqual(level.reset_count, 0)

    def test_append_activates_only_new_slot_and_refused_adoption_keeps_previous_mask(self):
        self.grow(); self.grow()
        R.reset_ultra_nap_expert(self.decoder, 0, 0, 1)
        domain = self.built.registry_domain
        level = self.decoder.blocks[0].feed_forward.nap_levels[0]
        self.assertEqual(level.active_indices(), (0,))
        rng, owners = domain.generator.get_state().clone(), self.built.owners
        self.ledger.deny = "atomic adopted subtree registries"
        try:
            with self.assertRaisesRegex(MemoryError, "injected growth admission"):
                self.grow()
        finally: self.ledger.deny = None
        self.assertEqual(level.active_indices(), (0,)); self.assertEqual(len(level.experts), 2)
        self.assertIs(self.built.owners, owners)
        self.assertTrue(torch.equal(domain.generator.get_state(), rng))
        result = self.grow()
        self.assertEqual(result["expert"], 2)
        self.assertEqual(level.active_indices(), (0, 2))
        self.assertEqual(level.reset_count, 1)
        domain._current()

    def test_native_view_and_signature_bind_actual_current_masks_and_cadence(self):
        self.grow(); self.grow()
        neural = importlib.import_module(F.PACKAGE + ".ultra_native_neural_state")
        root = self.built.module
        level = self.decoder.blocks[0].feed_forward.nap_levels[0]
        before = neural._inspect(root)
        rows = [row for row in before.views if row["type"] == "NapMemoryLevel"]
        self.assertTrue(rows)  # The native fixture intentionally has a second alias path.
        self.assertTrue(all(row["configuration"]["activeExperts"] == (0, 1) for row in rows))
        signature = neural._signature(before)
        R.reset_ultra_nap_expert(self.decoder, 0, 0, 1)
        after = neural._inspect(root)
        self.assertNotEqual(before.views, after.views)
        self.assertNotEqual(signature, neural._signature(before))
        self.assertEqual(after.nap_levels, (level,))
        saved = [row for row in after.views if row["type"] == "NapMemoryLevel"][0]["configuration"]
        self.assertEqual(saved["activeExperts"], (0,)); self.assertEqual(saved["resetCount"], 1)
        control_signature = neural._signature(after)
        level.observed_tokens += 1
        self.assertNotEqual(control_signature, neural._signature(after))
        level.observed_tokens -= 1

    def test_real_neural_component_checkpoint_requires_matching_saved_nap_view(self):
        self.grow(); self.grow()
        R.reset_ultra_nap_expert(self.decoder, 0, 0, 1)
        neural = importlib.import_module(F.PACKAGE + ".ultra_native_neural_state")
        storage = importlib.import_module(F.PACKAGE + ".ultra_state_store")
        temporary = tempfile.TemporaryDirectory(prefix="ultra-nap-view-checkpoint-")
        self.addCleanup(temporary.cleanup)
        store = storage.UltraStateStore(Path(temporary.name).resolve() / "state", "nap:component-state",
            chunk_bytes=4096, metadata_budget_bytes=2 * 1024 * 1024)
        self.addCleanup(store.close)
        adapter = neural.UltraNativeNeuralState(self.built.module, store, resources=self.ledger.hooks())
        self.addCleanup(adapter.close)
        level = self.decoder.blocks[0].feed_forward.nap_levels[0]
        receipt = adapter.save(0)
        state = store.load(receipt["pointer"], lazy=False)
        rows = [row for row in state["views"] if row["type"] == "NapMemoryLevel"]
        self.assertTrue(all(row["configuration"]["activeExperts"] == (0,) for row in rows))
        level.active_experts = (0, 1)
        with self.assertRaisesRegex(neural.UltraNativeNeuralStateError, "view configuration"):
            adapter.restore(receipt["pointer"])
        level.active_experts = (0,)
        adapter.restore(receipt["pointer"])
        self.assertEqual(level.active_indices(), (0,)); self.assertEqual(level.reset_count, 1)


if __name__ == "__main__": unittest.main()
