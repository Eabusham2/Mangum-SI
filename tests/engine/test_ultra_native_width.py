"""Actual native width exchanges over tiny existing component owners."""
import importlib
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import unittest

from . import test_ultra_native_width_layout as fixture

torch, W = fixture.torch, fixture.W
G = importlib.import_module(fixture.P + ".ultra_native_width")
J = importlib.import_module(fixture.P + ".ultra_geometry_journal")
N = importlib.import_module(fixture.P + ".ultra_native_neural_state")
R = importlib.import_module(fixture.P + ".ultra_native_cortical_runtime")
C = importlib.import_module(fixture.P + ".ultra_working_continuation")
T = importlib.import_module(fixture.P + ".ultra_native_geometry")
RG = importlib.import_module(fixture.P + ".ultra_native_router_geometry")
PR = importlib.import_module(fixture.P + ".ultra_private_restore")
HOST = importlib.import_module(fixture.P + ".ultra_native_brain_host")
STORE = importlib.import_module(fixture.P + ".ultra_state_store")
O = importlib.import_module(fixture.P + ".offload")
PAGER = importlib.import_module(fixture.P + ".working_attention_paging")
QUOTA = importlib.import_module(fixture.P + ".shared_resource_ledger")


class NativeWidthTransactionTests(unittest.TestCase):
    setUp = fixture.NativeWidthLayoutTests.setUp
    cleanup = fixture.NativeWidthLayoutTests.cleanup
    backend = fixture.NativeWidthLayoutTests.backend
    build = fixture.NativeWidthLayoutTests.build
    source = fixture.NativeWidthLayoutTests.source
    forest = fixture.NativeWidthLayoutTests.forest

    def apply(self, result, *, activity=False, cancelled=None):
        root, domain = result.module, result.registry_domain
        plan = W.plan_single_width(root, {"d_model": 4, "idea_dim": 4, "d_ff": 8, "n_heads": 2})
        brain = SimpleNamespace(decoder=root.decoder, config=root.decoder.config)
        with domain.quiescent_growth(cancelled=cancelled):
            return G._apply_owned_width(brain, ((domain, plan),), roots=(root,), activity=activity, cancelled=cancelled)

    def test_actual_six_root_width_transaction_keeps_original_owner_ids_and_complete_coordinates(self):
        result = self.forest()
        root, domain = result.module, result.registry_domain
        owners = tuple((id(owner), owner.owner_id) for owner in result.owners)
        source = root.decoder.blocks[0].attention.qkv.owner.matrix
        contacts = tuple(source.contact(row, col) for row in range(source.rows) for col in range(source.columns))
        controls = root.decoder._ultra_cortical_region.control_owner
        old_codes = tuple(controls.codes[role]["threshold"].tolist() for role in fixture.W.CORTICAL_ROLES)
        global_rng = torch.get_rng_state().clone()
        receipt = self.apply(result)
        self.assertEqual(tuple((id(owner), owner.owner_id) for owner in result.owners), owners)
        self.assertEqual(root.decoder.config.d_model, 4)
        self.assertEqual(root.router.idea_dim, 4)
        self.assertEqual(controls.width, 4)
        for role, before in zip(fixture.W.CORTICAL_ROLES, old_codes): self.assertEqual(controls.codes[role]["threshold"][:2].tolist(), before)
        actual = root.decoder.blocks[0].attention.qkv.owner.matrix
        for block in range(3):
            for row in range(2):
                for col in range(2):
                    contact, original = actual.contact(block * 4 + row, col), contacts[(block * 2 + row) * 2 + col]
                    self.assertEqual((contact.sign, contact.strength, contact.resistance, contact.contact_id),
                        (original.sign, original.strength, original.resistance, original.contact_id))
        self.assertTrue(torch.equal(global_rng, torch.get_rng_state()))
        self.assertFalse(receipt["functionPreserved"])
        self.assertEqual(len(domain._geometry_history), 1)
        self.assertEqual(domain._geometry_history[0].kind, "width")
        self.assertEqual((root.decoder.blocks[0].attention.n_heads, root.decoder.blocks[0].attention.head_dim), (2, 2))
        self.assertEqual(tuple(root.decoder.blocks[0].attention.rotary.inverse_frequency.shape), (1,))
        self.assertEqual(tuple(root.decoder.embedding(torch.tensor([[1, 2]])).shape), (1, 2, 4))
        self.assertEqual(tuple(root.memory_bridge(torch.zeros(1, 16)).shape), (1, 4))

    def test_late_registry_refusal_keeps_all_shapes_bytes_controls_rng_and_journal(self):
        result = self.forest()
        root, domain = result.module, result.registry_domain
        original = tuple(owner.generation_signature() for owner in result.owners)
        rng, controls = domain.generator.get_state().clone(), root.decoder._ultra_cortical_region.control_owner
        control_before = N._cortical_signature(controls)
        self.ledger.deny = "registry and immutable chronological"
        with self.assertRaisesRegex(RuntimeError, "allocation refusal"): self.apply(result)
        self.assertEqual(root.decoder.config.d_model, 2)
        self.assertEqual(tuple(owner.generation_signature() for owner in result.owners), original)
        self.assertEqual(N._cortical_signature(controls), control_before)
        self.assertTrue(torch.equal(domain.generator.get_state(), rng))
        self.assertEqual(domain._geometry_history, ())

    def accepted(self, result):
        root, region = result.module, result.module.decoder._ultra_cortical_region
        root.eval()
        owner = C.UltraWorkingContinuation(root.decoder, owner_id="original-working")
        self.addCleanup(owner.close)
        activity = R.UltraGenerationActivity(root.decoder, invocation_id="actual-original-source")
        owner.activity = activity
        cursor = region.new_cursor("original-cursor-id", 1)
        for role in fixture.W.CORTICAL_ROLES:
            region.control_owner.codes[role]["transmission_delay"][:] = __import__("array").array("b", [26, 26])
        with torch.no_grad(): result_step = region.step(cursor, torch.tensor([[.25, -.75]]), token_index=0)
        history = R._Readouts(region, root.decoder)
        history.append("s:" + "a" * 64, result_step.output)
        result_step.close()
        activity.sessions[region.owner_id] = R._Session(cursor, frontier=1, history=history)
        activity.source_prefix, activity.source_namespace = ("a" * 64,), "original-turn"
        brain = SimpleNamespace(decoder=root.decoder, config=root.decoder.config, _ultra_working_continuation=owner,
            liquid_state=torch.tensor([[.2, -.0]]), working_memory=[torch.tensor([.4, .8])],
            memory_lifecycle=SimpleNamespace(afterimage_vectors=[torch.tensor([.3, .7])]))
        return brain, owner, cursor, history

    def test_actual_accepted_cursor_pending_frames_counts_and_readout_survive_width_exchange_and_next_step(self):
        result = self.forest()
        brain, owner, cursor, history = self.accepted(result)
        root, domain, region = result.module, result.registry_domain, cursor.region
        before = {role: {name: value.clone() for name, value in values.items()} for role, values in cursor.states.items()}
        counts, spikes = {role: value.clone() for role, value in cursor.counts.items()}, {role: value.clone() for role, value in cursor.spikes.items()}
        pending = [(frame.ordinal, frame.payload.values["inputs"].clone(),
            {role: value.clone() for role, value in frame.due.items()},
            {role: value.clone() for role, value in frame.remaining.items()}) for frame in cursor._coordination.frames]
        self.assertTrue(pending)
        keys, old_readout = dict(history.keys), history.values[0].tensor.clone()
        plan = W.plan_single_width(root, {"d_model": 4, "idea_dim": 4, "d_ff": 8, "n_heads": 2})
        with domain.quiescent_growth():
            receipt = G._apply_owned_width(brain, ((domain, plan),), roots=(root,))
        self.assertIs(owner.activity.sessions[region.owner_id].cursor, cursor)
        self.assertIs(owner.activity.sessions[region.owner_id].history, history)
        self.assertEqual((cursor.next_index, cursor.steps), (1, (1,)))
        self.assertEqual((owner.activity.source_prefix, owner.activity.source_namespace), (("a" * 64,), "original-turn"))
        self.assertEqual(history.keys, keys)
        self.assertTrue(torch.equal(history.values[0].tensor[:, :2], old_readout))
        for role in fixture.W.CORTICAL_ROLES:
            for name, value in before[role].items(): self.assertTrue(torch.equal(cursor.states[role][name][:, :2], value))
            self.assertTrue(torch.equal(cursor.counts[role][:, :2], counts[role]))
            self.assertTrue(torch.equal(cursor.spikes[role][:, :2], spikes[role]))
            self.assertFalse(bool(cursor.counts[role][:, 2:].any()))
        for current, (ordinal, inputs, due, remaining) in zip(cursor._coordination.frames, pending):
            self.assertEqual(current.ordinal, ordinal)
            self.assertTrue(torch.equal(current.payload.values["inputs"][:, :2], inputs))
            for role in due:
                self.assertTrue(torch.equal(current.due[role], due[role]))
                self.assertTrue(torch.equal(current.remaining[role], remaining[role]))
        self.assertEqual(brain.working_memory[0].tolist(), [.4000000059604645, .800000011920929, 0., 0.])
        with torch.no_grad(): next_readout = region.step(cursor, torch.tensor([[.1, .2, .3, .4]]), token_index=1)
        self.assertEqual(tuple(next_readout.output.shape), (1, 4))
        next_readout.close()
        self.assertEqual(cursor.next_index, 2)
        self.assertTrue(receipt["acceptedActivityPreserved"])

    def test_actual_accepted_activity_admission_refusal_is_atomic_and_callback_cannot_reenter(self):
        result = self.forest()
        brain, owner, cursor, history = self.accepted(result)
        root, domain = result.module, result.registry_domain
        source = C._activity_signature(owner.activity)
        plan = W.plan_single_width(root, {"d_model": 4, "idea_dim": 4, "d_ff": 8, "n_heads": 2})
        attempted = []
        def callback(purpose):
            if "retained cortical activity" in purpose:
                with self.assertRaises(RuntimeError): owner.replace_recent(())
                attempted.append(True)
        self.ledger.probe, self.ledger.deny = callback, "widened pending native source frame"
        with domain.quiescent_growth(), self.assertRaisesRegex(RuntimeError, "allocation refusal"):
            G._apply_owned_width(brain, ((domain, plan),), roots=(root,))
        self.ledger.probe = None
        self.assertTrue(attempted)
        self.assertEqual(C._activity_signature(owner.activity), source)
        self.assertEqual(root.decoder.config.d_model, 2)
        self.assertEqual(domain._geometry_history, ())

    def test_actual_mixed_router_width_router_replay_reconstructs_neural_store_from_birth_in_original_order(self):
        original = self.forest()
        root, domain = original.module, original.registry_domain
        root.decoder.config.router_neurons = 2
        brain = SimpleNamespace(router=root.router, decoder=root.decoder, config=root.decoder.config,
            _trainable_modules=lambda: (root,))
        with domain.quiescent_growth(): RG._grow_owned_router(root.router, (root,), 2)
        self.apply(original)
        with domain.quiescent_growth(): RG._grow_owned_router(root.router, (root,), 1)
        with domain._execution_gate.exclusive("snapshot"): timeline = T.capture_geometry_timeline(brain)
        self.assertEqual([item["kind"] for item in timeline["events"]], ["router", "width", "router"])
        @contextmanager
        def reserve(size, purpose):
            lease = self.ledger.hooks().acquire(size, purpose)
            try: yield lease
            finally: lease.release()
        store = STORE.UltraStateStore(Path(self.temp.name).resolve() / "neural-roundtrip", "actual-width-neural",
            reserve=reserve, metadata_budget_bytes=8 * 1024 * 1024, payload_budget_bytes=32 * 1024 * 1024)
        self.addCleanup(store.close)
        source_root, _ = N._roots((root,))
        saved = N.UltraNativeNeuralState(source_root, store, resources=self.ledger.hooks())
        self.addCleanup(saved.close)
        pointer = STORE.StatePointer.from_record(saved.save(1)["pointer"])
        rebuilt = self.forest()
        rebuilt.module.decoder.config.router_neurons = 2
        host = object.__new__(HOST.UltraNativeBrainHost); host.result = rebuilt
        target = SimpleNamespace(router=rebuilt.module.router, decoder=rebuilt.module.decoder,
            config=rebuilt.module.decoder.config, _ultra_native_host=host, _trainable_modules=lambda: (rebuilt.module,))
        plan = PR.verified_restore_plan(brain_id="geometry-fixture", engine_path=Path(self.temp.name) / "engine",
            config=target.config, pointer=pointer)
        plan.host, plan.root, plan.brain, plan._constructed = host, rebuilt.module, target, True
        host.__dict__[PR._FIELD] = target.__dict__[PR._FIELD] = plan
        receipt = T.restore_geometry_timeline(target, timeline, restore_plan=plan)
        self.assertEqual(receipt["chronologicalGeometryEntriesRestored"], 3)
        self.assertTrue(plan._geometry_restored)
        self.assertEqual(J.history_signature(domain._geometry_history), J.history_signature(rebuilt.registry_domain._geometry_history))
        target_root, _ = N._roots((rebuilt.module,))
        loaded = N.UltraNativeNeuralState(target_root, store, resources=self.ledger.hooks())
        self.addCleanup(loaded.close)
        loaded.restore(pointer.record())
        self.assertEqual(target.config.d_model, 4)
        self.assertEqual(target.router.neurons, 5)
        self.assertEqual(target.router.region_ends.tolist(), [2, 4, 5])
        for old, new in zip(original.owners, rebuilt.owners): self.assertEqual(old.get_extra_state(), new.get_extra_state())

    def test_real_spilled_readout_pages_keep_original_boundaries_source_keys_and_values_during_width_publication(self):
        path = Path(self.temp.name).resolve()
        quota = QUOTA.SharedResourceLedger(path / "page-quota.sqlite3", process_alive=lambda _pid: True)
        policy = O.ResourcePolicy(path, hardware_tier="ultra-workstation", ram_reserve_bytes=O.MIB,
            disk_reserve_bytes=O.GIB, shared_resource_owner_id="width-readout-fixture", shared_storage_pool_bytes=32 * O.MIB,
            shared_ledger=quota, reading_provider=lambda: O.ResourceReading(8 * O.GIB, 4 * O.GIB, O.MIB, 100 * O.GIB, 90 * O.GIB))
        pager = PAGER.WorkingAttentionPager(path / "readout-pages", resident_budget_bytes=0,
            scratch_budget_bytes=65536, device_tile_budget_bytes=O.MIB, resource_policy=policy, page_tokens=1)
        self.addCleanup(pager.close)
        result = self.forest()
        result.module.decoder.working_attention_pager = pager
        brain, owner, cursor, history = self.accepted(result)
        with torch.no_grad(): step = cursor.region.step(cursor, torch.tensor([[.5, .7]]), token_index=1)
        history.append("s:" + "b" * 64, step.output); step.close()
        session = owner.activity.sessions[cursor.region.owner_id]
        session.frontier = 2
        owner.activity.source_prefix = ("a" * 64, "b" * 64)
        original = history.sequence
        before = original.read(0, 2, torch.device("cpu")).clone()
        ends, keys = tuple(original.ends), dict(history.keys)
        self.assertEqual(ends, (1, 2))
        self.assertTrue(all(pager._pages[key].path is not None for key in original.pages))
        domain, root = result.registry_domain, result.module
        plan = W.plan_single_width(root, {"d_model": 4, "idea_dim": 4, "d_ff": 8, "n_heads": 2})
        with domain.quiescent_growth(): G._apply_owned_width(brain, ((domain, plan),), roots=(root,))
        self.assertEqual(tuple(history.sequence.ends), ends)
        self.assertEqual(history.keys, keys)
        self.assertEqual(history.sequence.shape, (1, 2, 4))
        self.assertTrue(torch.equal(history.sequence.read(0, 2, torch.device("cpu"))[:, :, :2], before))
        self.assertFalse(bool(history.sequence.read(0, 2, torch.device("cpu"))[:, :, 2:].any()))
        self.assertEqual(cursor.next_index, 2)

    def test_actual_shared_decoder_embedding_and_projection_aliases_remain_the_same_objects(self):
        original_source = self.source
        def source(backend, **settings):
            root = original_source(backend, **settings)
            root.decoder_alias = root.decoder
            root.embedding_alias = root.decoder.embedding
            root.qkv_alias = root.decoder.blocks[0].attention.qkv
            return root
        self.source = source
        result = self.forest()
        root = result.module
        aliases = root.decoder_alias, root.embedding_alias, root.qkv_alias
        self.apply(result)
        self.assertIs(root.decoder_alias, aliases[0]); self.assertIs(root.decoder_alias, root.decoder)
        self.assertIs(root.embedding_alias, aliases[1]); self.assertIs(root.embedding_alias, root.decoder.embedding)
        self.assertIs(root.qkv_alias, aliases[2]); self.assertIs(root.qkv_alias, root.decoder.blocks[0].attention.qkv)
        self.assertEqual((root.embedding_alias.embedding_dim, root.qkv_alias.in_features, root.qkv_alias.out_features), (4, 4, 12))
        self.assertEqual(result.registry_domain._geometry_history[0].record.target, "decoder")

    def test_first_rng_ticket_admission_already_fences_learned_working_cursor_and_host_sources(self):
        result = self.forest()
        brain, owner, cursor, history = self.accepted(result)
        root, domain = result.module, result.registry_domain
        projection = root.decoder.embedding.owner
        attempts = []
        def callback(purpose):
            if purpose == "Ultra staged local growth RNG and boundary":
                attempts.append(True)
                with self.assertRaises(RuntimeError): projection.configure_packed_stability(enabled=True, strength=.9)
                with self.assertRaises(RuntimeError): owner.replace_recent(())
                with self.assertRaises(RuntimeError): cursor.region.step(cursor, torch.zeros(1, 2), token_index=1)
                self.assertIsNotNone(brain.__dict__.get("_ultra_complete_host_activity_boundary"))
        self.ledger.probe = callback
        plan = W.plan_single_width(root, {"d_model": 4, "idea_dim": 4, "d_ff": 8, "n_heads": 2})
        with domain.quiescent_growth(): G._apply_owned_width(brain, ((domain, plan),), roots=(root,))
        self.ledger.probe = None
        self.assertEqual(attempts, [True])
        self.assertEqual(projection._packed_stability_strength, 0.)
        self.assertNotIn("_ultra_complete_host_activity_boundary", brain.__dict__)
        self.assertEqual(cursor.next_index, 1)

    def test_serialized_prefenced_flag_cannot_inherit_geometry_stage_custody(self):
        result = self.forest()
        with result.registry_domain.quiescent_growth(), self.assertRaisesRegex(ValueError, "exact held collective"):
            with result.registry_domain.stage(_geometry_fence=True): pass
        self.assertEqual(result.registry_domain._geometry_history, ())


if __name__ == "__main__": unittest.main()
