"""Actual connected packed destinations; no full brain/decoder constructors."""
import hashlib
from dataclasses import replace
import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import gc
import sqlite3

from . import test_ultra_native_width_layout as fixture
from . import test_ultra_native_width as working_fixture

torch, N, P = fixture.torch, fixture.N, fixture.P
J = importlib.import_module(P + ".ultra_connected_native")
D = importlib.import_module(P + ".ultra_connected_ownership")
G = importlib.import_module(P + ".ultra_native_width")
X = importlib.import_module(P + ".ultra_connected_width")
F = importlib.import_module(P + ".ultra_native_fingerprint")
GEOMETRY = importlib.import_module(P + ".ultra_native_geometry")
NC = importlib.import_module(P + ".native_projection_construction")
V = importlib.import_module(P + ".vsa")
O = importlib.import_module(P + ".offload")
QUOTA = importlib.import_module(P + ".shared_resource_ledger")
HISTORY = importlib.import_module(P + ".generation_history")


class ConnectedWidthCases(unittest.TestCase):
    setUp = fixture.NativeWidthLayoutTests.setUp
    cleanup = fixture.NativeWidthLayoutTests.cleanup
    backend = fixture.NativeWidthLayoutTests.backend
    build = fixture.NativeWidthLayoutTests.build
    source = fixture.NativeWidthLayoutTests.source
    accepted = working_fixture.NativeWidthTransactionTests.accepted

    def parent(self, name):
        backend = self.backend(metadata_budget_bytes=8 * 1024 * 1024, auxiliary_budget_bytes=2 * 1024 * 1024)
        def source():
            root = self.source(backend)
            cfg = root.decoder.config
            cfg.vsa_dim, cfg.router_neurons, cfg.n_layers = 16, 2, 1
            root.memory = NC.construct_native_substrate(V.NeuralSubstrate, (16,), {"seed": cfg.seed})
            return root
        with patch.object(N.OmniDecoder, "__init__", side_effect=AssertionError("full decoder constructor forbidden")), \
                patch.object(fixture.B.AdaptiveBrain, "__init__", side_effect=AssertionError("brain constructor forbidden")), \
                patch.object(fixture.B.AdaptiveBrain, "load", side_effect=AssertionError("brain load forbidden")):
            result = self.build(backend, source)
        root, cfg = result.module, result.module.decoder.config
        brain = SimpleNamespace(decoder=root.decoder, config=cfg, liquid_state=torch.tensor([[.2, .8]]),
            working_memory=[torch.tensor([.4, .6])], memory_lifecycle=SimpleNamespace(afterimage_vectors=[torch.tensor([.1, .9])]))
        component = D.UltraConnectedComponent(name, (name + ":original",), result,
            F.ultra_native_checksum((root,)), hashlib.sha256(result.registry_domain.generator.get_state().numpy().tobytes()).hexdigest())
        return brain, J.UltraNativeParent(component, cfg, brain.liquid_state)

    def forest(self):
        left, a = self.parent("left"); right, b = self.parent("right")
        cfg = SimpleNamespace(**vars(left.config))
        cfg.d_model = cfg.idea_dim = 4; cfg.d_ff, cfg.vsa_dim, cfg.router_neurons = 8, 32, 4
        cfg.membrane_leak, cfg.firing_threshold, cfg.stdp_learning_rate = .9, 1., .01
        cfg.stdp_tau_pre = cfg.stdp_tau_post = 20.
        cfg.stdp_a_plus, cfg.stdp_a_minus, cfg.metaplasticity, cfg.metaplasticity_rate = .01, .012, False, 0.
        backend = self.backend(metadata_budget_bytes=8 * 1024 * 1024, auxiliary_budget_bytes=2 * 1024 * 1024)
        forest = J.UltraNativeConnectedForest(cfg, (a, b), backend=backend)
        self.addCleanup(forest.close)
        brain = SimpleNamespace(decoder=forest.decoder, config=cfg, liquid_state=torch.tensor([[1., 2., 3., 4.]]),
            working_memory=[torch.tensor([5., 6., 7., 8.])], memory_lifecycle=SimpleNamespace(afterimage_vectors=[torch.tensor([9., 10., 11., 12.])]))
        roots = tuple(getattr(forest.root, name) for name in ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"))
        bindings = {id(forest.module): brain, id(a.component.root): left, id(b.component.root): right}
        return forest, brain, left, right, roots, bindings

    def plan(self, forest, brain, bindings):
        return X._plan_connected_components(brain, forest, ("left",),
            {"d_model": 4, "idea_dim": 4, "d_ff": 8, "n_heads": 2}, bindings)

    def apply(self, forest, brain, roots, plan):
        with forest.domain.quiescent_growth():
            return G._apply_owned_width(brain, plan.domain_plans, roots=roots,
                parent_axes=plan.parent_axes, parent_coordinates=plan.parent_coordinates, _connected=plan)

    def test_actual_qualified_leaf_and_bridge_views_publish_together_preserving_other_parent(self):
        forest, brain, left, right, roots, bindings = self.forest()
        left.decoder.last_generation_neural_state = torch.tensor([[.25, .5]])
        brain.decoder.last_generation_neural_state = torch.tensor([[1., 2., 3., 4.]])
        brain.decoder.last_region_activity = (torch.tensor([[.125, .25]]), torch.tensor([[.5, .75]]))
        right_checksum = F.ultra_native_checksum((forest.parents[1].component.root,))
        ids = tuple((id(owner), owner.owner_id) for owner in forest.owners)
        original_right_liquid = right.liquid_state
        plan = self.plan(forest, brain, bindings)
        self.assertEqual(len(plan.domain_plans), 2)
        receipt = self.apply(forest, brain, roots, plan)
        self.assertEqual(tuple((id(owner), owner.owner_id) for owner in forest.owners), ids)
        self.assertEqual(F.ultra_native_checksum((forest.parents[1].component.root,)), right_checksum)
        self.assertIs(right.liquid_state, original_right_liquid)
        self.assertEqual((left.config.d_model, right.config.d_model, brain.config.d_model), (4, 2, 6))
        self.assertEqual(forest.decoder.widths, (4, 2))
        self.assertEqual(forest.modalities.widths, (4, 2))
        self.assertEqual(brain.liquid_state.tolist(), [[1., 2., 0., 0., 3., 4.]])
        self.assertEqual(brain.working_memory[0].tolist(), [5., 6., 0., 0., 7., 8.])
        self.assertIs(forest.parents[0].liquid_state, left.liquid_state)
        self.assertIs(forest.decoder.regions[0].liquid_state, left.liquid_state)
        self.assertEqual(left.decoder.last_generation_neural_state.tolist(), [[.25, .5, 0., 0.]])
        self.assertEqual(brain.decoder.last_generation_neural_state.tolist(), [[1., 2., 0., 0., 3., 4.]])
        self.assertEqual(tuple(value.shape[-1] for value in brain.decoder.last_region_activity), (4, 2))
        self.assertEqual(tuple(forest.decoder.embedding(torch.tensor([[4, 8]])).shape), (1, 2, 6))
        self.assertEqual(tuple(forest.decoder.language_head(torch.zeros(1, 6)).shape), (1, 261))
        self.assertEqual(forest.domain._views, forest.domain._view_plan(forest.domain._addresses))
        with forest.domain.registry_read(): pass
        self.assertTrue(receipt["acceptedActivityPreserved"])

    def test_actual_head_only_leaf_change_is_visible_in_qualified_evolution_proof_without_global_axis_guess(self):
        E = importlib.import_module(P + ".ultra_native_evolution")
        forest, brain, _left, _right, roots, bindings = self.forest()
        first = X._plan_connected_components(brain, forest, ("left",),
            {"d_model": 4, "d_ff": 8, "n_heads": 1, "idea_dim": 4}, bindings)
        self.apply(forest, brain, roots, first)
        with forest.domain.execution_read(): before = E._qualified_head_geometries(forest)
        root_before = {name: getattr(brain.config, name) for name in ("d_model", "d_ff", "n_heads", "idea_dim")}
        owner_shapes = tuple((owner.owner_id, owner.matrix.shape) for owner in forest.owners)
        head = X._plan_connected_components(brain, forest, ("left",),
            {"d_model": 4, "d_ff": 8, "n_heads": 2, "idea_dim": 4}, bindings)
        self.apply(forest, brain, roots, head)
        with forest.domain.execution_read(): after = E._qualified_head_geometries(forest)
        self.assertEqual({name: getattr(brain.config, name) for name in root_before}, root_before)
        self.assertEqual(tuple((owner.owner_id, owner.matrix.shape) for owner in forest.owners), owner_shapes)
        self.assertNotEqual(before, after)
        self.assertEqual(next(row for row in before if row["regionPath"] == ["left"])["headGeometry"]["n_heads"], 1)
        self.assertEqual(next(row for row in after if row["regionPath"] == ["left"])["headGeometry"]["n_heads"], 2)
        self.assertEqual(next(row for row in before if row["regionPath"] == ["right"]),
            next(row for row in after if row["regionPath"] == ["right"]))

    def test_late_qualified_view_admission_refusal_publishes_no_parent_or_bridge_change(self):
        forest, brain, left, right, roots, bindings = self.forest()
        checksum, rng = forest.learned_checksum(), tuple(domain.generator.get_state().clone() for domain in forest.domain.domains)
        views, revision = forest.domain._views, forest.domain.mutation_revision
        plan = self.plan(forest, brain, bindings)
        self.ledger.deny = "prospective qualified width views"
        with self.assertRaisesRegex(RuntimeError, "allocation refusal"):
            self.apply(forest, brain, roots, plan)
        self.assertEqual(forest.learned_checksum(), checksum)
        self.assertEqual((left.config.d_model, right.config.d_model, brain.config.d_model), (2, 2, 4))
        self.assertIs(forest.domain._views, views)
        self.assertEqual(forest.domain.mutation_revision, revision)
        self.assertTrue(all(torch.equal(domain.generator.get_state(), original) for domain, original in zip(forest.domain.domains, rng)))
        self.assertTrue(all(not domain._geometry_history for domain in forest.domain.domains))
        self.assertNotIn("_ultra_complete_host_activity_boundary", vars(brain))

    def test_allocation_callback_cannot_change_frozen_plan_dictionaries_and_publish_false_geometry(self):
        forest, brain, left, right, roots, bindings = self.forest()
        checksum = forest.learned_checksum()
        plan, changed = self.plan(forest, brain, bindings), []
        def callback(purpose):
            if "staged local growth RNG" in purpose and not changed:
                changed.append(True)
                plan.domain_plans[0][1].after.update(d_model=8, idea_dim=8, d_ff=16)
        self.ledger.probe = callback
        try:
            with self.assertRaisesRegex(ValueError, "coordinate plan or canonical host changed"):
                self.apply(forest, brain, roots, plan)
        finally: self.ledger.probe = None
        self.assertTrue(changed)
        self.assertEqual(forest.learned_checksum(), checksum)
        self.assertEqual((left.config.d_model, right.config.d_model, brain.config.d_model), (2, 2, 4))
        self.assertTrue(all(not domain._geometry_history for domain in forest.domain.domains))

    def test_simultaneous_child_and_global_canonical_cursors_keep_distinct_frontiers_pending_events_and_next_steps(self):
        forest, brain, left, right, roots, bindings = self.forest()
        _left, left_owner, left_cursor, left_history = self.accepted(forest.parents[0].component.result)
        _right, right_owner, right_cursor, _right_history = self.accepted(forest.parents[1].component.result)
        left._ultra_working_continuation, right._ultra_working_continuation = left_owner, right_owner
        owner = working_fixture.C.UltraWorkingContinuation(brain.decoder, owner_id="global-accepted")
        self.addCleanup(owner.close)
        activity = working_fixture.R.UltraGenerationActivity(brain.decoder, invocation_id="global-original-source")
        owner.activity = activity; brain._ultra_working_continuation = owner
        global_cursors = []
        for key, region in activity.regions.items():
            cursor = region.new_cursor("global-" + key, 1)
            history = working_fixture.R._Readouts(region, brain.decoder)
            for ordinal in range(2):
                with torch.no_grad(): step = region.step(cursor, torch.tensor([[.1 + ordinal, .3]]), token_index=ordinal)
                history.append("s:" + str(ordinal + 1) * 64, step.output); step.close()
            activity.sessions[key] = working_fixture.R._Session(cursor, frontier=2, history=history)
            global_cursors.append(cursor)
        activity.source_prefix, activity.source_namespace = ("1" * 64, "2" * 64), "global-original-turn"
        global_left = next(cursor for cursor in global_cursors if cursor.region is left_cursor.region)
        global_right = next(cursor for cursor in global_cursors if cursor.region is right_cursor.region)
        left_value = left_cursor.states["I"]["activity"].clone()
        global_value = global_left.states["I"]["activity"].clone()
        right_value, global_right_value = right_cursor.states["I"]["activity"], global_right.states["I"]["activity"]
        pending = tuple((frame.ordinal, frame.payload.values["time"].clone(),
            {name: value.clone() for name, value in frame.due.items()},
            {name: value.clone() for name, value in frame.remaining.items()}) for frame in global_left._coordination.frames)
        history_keys = dict(left_history.keys)
        self.apply(forest, brain, roots, self.plan(forest, brain, bindings))
        self.assertIs(left_owner.activity.sessions[left_cursor.region.owner_id].cursor, left_cursor)
        self.assertIs(owner.activity, activity)
        self.assertEqual((left_cursor.next_index, global_left.next_index, right_cursor.next_index, global_right.next_index), (1, 2, 1, 2))
        self.assertEqual(activity.source_prefix, ("1" * 64, "2" * 64))
        self.assertEqual(activity.source_namespace, "global-original-turn")
        self.assertEqual(left_history.keys, history_keys)
        self.assertTrue(torch.equal(left_cursor.states["I"]["activity"][:, :2], left_value))
        self.assertTrue(torch.equal(global_left.states["I"]["activity"][:, :2], global_value))
        self.assertIs(right_cursor.states["I"]["activity"], right_value)
        self.assertIs(global_right.states["I"]["activity"], global_right_value)
        for frame, (ordinal, time, due, remaining) in zip(global_left._coordination.frames, pending):
            self.assertEqual(frame.ordinal, ordinal)
            self.assertTrue(torch.equal(frame.payload.values["time"], time))
            self.assertTrue(all(torch.equal(frame.due[name], value) for name, value in due.items()))
            self.assertTrue(all(torch.equal(frame.remaining[name], value) for name, value in remaining.items()))
        for cursor in (left_cursor, global_left):
            before = cursor.next_index
            with torch.no_grad(): step = cursor.region.step(cursor, torch.tensor([[.2, .3, .4, .5]]), token_index=before)
            self.assertEqual(tuple(step.output.shape), (1, 4)); step.close()
            self.assertEqual(cursor.next_index, before + 1)

    def test_independent_noncanonical_invocation_is_retained_and_refused_before_publication(self):
        forest, brain, _left, _right, roots, bindings = self.forest()
        independent = working_fixture.R.UltraGenerationActivity(brain.decoder, invocation_id="independent-not-accepted")
        self.addCleanup(independent.close)
        checksum = forest.learned_checksum()
        with self.assertRaisesRegex(ValueError, "independently owned native invocation"):
            self.apply(forest, brain, roots, self.plan(forest, brain, bindings))
        self.assertFalse(independent._closed)
        self.assertEqual(forest.learned_checksum(), checksum)
        self.assertEqual(brain.config.d_model, 4)

    def test_nested_parent_internal_coordinate_insertions_compose_through_outer_bridge_and_hot_activity(self):
        inner, inner_brain, left, right, _inner_roots, bindings = self.forest()
        extra, extra_parent = self.parent("outside")
        nested_component = D.UltraConnectedComponent("nested", ("nested:original",), inner,
            inner.learned_checksum(), hashlib.sha256(inner.domain.generator.get_state().numpy().tobytes()).hexdigest())
        nested = J.UltraNativeParent(nested_component, inner_brain.config, inner_brain.liquid_state)
        cfg = SimpleNamespace(**vars(inner_brain.config))
        cfg.d_model = cfg.idea_dim = 6; cfg.d_ff, cfg.vsa_dim, cfg.router_neurons = 12, 48, 6
        backend = self.backend(metadata_budget_bytes=8 * 1024 * 1024, auxiliary_budget_bytes=2 * 1024 * 1024)
        outer = J.UltraNativeConnectedForest(cfg, (nested, extra_parent), backend=backend)
        self.addCleanup(outer.close)
        brain = SimpleNamespace(decoder=outer.decoder, config=cfg, liquid_state=torch.tensor([[1., 2., 3., 4., 5., 6.]]),
            working_memory=[torch.tensor([7., 8., 9., 10., 11., 12.])], memory_lifecycle=SimpleNamespace(afterimage_vectors=[]))
        bindings.update({id(outer.module): brain, id(extra_parent.component.root): extra})
        roots = tuple(getattr(outer.root, name) for name in ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"))
        right_before = F.ultra_native_checksum((inner.parents[1].component.root,))
        outside_before = F.ultra_native_checksum((extra_parent.component.root,))
        memory_owner = outer.bridge_result.module.memory_bridge.owner
        memory_columns = memory_owner.matrix.columns
        contacts = tuple(memory_owner.matrix.contact(row, column) for row in range(6) for column in range(memory_columns))
        exchange_owner = outer.bridge_result.module.workspace_exchange.bridges["r1_to_r0"].owner
        exchange = tuple(exchange_owner.matrix.contact(row, column) for row in range(4) for column in range(2))
        plan = X._plan_connected_components(brain, outer, ("nested", "left"),
            {"d_model": 4, "idea_dim": 4, "d_ff": 8, "n_heads": 2}, bindings)
        self.apply(outer, brain, roots, plan)
        self.assertEqual((left.config.d_model, right.config.d_model, inner_brain.config.d_model, extra.config.d_model, brain.config.d_model), (4, 2, 6, 2, 8))
        self.assertEqual(inner_brain.liquid_state.tolist(), [[1., 2., 0., 0., 3., 4.]])
        self.assertEqual(brain.liquid_state.tolist(), [[1., 2., 0., 0., 3., 4., 5., 6.]])
        self.assertEqual(brain.working_memory[0].tolist(), [7., 8., 0., 0., 9., 10., 11., 12.])
        self.assertEqual(F.ultra_native_checksum((inner.parents[1].component.root,)), right_before)
        self.assertEqual(F.ultra_native_checksum((extra_parent.component.root,)), outside_before)
        for old_row, new_row in enumerate((0, 1, 4, 5, 6, 7)):
            for column in range(memory_columns):
                old, new = contacts[old_row * memory_columns + column], memory_owner.matrix.contact(new_row, column)
                self.assertEqual((new.sign, new.strength, new.resistance), (old.sign, old.strength, old.resistance))
        for old_row, new_row in enumerate((0, 1, 4, 5)):
            for column in range(2):
                old, new = exchange[old_row * 2 + column], exchange_owner.matrix.contact(new_row, column)
                self.assertEqual((new.sign, new.strength, new.resistance), (old.sign, old.strength, old.resistance))
        record = outer.bridge_result.registry_domain._geometry_history[-1].record
        self.assertEqual(record.segments, ((0, 0, 2), (2, 4, 2), (4, 6, 2)))
        self.assertEqual(record.parent_segments, (((0, 0, 2), (2, 4, 2)), ((0, 0, 2),)))
        self.assertTrue(GEOMETRY.validate_parent_coordinate_history(record, outer.parents))
        guessed_prefix = replace(record, segments=((0, 0, 4), (4, 6, 2)), parent_segments=())
        with self.assertRaisesRegex(ValueError, "actual retained parent width history"):
            GEOMETRY.validate_parent_coordinate_history(guessed_prefix, outer.parents)
        self.assertEqual(inner.domain._views, inner.domain._view_plan(inner.domain._addresses))
        self.assertEqual(outer.domain._views, outer.domain._view_plan(outer.domain._addresses))
        with outer.domain.registry_read(): pass


class ConnectedWidthSQLCases(unittest.TestCase):
    source = ConnectedWidthCases.source
    parent = ConnectedWidthCases.parent
    forest = ConnectedWidthCases.forest
    plan = ConnectedWidthCases.plan
    apply = ConnectedWidthCases.apply

    def setUp(self):
        import tempfile
        from pathlib import Path
        torch.set_num_threads(1)
        self.directory = tempfile.TemporaryDirectory(prefix="omni-connected-width-sql-")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()
        self.ledger = QUOTA.SharedResourceLedger(self.root / "quota.sqlite3", process_alive=lambda _pid: True)
        self.policy = O.ResourcePolicy(self.root, hardware_tier="ultra-workstation", ram_reserve_bytes=O.MIB,
            disk_reserve_bytes=O.GIB, shared_resource_owner_id="connected-width-sql", shared_storage_pool_bytes=64 * O.MIB,
            shared_ledger=self.ledger, reading_provider=lambda: O.ResourceReading(4 * O.GIB, 2 * O.GIB,
                O.MIB, 100 * O.GIB, 90 * O.GIB))
        self.probe, self.backends = None, []
        def reserve(size, purpose):
            if self.probe is not None: self.probe(purpose)
            return self.policy.reserve_ram(size, purpose)
        self.resources = fixture.fixture.T.ResourceHooks(reserve)
        self.addCleanup(self.no_live_ram_promises)

    def no_live_ram_promises(self):
        gc.collect(); HISTORY.retry_generation_history_cleanup()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def backend(self, **options):
        value = fixture.fixture.B.UltraNativeConstruction("connected-width-sql:" + str(len(self.backends)),
            seed=41, resources=self.resources, **options)
        self.backends.append(value); self.addCleanup(value.close)
        return value

    def build(self, backend, source):
        result = backend.build(source); self.addCleanup(result.close)
        return result

    def test_actual_connected_native_and_sql_histories_share_one_policy_and_keep_original_raw_rows(self):
        forest, brain, left, right, roots, bindings = self.forest()
        hosts = (("left", left, 2), ("right", right, 2), ("global", brain, 4))
        checkpoints, pages = {}, {}
        for name, host, width in hosts:
            directory = self.root / name; directory.mkdir()
            host.resource_policy = self.policy
            host.replay = O.DurableReplayBuffer(directory / "replay.sqlite3", self.policy)
            host.paged_working_memory = O.PagedWorkingMemory(directory / "working.sqlite3", self.policy)
            host.replay.append(torch.arange(1, width + 1, dtype=torch.float32))
            pages[name] = host.paged_working_memory.append(torch.arange(11, 11 + width, dtype=torch.float32), {"assemblyId": name + ":original"})
            checkpoints[name] = host.replay.checkpoint(), host.paged_working_memory.checkpoint()
        self.assertTrue(all(backend.resources.hooks is self.resources for backend in self.backends))
        probed = []
        def callback(purpose):
            if "host SQLite held source" in purpose and not probed:
                # Even the untouched parent's raw stores must be protected
                # before the first selected-store allocation callback.
                for host in (left, right, brain):
                    for owner, table in ((host.replay, "replay"), (host.paged_working_memory, "working_pages")):
                        with owner._connect() as connection:
                            with self.assertRaises(sqlite3.OperationalError): connection.execute("DELETE FROM " + table)
                probed.append(True)
        self.probe = callback
        try: self.apply(forest, brain, roots, self.plan(forest, brain, bindings))
        finally: self.probe = None
        self.assertTrue(probed)
        for name, host, _width in hosts:
            self.assertIs(type(host.replay), O.DurableReplayBuffer)
            self.assertIs(type(host.paged_working_memory), O.PagedWorkingMemory)
            self.assertEqual((host.replay.checkpoint(), host.paged_working_memory.checkpoint()), checkpoints[name])
        self.assertEqual(left.replay[0].tolist(), [1., 2., 0., 0.])
        self.assertEqual(brain.replay[0].tolist(), [1., 2., 0., 0., 3., 4.])
        self.assertEqual(right.replay[0].tolist(), [1., 2.])
        self.assertEqual(left.paged_working_memory.read(pages["left"], touch=False)[0].tolist(), [11., 12., 0., 0.])
        self.assertEqual(brain.paged_working_memory.read(pages["global"], touch=False)[0].tolist(), [11., 12., 0., 0., 13., 14.])
        self.assertNotIn("_ultra_history_geometry", vars(right.replay))


if __name__ == "__main__": unittest.main()
