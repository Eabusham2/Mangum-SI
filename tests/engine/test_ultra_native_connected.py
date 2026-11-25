"""Actual tiny native forests/connected methods; no model/brain ctor or load."""
from __future__ import annotations

import hashlib
import importlib
from types import SimpleNamespace
import unittest

from .test_ultra_torch_cortex import Ledger, PACKAGE, torch
from .test_ultra_native_cortical_runtime import frame, advance


N = importlib.import_module(PACKAGE + ".model")
C = importlib.import_module(PACKAGE + ".ultra_native_construction")
J = importlib.import_module(PACKAGE + ".ultra_connected_native")
D = importlib.import_module(PACKAGE + ".ultra_connected_ownership")
S = importlib.import_module(PACKAGE + ".spiking")
L = importlib.import_module(PACKAGE + ".liquid")
V = importlib.import_module(PACKAGE + ".vsa")
NC = importlib.import_module(PACKAGE + ".native_projection_construction")
R = importlib.import_module(PACKAGE + ".ultra_native_runtime")
F = importlib.import_module(PACKAGE + ".ultra_native_fingerprint")
T = importlib.import_module(PACKAGE + ".ultra_temporal")
NS = importlib.import_module(PACKAGE + ".ultra_native_neural_state")
NL = importlib.import_module(PACKAGE + ".ultra_native_learning")
NT = importlib.import_module(PACKAGE + ".ultra_native_training")
W = importlib.import_module(PACKAGE + ".ultra_working_continuation")
CA = importlib.import_module(PACKAGE + ".ultra_connected_activity")
CR = importlib.import_module(PACKAGE + ".ultra_native_cortical_runtime")


def _config(width=1):
    return SimpleNamespace(seed=17, hardware_tier="ultra-workstation", d_model=width, idea_dim=width,
        d_ff=width * 2, n_layers=0, n_heads=1, dropout=0., vocab_size=261, max_seq_len=16, gradient_checkpointing=False,
        vsa_dim=16 * width, router_neurons=2 * width, working_memory_slots=8, modality_channels=1, image_size=8, audio_samples=16,
        video_frames=2, membrane_leak=.9, firing_threshold=1., stdp_learning_rate=.01,
        stdp_tau_pre=20., stdp_tau_post=20., stdp_a_plus=.01, stdp_a_minus=.012,
        metaplasticity=False, metaplasticity_rate=0., liquid_mode="cfc", liquid_steps=1)


def native_source(backend, config):
    root = torch.nn.Module()
    width = config.d_model
    decoder = object.__new__(N.OmniDecoder)
    torch.nn.Module.__init__(decoder)
    decoder.config, decoder.native_core_pager = config, None
    decoder.embedding = N.PackedAdaptiveTernaryEmbedding(261, width)
    decoder.global_workspace = N.GlobalWorkspace(width, 8, iterations=1)
    decoder.workspace_strength, decoder.memory_strength = N.PackedAdaptiveTernaryScalar(.12), N.PackedAdaptiveTernaryScalar(.15)
    decoder.memory_projection = N.PackedAdaptiveBitLinear(width, width)
    decoder.final_norm, decoder.language_head = N.RMSNorm(width), N.PackedAdaptiveBitLinear(width, 261)
    decoder.action_policy, decoder.internal_action_policy = N.PackedAdaptiveBitLinear(width, len(N.ACTION_KINDS)), N.PackedAdaptiveBitLinear(width, len(N.ACTION_KINDS))
    decoder.tool_route_head, decoder.action_argument_head = N.ToolRouteHead(width), N.ActionArgumentHead(width)
    decoder.blocks, decoder.experts, decoder.expert_prototypes = (torch.nn.ModuleList() for _ in range(3))
    decoder._ultra_cortical_region = backend.construct_cortical_region(width)
    root.decoder = decoder
    root.memory_bridge = N.PackedAdaptiveBitLinear(config.vsa_dim, width)
    root.idea_adapter = torch.nn.Sequential(N.PackedAdaptiveBitLinear(width, 2 * width), torch.nn.SiLU(), N.PackedAdaptiveBitLinear(2 * width, width))
    root.router, root.liquid = S.AssociativeSpikingRouter(width, config.router_neurons), L.LiquidController(width)
    root.modalities = torch.nn.Module()
    root.modalities.projection = N.PackedAdaptiveBitLinear(width, width)
    root.memory = NC.construct_native_substrate(V.NeuralSubstrate, (config.vsa_dim,), {"seed": 17})
    return root


class UltraNativeConnectedTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.ledger, self.backends, self.results, self.forests = Ledger(), [], [], []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.ledger.deny = self.ledger.callback = self.ledger.release_failure = None
        for forest in reversed(self.forests): forest.close()
        for result in reversed(self.results): result.close()
        for backend in reversed(self.backends): backend.close()
        self.assertFalse(self.ledger.held)

    def backend(self, identity):
        value = C.UltraNativeConstruction(identity, resources=self.ledger.hooks(), seed=17,
            metadata_budget_bytes=2 * 1024 * 1024, auxiliary_budget_bytes=131072)
        self.backends.append(value)
        return value

    def parent(self, identity, region_id, *, width=1):
        backend, config = self.backend(identity), _config(width)
        result = backend.build(lambda: native_source(backend, config))
        self.results.append(result)
        result.module.eval()
        liquid = torch.full((1, width), .125)
        # These are explicit tiny operator-state proofs, not app checkpoint
        # receipts. The production parent loader supplies its verified Store
        # complete/runtime digests through the same closed typed fields.
        learned = F.ultra_native_checksum((result.module,))
        runtime = hashlib.sha256(liquid.numpy().tobytes() + result.registry_domain.generator.get_state().numpy().tobytes()).hexdigest()
        component = D.UltraConnectedComponent(region_id, (region_id + ":parent",), result, learned, runtime)
        return J.UltraNativeParent(component, config, liquid)

    def compose(self, parents):
        backend = self.backend("connected:new:" + str(len(self.forests)))
        value = J.UltraNativeConnectedForest(_config(sum(parent.config.d_model for parent in parents)), parents, backend=backend)
        self.forests.append(value)
        value.root.eval()
        return value

    @staticmethod
    def roots(forest):
        return tuple(getattr(forest.root, name) for name in
            ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"))

    def test_actual_component_modules_ids_rng_and_state_are_preserved_with_zero26_bridges(self):
        parents = (self.parent("parent:a", "region:a"), self.parent("parent:b", "region:b"))
        state = tuple(F.ultra_native_checksum((value.component.root,)) for value in parents)
        rng = tuple(value.component.domain.generator.get_state().clone() for value in parents)
        process = torch.get_rng_state().clone()
        forest = self.compose(parents)
        self.assertTrue(torch.equal(torch.get_rng_state(), process))
        for index, parent in enumerate(parents):
            region = forest.decoder.regions[index]
            for name in ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"):
                self.assertIs(getattr(region, name), getattr(parent.component.root, name))
            self.assertIs(region.liquid_state, parent.liquid_state)
            self.assertEqual(F.ultra_native_checksum((parent.component.root,)), state[index])
            self.assertTrue(torch.equal(parent.component.domain.generator.get_state(), rng[index]))
        for name in ("workspace_exchange", "cortical_exchange", "argument_exchange"):
            for bridge in getattr(forest.bridge_result.module, name).bridges.values():
                self.assertFalse(any(bridge.owner.matrix.contact(row, column).weight
                    for row in range(bridge.owner.matrix.rows) for column in range(bridge.owner.matrix.columns)))
        self.assertEqual(len(R.ultra_native_owners(forest.decoder)), len({id(owner) for owner in R.ultra_native_owners(forest.decoder)}))

    def test_divergent_same_namespace_parents_keep_original_ids_and_get_distinct_qualified_addresses(self):
        first, second = self.parent("shared-native", "region:first"), self.parent("shared-native", "region:second")
        left, right = first.component.result.owners[0], second.component.result.owners[0]
        self.assertEqual(left.owner_id, right.owner_id)
        right.configure_packed_stability(enabled=True, strength=.025)
        forest = self.compose((first, second))
        self.assertEqual(left.owner_id, right.owner_id)
        self.assertNotEqual(forest.domain.qualified_address(left), forest.domain.qualified_address(right))
        self.assertTrue(R.ultra_generation_signature(forest.decoder))

    def test_actual_connected_full_and_cached_methods_use_every_original_cortical_region_once(self):
        forest = self.compose((self.parent("causal:a", "region:a"), self.parent("causal:b", "region:b")))
        full, cached = frame(forest.decoder), frame(forest.decoder)
        self.addCleanup(full.close_ultra_activity); self.addCleanup(cached.close_ultra_activity)
        cache = None
        for length in (2, 3):
            tokens = torch.tensor([[4, 8, 12][:length]])
            a, _none, _state = advance(forest.decoder, full, tokens, cached=False)
            b, cache, _state = advance(forest.decoder, cached, tokens, cache=cache)
            torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)
        self.addCleanup(cache.close)
        for scope in (full, cached):
            activity = scope.state_for(forest.decoder)["last_generation_ultra_activity"]
            self.assertEqual(len(activity.sessions), 2)
            self.assertTrue(all(session.cursor.next_index == 3 for session in activity.sessions.values()))

    def test_bridge_admission_failure_leaves_all_parent_authorities_and_lifetimes_unchanged(self):
        parents = (self.parent("refusal:a", "region:a"), self.parent("refusal:b", "region:b"))
        before = tuple(F.ultra_native_checksum((value.component.root,)) for value in parents)
        backend = self.backend("connected:refused")
        self.ledger.deny = "connected views"
        with self.assertRaises(T.UltraTemporalPause):
            J.UltraNativeConnectedForest(_config(2), parents, backend=backend)
        self.ledger.deny = None
        self.assertEqual(tuple(F.ultra_native_checksum((value.component.root,)) for value in parents), before)
        self.assertFalse(any(value.component.result._closed for value in parents))

    def test_qualified_joint_snapshot_restores_every_parent_and_joined_liquid_tool_state(self):
        forest = self.compose((self.parent("snapshot:duplicate", "left"), self.parent("snapshot:duplicate", "right")))
        roots = self.roots(forest)
        snapshot = NS.UltraNativeNeuralMutationSnapshot.capture(roots)
        self.addCleanup(snapshot.close)
        self.assertEqual(snapshot._state["version"], 3)
        self.assertEqual(snapshot._state["connectedOwnership"], forest.domain.descriptor())
        keys = [entry["ownerId"] for entry in snapshot._state["projections"]]
        self.assertEqual(len(keys), len(set(keys)))
        liquids = [region.liquid_state.clone() for region in forest.decoder.regions]
        head = forest.decoder.tool_route_head
        with torch.no_grad():
            for region in forest.decoder.regions: region.liquid_state.add_(.5)
            head.experience_updates.add_(3)
        snapshot.restore()
        for region, expected in zip(forest.decoder.regions, liquids):
            torch.testing.assert_close(region.liquid_state, expected, atol=0, rtol=0)
        self.assertEqual(int(head.experience_updates), 0)
        snapshot.close()

    def test_global_native_learning_and_private_rng_share_all_qualified_parent_domains(self):
        forest = self.compose((self.parent("learn:duplicate", "left"), self.parent("learn:duplicate", "right")))
        roots = self.roots(forest)
        process = torch.get_rng_state().clone()
        parent_rng = [parent.component.domain.generator.get_state().clone() for parent in forest.parents]
        initial = forest.learned_checksum()
        forest.root.train()
        with N.packed_online_step(roots, max_scratch_synapses=NL.ultra_learning_synapses(roots)) as step:
            self.assertEqual(tuple(step.execution_domains), forest.domain.domains)
            with NT._NativeRandomScope(step).activate() as scope:
                self.assertIs(scope.domain, forest.domain)
                noise = scope.draw((1, 1), dtype=torch.float32, device="cpu", normal=True)
                # A real native new bridge participates in the SAME derivative
                # collector as every original owner/cortical control. No corpus,
                # model construction or application training is run.
                output = forest.root.memory_bridge(torch.ones(1, 32))
                (output.sum() * 100 + noise.sum() * 0).backward()
                del noise, output
        forest.root.eval()
        self.assertTrue(torch.equal(torch.get_rng_state(), process))
        for parent, expected in zip(forest.parents, parent_rng):
            self.assertTrue(torch.equal(parent.component.domain.generator.get_state(), expected))
        self.assertNotEqual(forest.learned_checksum(), initial)

    def accepted(self, parent, tokens, cycles):
        root = parent.component.root.decoder
        owner = W.UltraWorkingContinuation(root, owner_id=parent.component.region_id + ":working")
        self.addCleanup(owner.close)
        references = tuple((token, W.source_token_id(owner.owner_id, "input", index, token)) for index, token in enumerate(tokens))
        prompt = torch.tensor([tokens])
        source, invocation = owner.source(prompt, references, namespace=owner.owner_id + ":turn"), frame(root)
        self.addCleanup(source.close); self.addCleanup(invocation.close_ultra_activity)
        invocation.state_for(root)[CR.ACTIVITY_FIELD] = source.fork_activity(root)
        advance(root, invocation, prompt, cached=False)
        for _ in range(cycles):
            invocation.state_for(root)[CR.ACTIVITY_FIELD].internal_cycle()
            advance(root, invocation, prompt, cached=False)
        source.publish(root, invocation)
        owner.replace_recent(((owner.owner_id + ":span", references),))
        return owner, references

    def test_parent_working_cursors_source_ids_and_unequal_thought_time_survive_join_and_roundtrip(self):
        parents = self.parent("working:a", "left"), self.parent("working:b", "right")
        owners = self.accepted(parents[0], (4, 8), 2), self.accepted(parents[1], (12, 16), 0)
        before = [W._activity_signature(owner.activity) for owner, _references in owners]
        old_indices = [next(iter(owner.activity.sessions.values())).cursor.next_index for owner, _references in owners]
        original_ids = [next(iter(owner.activity.sessions.values())).cursor.invocation_id for owner, _references in owners]
        forest = self.compose(parents)
        joined = CA.compose_working_continuation(forest,
            tuple((parent.component.region_id, owner) for parent, (owner, _refs) in zip(parents, owners)), owner_id="joined:working")
        self.addCleanup(joined.close)
        self.assertEqual(tuple(reference for _key, references in joined.recent_spans for reference in references),
            tuple(reference for _owner, references in owners for reference in references))
        self.assertEqual([session.cursor.invocation_id for session in joined.activity.sessions.values()], original_ids)
        self.assertEqual([session.internal_cycle for session in joined.activity.sessions.values()], [2, 0])
        references = tuple(reference for _owner, values in owners for reference in values)
        prompt = torch.tensor([[token for token, _identity in references]])
        source, invocation = joined.source(prompt, references, namespace="joined:turn"), frame(forest.decoder)
        self.addCleanup(source.close); self.addCleanup(invocation.close_ultra_activity)
        invocation.state_for(forest.decoder)[CR.ACTIVITY_FIELD] = source.fork_activity(forest.decoder)
        advance(forest.decoder, invocation, prompt, cached=False)
        source.publish(forest.decoder, invocation)
        # Each parent admits only the other parent's two genuinely new source
        # tokens. It never repeats its own old inputs or fabricates thoughts.
        self.assertEqual([session.cursor.next_index for session in joined.activity.sessions.values()], [index + 2 for index in old_indices])
        self.assertEqual([session.internal_cycle for session in joined.activity.sessions.values()], [2, 0])
        capsule = joined.activity.portable()
        self.addCleanup(capsule.close)
        restored = capsule.bind_verified(forest.decoder)
        self.addCleanup(restored.close)
        self.assertEqual([session.cursor.invocation_id for session in restored.sessions.values()], original_ids)
        self.assertEqual([session.cycle_origin for session in restored.sessions.values()], [2, 0])
        self.assertEqual([W._activity_signature(owner.activity) for owner, _references in owners], before)

    def test_real_connected_forward_participates_in_the_joint_cortical_gradient_wave(self):
        forest = self.compose((self.parent("forward:a", "left"), self.parent("forward:b", "right")))
        forest.root.train()
        roots, tokens = self.roots(forest), torch.tensor([[4, 8, 12]])
        with N.packed_online_step(roots, max_scratch_synapses=NL.ultra_learning_synapses(roots)) as step:
            output = forest.decoder(tokens, labels=tokens)
            (output["loss"] * 100).backward()
            self.assertEqual(len(step.participants), 2)
            self.assertTrue(all(participant.wave.cursors for participant in step.participants))
            for region in forest.decoder.regions:
                actual = set(map(id, region.decoder._ultra_cortical_region.projection_owners))
                self.assertTrue(any(id(entry.owner) in actual and entry.calls for entry in step.inner.entries))
            del output
        forest.root.eval()

    def test_composite_close_refuses_reentrant_read_and_retains_failed_cleanup(self):
        forest = self.compose((self.parent("close:a", "left"), self.parent("close:b", "right")))
        with forest.domain.execution_read():
            with self.assertRaises(RuntimeError): forest.domain.close()
        self.assertTrue(R.ultra_generation_signature(forest.decoder))
        self.ledger.release_failure = "qualified connected"
        with self.assertRaises(T.UltraTemporalCleanupError) as raised:
            forest.domain.close()
        self.assertTrue(raised.exception.committed)
        self.assertIs(raised.exception.retirement_owner, forest.domain)
        self.assertTrue(forest.domain._retired)
        self.ledger.release_failure = None
        forest.domain.close()
        self.assertFalse(forest.domain._retired)

    def test_nested_connected_parent_preserves_old_exchange_owners_and_qualified_native_ids(self):
        inner = self.compose((self.parent("nested:shared", "old-left"), self.parent("nested:shared", "old-right")))
        self.assertTrue(inner.learned_checksum())
        liquid = torch.tensor([[.1, -.2]], dtype=torch.float32)
        proof = D.UltraConnectedComponent("prior-merge", ("prior-merge:parent",), inner,
            inner.learned_checksum(), hashlib.sha256(liquid.numpy().tobytes()).hexdigest())
        inherited = J.UltraNativeParent(proof, _config(2), liquid)
        outer = self.compose((inherited, self.parent("nested:shared", "new-right")))
        self.assertIs(outer.decoder.regions[0].decoder, inner.decoder)
        self.assertIs(outer.decoder.regions[0].decoder.cortical_exchange, inner.decoder.cortical_exchange)
        self.assertEqual(len(outer.domain.domains), 5)
        owners = R.ultra_native_owners(outer.decoder)
        addresses = [outer.domain.qualified_address(owner) for owner in owners]
        self.assertEqual(len(addresses), len(set(addresses)))
        self.assertTrue(outer.learned_checksum())
        invocation = frame(outer.decoder)
        self.addCleanup(invocation.close_ultra_activity)
        advance(outer.decoder, invocation, torch.tensor([[4, 8]]), cached=False)
        activity = invocation.state_for(outer.decoder)[CR.ACTIVITY_FIELD]
        self.assertEqual(len(activity.sessions), 3)
        snapshot = NS.UltraNativeNeuralMutationSnapshot.capture(self.roots(outer))
        views = snapshot._state["views"]
        self.assertEqual(sum(view["type"] == "ConnectedOmniDecoder" for view in views), 2)
        exchanges = [view["configuration"] for view in views if view["type"] == "RegionExchange"]
        self.assertEqual(len(exchanges), 6)
        self.assertEqual({tuple(row["regionPath"]) for row in exchanges}, {(), ("prior-merge",)})
        self.assertTrue(all(len(view["edges"]) == 2 for view in exchanges))
        self.assertTrue(all(edge["sourceRegionPath"] != edge["targetRegionPath"] for view in exchanges for edge in view["edges"]))
        snapshot.close()

    def test_genuine_parent_expert_growth_refreshes_all_qualified_views_without_changing_old_ids(self):
        parents = self.parent("grow:a", "left", width=2), self.parent("grow:b", "right", width=2)
        forest = self.compose(parents)
        originals = tuple((owner, forest.domain.qualified_address(owner)) for owner in forest.owners)
        count = len(forest.owners)
        with parents[0].component.domain.quiescent_growth():
            parents[0].component.root.decoder.grow_expert(torch.ones(2))
        with self.assertRaisesRegex(RuntimeError, "topology changed"):
            R.ultra_generation_signature(forest.decoder)
        self.ledger.deny = "replacement qualified"
        with self.assertRaises(T.UltraTemporalPause): forest.refresh_topology()
        self.ledger.deny = None
        attempts = []
        def callback(purpose):
            if "replacement qualified" in purpose:
                with self.assertRaises(RuntimeError): originals[0][0].configure_packed_stability(enabled=True, strength=.025)
                attempts.append(True)
        self.ledger.callback = callback
        self.assertTrue(forest.refresh_topology())
        self.ledger.callback = None
        self.assertTrue(attempts)
        self.assertGreater(len(forest.owners), count)
        self.assertEqual(forest.decoder.expert_count, 1)
        self.assertEqual(len(forest.decoder.experts), 1)
        self.assertEqual(tuple((owner, forest.domain.qualified_address(owner)) for owner, _address in originals), originals)
        self.assertEqual({id(owner) for owner in forest.owners}, {id(module) for module in forest.root.modules()
            if type(module).__name__ == "UltraTorchMatrixOwner"})
        self.assertTrue(R.ultra_generation_signature(forest.decoder))
        self.assertFalse(forest.refresh_topology())


if __name__ == "__main__": unittest.main()
