"""Actual shared policy/pool/forest integration, never an AdaptiveBrain ctor."""
from __future__ import annotations

import ast
import importlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .test_ultra_torch_cortex import PACKAGE, torch


H = importlib.import_module(PACKAGE + ".ultra_native_brain_host")
N = importlib.import_module(PACKAGE + ".model")
S = importlib.import_module(PACKAGE + ".spiking")
V = importlib.import_module(PACKAGE + ".vsa")
P = importlib.import_module(PACKAGE + ".offload")
L = importlib.import_module(PACKAGE + ".shared_resource_ledger")
NC = importlib.import_module(PACKAGE + ".native_projection_construction")


class UltraNativeBrainHostTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-ultra-native-host-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name).resolve()
        self.ledger = L.SharedResourceLedger(self.directory / "quota.sqlite3", process_alive=lambda _pid: True)
        self.reading = P.ResourceReading(256 * P.MIB, 224 * P.MIB, P.MIB, 128 * P.GIB, 100 * P.GIB)
        self.policy = P.ResourcePolicy(self.directory, hardware_tier="ultra-workstation",
            ram_reserve_bytes=P.MIB, disk_reserve_bytes=P.MIB, shared_resource_owner_id="brain/native-host",
            shared_storage_pool_bytes=32 * P.MIB, shared_ledger=self.ledger, reading_provider=lambda: self.reading)
        self.policy.execution_device = "cpu"
        self.hosts = []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for host in reversed(self.hosts): host.close()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def host(self):
        value = H.UltraNativeBrainHost(self.policy, self.directory / ("pages-" + str(len(self.hosts))),
            "native-host:" + str(len(self.hosts)), seed=41, cpu_hot_bytes=32768,
            envelopes=dict(metadata_budget_bytes=2 * P.MIB, auxiliary_budget_bytes=65536))
        self.hosts.append(value)
        return value

    def source(self, host):
        # Six named functional destinations made from real tiny native
        # components. No decoder, multimodal model or complete brain is made.
        root = torch.nn.Module()
        root.decoder = torch.nn.Module()
        root.decoder.embedding = N.PackedAdaptiveTernaryEmbedding(4, 2)
        root.decoder.projection = N.PackedAdaptiveBitLinear(300, 40)
        root.decoder._ultra_cortical_region = host.backend.construct_cortical_region(2)
        root.memory_bridge = N.PackedAdaptiveBitLinear(2, 2)
        root.idea_adapter = N.PackedAdaptiveBitLinear(2, 2)
        root.router = torch.nn.Module()
        root.router.synapses = NC.construct_native_recurrence(S.STDPSynapses, (2, 2), {})
        root.router.population = S.LIFPopulation(2)
        root.liquid = torch.nn.Sequential(N.PackedAdaptiveBitLinear(2, 2))
        root.modalities = torch.nn.Sequential(N.PackedAdaptiveBitLinear(2, 2))
        shared = torch.arange(4, dtype=torch.float32)
        root.liquid.register_buffer("fixed_alias", shared)
        root.modalities.register_buffer("fixed_alias", shared)
        root.memory = NC.construct_native_substrate(V.NeuralSubstrate, (16,), {"seed": 41})
        return root

    def test_constructor_metadata_envelope_includes_real_regional_and_cortical_owners(self):
        config = SimpleNamespace(d_model=8, n_layers=1, d_ff=16, n_heads=2, vsa_dim=16,
            router_neurons=2, modality_channels=2, image_size=8, audio_samples=4,
            video_frames=2, working_memory_slots=8, vocab_size=261, liquid_mode="cfc")
        inventory = H.ultra_fresh_inventory(H._shape(config))
        self.assertEqual(inventory["regionalHeadOwners"], 14)
        envelope = H.constructor_envelopes(config)
        self.assertEqual(envelope["metadata_budget_bytes"], 131072 + inventory["projectionOwners"] * 16384 + 4096)
        self.assertEqual(envelope["auxiliary_budget_bytes"], 65536 + inventory["projectionOwners"] * 128 + 2 * 32 + 8 * 16)

    def test_real_six_destination_forest_shares_one_pool_domain_and_private_rng(self):
        host = self.host()
        rng = torch.get_rng_state().clone()
        root = host.build(lambda: self.source(host))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(set(root._modules), set(H.MODULE_NAMES))
        self.assertIs(host.result.module, root)
        self.assertEqual(len(host.result.substrate_owners), 1)
        self.assertEqual(len(host.result.recurrence_owners), 1)
        self.assertEqual(len(host.result.cortical_regions), 1)
        self.assertTrue(all(owner.paged_state_pool is host.pool for owner in host.result.owners))
        self.assertIs(root.memory.pool, host.pool)
        self.assertIs(root.router.synapses.pool, host.pool)
        self.assertTrue(all(getattr(root, name)._ultra_native_registry_domain is host.result.registry_domain for name in H.MODULE_NAMES))
        self.assertTrue(all(owner._packed_stability_strength > 0 for owner in host.result.owners))

    def test_status_keeps_whole_owner_tile_and_real_fixed_control_bytes_distinct(self):
        host = self.host(); root = host.build(lambda: self.source(host))
        status = host.core_pager.status()
        self.assertTrue(status["ultraNativePaging"])
        self.assertGreater(status["maximumPackedOwnerBytes"], status["minimumPackedTileBytes"])
        self.assertGreater(status["minimumPackedTileScratchBytes"], status["minimumPackedTileBytes"])
        self.assertGreater(status["minimumRouterActivityTileBytes"], 0)
        self.assertEqual(status["corticalReadoutBytesPerToken"], 8)
        self.assertEqual(status["cpuMappedLogicalBytes"], 0)
        seen, expected = set(), 0
        for module in root.modules():
            for value in module._buffers.values():
                if not isinstance(value, torch.Tensor): continue
                key = value.untyped_storage()._cdata
                if key not in seen:
                    seen.add(key); expected += value.untyped_storage().nbytes()
        expected += root.decoder._ultra_cortical_region.control_owner.required_bytes(2)
        expected += 16 * len(host.result.owners)
        self.assertEqual(host.core_pager.fixed_control_residency(), {"cpu": expected})
        self.assertEqual(status["cpuHeapBytes"], expected + host.pool.cached_bytes)

    def test_legacy_owner_optimization_and_old_checkpoint_loading_fail_explicitly(self):
        host = self.host(); host.build(lambda: self.source(host))
        for operation in (lambda: host.core_pager._owners, host.core_pager.finish_load,
                lambda: host.core_pager.construction(from_checkpoint=True),
                lambda: host.core_pager.observe_learning_owners(())):
            with self.assertRaises(H.UltraLegacyPagerUnsupported): operation()
        self.assertEqual(len(host.core_pager.canonical_owners()), len(host.result.owners))
        self.assertTrue(host.core_pager.named_authorities())
        self.assertFalse(host.core_pager.status()["legacyOwnerBufferApiAvailable"])

    def test_real_exclusive_quiescence_and_shared_cache_reclaim_do_not_reset_state(self):
        host = self.host(); root = host.build(lambda: self.source(host))
        before = root.decoder.projection.owner.generation_signature()
        with host.core_pager.quiescent(operation="fixture metadata boundary"):
            self.assertEqual(host.core_pager.execution_status()["exclusiveKind"], "snapshot")
            with self.assertRaises(RuntimeError):
                with host.result.registry_domain.execution_read(kind="not-inherited"): pass
        result = host.core_pager.reclaim_for_context("cpu", 0)
        self.assertTrue(result["targetReached"])
        self.assertEqual(root.decoder.projection.owner.generation_signature(), before)
        host.core_pager.flush()
        with self.assertRaises(H.UltraLegacyPagerUnsupported): host.core_pager.reclaim_for_context("cuda:0", 0)

    def test_failed_forest_publication_retires_actual_bytes_and_can_be_explicitly_closed(self):
        host = self.host()
        def fail():
            N.PackedAdaptiveBitLinear(2, 2)
            raise ValueError("source factory refused before publication")
        with self.assertRaisesRegex(ValueError, "refused"):
            host.build(fail)
        self.assertTrue(host.cleanup_status()["closed"])
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_non_cpu_selection_is_refused_before_any_pool_or_backend_allocation(self):
        self.policy.execution_device = "cuda:0"
        before = self.ledger.status()["ramEscrowBytes"]
        with self.assertRaises(H.UltraLegacyPagerUnsupported): self.host()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], before)
        self.assertFalse((self.directory / "pages-0").exists())

    def test_actual_constructor_source_preserves_ordinary_seed_and_uses_one_ultra_helper(self):
        path = Path(__file__).resolve().parents[2] / "engine/omni_core/brain.py"
        source = ast.parse(path.read_text())
        brain = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
        init = next(node for node in brain.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        seeds = [node for node in ast.walk(init) if isinstance(node, ast.Call) and ast.unparse(node.func) == "torch.manual_seed"]
        self.assertEqual(len(seeds), 1)
        guard = next(node for node in ast.walk(init) if isinstance(node, ast.If) and ast.unparse(node.test) == "not ultra_native"
            and any(call is seeds[0] for statement in node.body for call in ast.walk(statement)))
        self.assertTrue(guard)
        calls = [node for node in ast.walk(init) if isinstance(node, ast.Call) and ast.unparse(node.func) == "construct_brain_modules"]
        self.assertEqual(len(calls), 1)
        body = ast.get_source_segment(path.read_text(), init)
        # Typed private restore supersedes the former blanket saved-load
        # refusal; authorization still MUST precede identity/files/allocation.
        self.assertIn("require_restore_constructor(_ultra_restore_plan", body)
        self.assertLess(body.index("require_restore_constructor(_ultra_restore_plan"), body.index("self.brain_id"))
        self.assertIn("if ultra_native and _connected_descriptor is not None", body)
        self.assertLess(body.index("if ultra_native and _connected_descriptor is not None"), body.index("self.brain_id"))


if __name__ == "__main__": unittest.main()
