"""Real native attention owners -> real Brain diagnostic/planner boundary.

Unrelated core-cache telemetry is inert and grants no model authority. No
host, decoder, constructor, sampler, saved brain or source producer is used.
"""
from contextlib import ExitStack
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from omni_core import brain as B, config as C, model as M, offload as O
from omni_core.ultra_host_resources import UltraHostResources
from omni_core.ultra_substrate import UltraNeuralSubstrate
from omni_core.ultra_substrate_paging import migrate_ultra_substrate_to_paged
from omni_core.shared_resource_ledger import SharedResourceLedger


class NativeAttentionStatusCases(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="omni-native-status-"))).resolve()
        self.stack.enter_context(patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("full Brain ctor forbidden")))
        self.stack.enter_context(patch.object(M.OmniDecoder, "__init__", side_effect=AssertionError("no Decoder")))
        self.ledger = SharedResourceLedger(self.root / "quota.sqlite3")
        self.policy = O.ResourcePolicy(self.root, hardware_tier="ultra-workstation", execution_device="cpu",
            ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB, shared_resource_owner_id="tiny-native-status",
            shared_storage_pool_bytes=64 * O.MIB, shared_ledger=self.ledger)
        self.policy._adaptive_disk_reserve = lambda _total: O.GIB  # tiny fixture only, actual statfs
        self.resources = UltraHostResources(self.policy)
        self.stack.callback(self.resources.close)
        self.memory = UltraNeuralSubstrate(16, 19, owner_id="tiny-native-status:memory", resources=self.resources.hooks())
        self.stack.callback(self.memory.close)
        self.memory.learn("red blue signal", source="fixture")
        self.memory.learn("red blue signal", source="fixture")
        self.memory.mark_attention_neuron(next(iter(self.memory.neurons)))
        self.memory.mark_attention_synapse(next(iter(self.memory.synapses)))

    def source(self):
        activity = self.memory._activity()
        return activity.header(), b"".join(activity.parts()), self.memory.generation_signature()

    def run_actual_status(self):
        memory = self.memory
        brain = object.__new__(B.AdaptiveBrain)
        brain.memory, brain.resource_policy = memory, self.policy
        brain.config = C.OmniConfig(hardware_tier="ultra-workstation")
        brain.workspace_items = []
        brain.hot_state_residency = O.HotStateResidencyPlanner()
        brain.replay = O.DurableReplayBuffer(self.root / "replay.sqlite3", self.policy)
        brain.paged_working_memory = O.PagedWorkingMemory(self.root / "working.sqlite3", self.policy)
        brain.state_store = O.MutableStateStore(self.root / "state", "tiny-native-status", self.policy)
        brain._fresh_attention_paged_clear_pending = False
        brain._optimizer_offloaded, brain._optimizer_scratch_pointer = False, None
        brain.mutable_state_manifest, brain.resource_pause = None, None
        brain._substrate_gc_status = {"completed": False}
        brain._live_paging_cache_directory = self.root / "cache" / "active"
        brain._live_paging_cache_directory.mkdir(parents=True)
        # Only unrelated presentation dependencies; NOT a native host/pager,
        # fake parameter endpoint, or a source/reservation/restore permission.
        brain.core_pager = SimpleNamespace(status=lambda: {"cpuMappedLogicalBytes": 0, "mode": "unrelated-telemetry-only"})
        brain.decoder = torch.nn.Module()
        source = self.source()
        views = (memory.attention_active_neuron_ids, memory.attention_eligible_synapse_ids)
        expected_ids = set(views[0]) | set(views[1])  # tiny reference only, never installed on memory
        self.assertTrue(set(views[0])); self.assertTrue(set(views[1]))
        reference = O.HotStateResidencyPlanner()
        status = self.policy.status(fresh_memory_sample=True)
        resident_budget = max(0, (status["systemRamBudgetBytes"] - status["processMemoryBytes"]) // 1024)
        expected = reference.update(neurons=memory.neurons, assemblies=memory.assemblies, synapses=memory.synapses,
            attention_active_ids=expected_ids, attention_legacy_raw_active=memory.attention_legacy_raw_active,
            resident_budget=resident_budget, paged_assembly_ids=brain.paged_working_memory.assembly_ids())
        actual = B.AdaptiveBrain._state_offload_status(brain, status)
        self.assertEqual(actual["hotStateResidency"], expected)
        self.assertEqual(brain.hot_state_residency.hot_ids, reference.hot_ids)
        self.assertEqual(self.source(), source)
        self.assertIs(memory.attention_active_neuron_ids, views[0])
        self.assertIs(memory.attention_eligible_synapse_ids, views[1])
        self.assertIsNone(self.policy.reading_provider)
        self.memory.close(); self.resources.close()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_resident_native_attention_views_reach_actual_brain_status_without_copy_or_rebind(self):
        self.assertIsNone(self.memory._activity().cache)
        self.run_actual_status()

    def test_paged_native_attention_views_reach_actual_brain_status_without_copy_or_rebind(self):
        migrate_ultra_substrate_to_paged(self.memory, self.root / "paged")
        self.assertIsNotNone(self.memory._activity().cache)
        self.run_actual_status()
