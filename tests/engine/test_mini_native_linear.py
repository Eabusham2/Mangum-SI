from contextvars import copy_context
from pathlib import Path
import tempfile
import threading
import unittest

import torch

from omni_core.acceleration import acceleration_scope
from omni_core.basic_brain_factory import build_basic_brain_plan
from omni_core.config import OmniConfig
from omni_core.mini_native_linear import MiniNativeLinear, mini_linear_construction
from omni_core.model import CausalSelfAttention, PackedAdaptiveBitLinear
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import MIB, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import PagedTensorSequence, WorkingAttentionPager


class MiniNativeLinearTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="omni-mini-linear-test-")
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.ledger = SharedResourceLedger(root / "quota.sqlite3")
        self.policy = ResourcePolicy(root, shared_resource_owner_id="mini-native-linear",
            shared_storage_pool_bytes=8 * MIB, shared_ledger=self.ledger, execution_device="cpu")
        self.pager = NativeCorePager(root / "core", cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
            resource_policy=self.policy, reserve_disk=self.policy.require_disk)
        self.addCleanup(self.pager.close)
        self.plan = build_basic_brain_plan(OmniConfig.micro())

    def build(self):
        with mini_linear_construction(self.plan, self.pager, "memory_bridge"):
            return PackedAdaptiveBitLinear(64, 32, bias=True)

    def test_real_legacy_constructor_dispatches_only_the_declared_mini_leaf(self):
        layer = self.build()
        self.assertIs(type(layer), MiniNativeLinear)
        self.assertFalse(tuple(layer.parameters()))
        self.assertIs(type(PackedAdaptiveBitLinear(2, 4)), PackedAdaptiveBitLinear)
        x = torch.zeros((2, 3, 64))
        with torch.no_grad():
            self.assertTrue(torch.equal(layer(x), torch.zeros((2, 3, 32))))

    def test_bad_constructor_geometry_refuses_instead_of_building_basic(self):
        with self.assertRaisesRegex(ValueError, "geometry"):
            with mini_linear_construction(self.plan, self.pager, "memory_bridge"):
                PackedAdaptiveBitLinear(64, 31, bias=True)
        self.assertFalse(self.pager._owners)

    def test_explicit_qat_transaction_publishes_back_to_native_inference(self):
        layer = self.build()
        x = torch.zeros(64)
        with self.assertRaisesRegex(RuntimeError, "learning scope"):
            layer(x)
        with layer.learning(expected_revision=0) as transaction:
            result = layer(x)
            result.sum().backward()
            with torch.no_grad():
                transaction.training_state.bias.add_(transaction.training_state.bias.grad, alpha=.25)
            transaction.publish()
        self.assertEqual(layer.owner.revision, 1)
        self.pager.evict(layer.owner)
        with torch.no_grad():
            self.assertTrue(torch.equal(layer(x), torch.full((32,), .25)))

    def test_real_causal_attention_reuses_kv_with_packed_mini_projections(self):
        with mini_linear_construction(self.plan, self.pager,
                "decoder.blocks.0.attention.qkv", "decoder.blocks.0.attention.output"):
            attention = CausalSelfAttention(self.plan.config).eval()
        self.assertIs(type(attention.qkv), MiniNativeLinear)
        self.assertIs(type(attention.output), MiniNativeLinear)
        self.assertFalse(tuple(attention.parameters()))
        hidden = torch.linspace(-.1, .1, 96).reshape(1, 3, 32)
        with torch.no_grad(), acceleration_scope(False):
            ordinary = attention(hidden)
        working = WorkingAttentionPager(self.pager.directory.parent / "context", resident_budget_bytes=MIB,
            scratch_budget_bytes=MIB, device_tile_budget_bytes=MIB, page_tokens=2, resource_policy=self.policy)
        self.addCleanup(working.close)
        outputs, cache = [], None
        with working.activate(), torch.no_grad(), acceleration_scope(True):
            try:
                for index in range(3):
                    emitted, cache = attention.forward_cached(hidden[:, index:index + 1], cache)
                    outputs.append(emitted)
                self.assertIs(type(cache.key), PagedTensorSequence)
                self.assertEqual(cache.key.shape[-2], 3)
                self.assertTrue(bool(ordinary.ne(0).any()))
                torch.testing.assert_close(torch.cat(outputs, dim=1), ordinary)
            finally:
                if cache is not None:
                    cache.close()

    def test_inference_mode_projections_accept_freshly_produced_activity(self):
        layer = self.build()
        with torch.inference_mode():
            activity = torch.ones((2, 64))
            self.assertTrue(activity.is_inference())
            self.assertEqual(tuple(layer(activity).shape), (2, 32))

    def test_primary_cold_kv_is_bit_exact_in_real_mini_causal_attention_with_acceleration_off(self):
        with mini_linear_construction(self.plan, self.pager,
                "decoder.blocks.0.attention.qkv", "decoder.blocks.0.attention.output"):
            attention = CausalSelfAttention(self.plan.config).eval()
        self.assertIs(type(attention.qkv), MiniNativeLinear)
        hidden = torch.linspace(-.1, .1, 32 * 12).reshape(1, 12, 32)

        def run(name, resident, disk):
            working = WorkingAttentionPager(self.pager.directory.parent / name, resident_budget_bytes=resident,
                scratch_budget_bytes=MIB if disk else 0, device_tile_budget_bytes=MIB, page_tokens=2,
                resource_policy=self.policy, retained_kv_spill_only=disk)
            outputs, cache, observed_cold = [], None, 0
            try:
                with working.activate(), torch.no_grad(), acceleration_scope(False):
                    for index in range(hidden.shape[1]):
                        result, cache = attention.forward_cached(hidden[:, index:index + 1], cache)
                        outputs.append(result)
                        observed_cold = max(observed_cold, working.status()["spillBytes"])
                    self.assertEqual(cache.key.shape[-2], hidden.shape[1])
                    self.assertEqual(cache.value.shape[-2], hidden.shape[1])
                    if disk:
                        self.assertGreater(working.status()["bytesRead"], 0)
                        self.assertGreater(working.status()["bytesWritten"], 0)
                        self.assertTrue(list(working.directory.glob("*.activity")))
            finally:
                if cache is not None:
                    cache.close()
                self.assertEqual(working.status()["spillBytes"], 0)
                working.close()
            return torch.cat(outputs, dim=1), observed_cold

        resident, no_cold = run("resident", MIB, False)
        cold, cold_bytes = run("primary", 512, True)
        self.assertEqual(no_cold, 0)
        self.assertGreater(cold_bytes, 0)
        self.assertTrue(torch.equal(resident, cold))

    def test_inherited_default_device_does_not_move_cpu_projection(self):
        layer, activity = self.build(), torch.ones(64)
        with torch.no_grad(), torch.device("meta"):
            self.assertEqual(layer(activity).device.type, "cpu")

    def test_copied_learning_context_cannot_use_retired_qat_factors(self):
        layer, activity = self.build(), torch.ones(64)
        with layer.learning(expected_revision=0):
            self.assertEqual(tuple(layer(activity).shape), (32,))
            saved = copy_context()
        with self.assertRaisesRegex(RuntimeError, "active owner|active update"):
            saved.run(layer, activity)

    def test_other_thread_cannot_enter_same_pager_construction(self):
        outcome = []

        def contend():
            plan = build_basic_brain_plan(OmniConfig.micro())
            try:
                with mini_linear_construction(plan, self.pager, "memory_bridge"):
                    PackedAdaptiveBitLinear(64, 32, bias=True)
            except Exception as error:
                outcome.append(error)

        with mini_linear_construction(self.plan, self.pager, "memory_bridge"):
            thread = threading.Thread(target=contend)
            thread.start()
            thread.join(timeout=5)
            self.assertFalse(thread.is_alive())
            self.assertEqual(len(outcome), 1)
            self.assertRegex(str(outcome[0]), "exclusive")
            layer = PackedAdaptiveBitLinear(64, 32, bias=True)
        self.assertIs(type(layer), MiniNativeLinear)

    def test_attention_backward_stages_both_live_owners_under_one_publication(self):
        from omni_core.mini_native_linear import mini_linear_learning

        with mini_linear_construction(self.plan, self.pager,
                "decoder.blocks.0.attention.qkv", "decoder.blocks.0.attention.output"):
            attention = CausalSelfAttention(self.plan.config).eval()
        activity = torch.linspace(-1., 1., 96).reshape(1, 3, 32)
        with torch.no_grad():
            initial = attention(activity)
        with mini_linear_learning(((attention.qkv, 0), (attention.output, 0))) as updates:
            train = attention(activity)
            train.square().sum().backward()
            for update in updates:
                latent = update.training_state.primary.l
                self.assertTrue(bool(latent.grad.ne(0).any()))
                with torch.no_grad():
                    latent.sub_(latent.grad.sign() * .05)
                update.publish()
            self.assertEqual((attention.qkv.owner.revision, attention.output.owner.revision), (0, 0))
        self.assertEqual((attention.qkv.owner.revision, attention.output.owner.revision), (1, 1))
        with torch.no_grad():
            self.assertFalse(torch.equal(initial, attention(activity)))
