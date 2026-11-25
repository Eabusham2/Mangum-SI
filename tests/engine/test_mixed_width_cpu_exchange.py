"""Real packed bridge owners only, with no decoder or brain construction."""

import gc
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from omni_core import connected_regions as R, model as M, native_core_paging as P, offload as O
from omni_core import parallel_regions as W, working_attention_paging as A
from omni_core.standard_cpu_swiglu import TARGET_RUNTIME


@unittest.skipUnless(TARGET_RUNTIME, "requires the measured M1 host profile")
class MixedWidthCPUExchange(unittest.TestCase):
    @torch.no_grad()
    def test_exact_ragged_destinations_use_two_stock_thread_groups_and_honor_hooks(self):
        root = Path(self.enterContext(TemporaryDirectory(prefix="omni-ragged-projection-fixture-")))
        policy = O.ResourcePolicy(root, ram_reserve_bytes=O.MIB, disk_reserve_bytes=0,
            shared_resource_owner_id="mixed-width-bridge-test", shared_storage_pool_bytes=32 * O.MIB,
            execution_device="cpu")
        if policy.status(fresh_memory_sample=True)["ramAdmissionVerified"] is not True:
            self.skipTest("real RAM admission is unavailable")
        pager = P.NativeCorePager(root / "weights", cpu_hot_bytes=16 * O.MIB,
            resource_policy=policy, chunk_bytes=65536)
        working = A.WorkingAttentionPager(root / "activity", page_tokens=16, resource_policy=policy,
            resident_budget_bytes=4 * O.MIB, scratch_budget_bytes=8 * O.MIB,
            device_tile_budget_bytes=32 * O.MIB, compute_device=torch.device("cpu"))
        self.addCleanup(pager.close)
        self.addCleanup(working.close)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(4)  # Stock worker setting; the route must not change it.
        with M.native_packed_initialization(torch.Generator().manual_seed(1717)), pager.construction():
            exchange = R.RegionExchange((512, 768, 1024)).eval()
        pager.bind_names((("exchange.", exchange),))
        for index, bridge in enumerate(exchange.bridges.values()):
            bridge.fill_ternary_(1 if index % 2 else -1)
        x = (torch.arange(64 * 2304, dtype=torch.float32).reshape(1, 64, 2304).remainder(57) - 22) / 13
        with working.activate():
            with patch.object(R, "_maybe_mixed_width_cpu_exchange", return_value=None):
                expected = exchange(x)
            self.assertFalse(torch.equal(expected, x))
            gc.collect()
            with patch.object(W, "independent_region_wave", wraps=W.independent_region_wave) as wave:
                result = exchange(x)
                self.assertTrue(torch.equal(result.view(torch.uint8), expected.view(torch.uint8)))
                wave.assert_called_once()
                self.assertEqual(len(wave.call_args.args[0]), 2)
                self.assertEqual(torch.get_num_threads(), 4)
                called = []
                bridge = exchange.bridges["r1_to_r0"]
                hook = bridge.register_forward_hook(lambda *_: called.append("original"))
                try:
                    observed = exchange(x)
                finally:
                    hook.remove()
                self.assertEqual(called, ["original"])
                self.assertTrue(torch.equal(observed.view(torch.uint8), expected.view(torch.uint8)))
                wave.assert_called_once()
