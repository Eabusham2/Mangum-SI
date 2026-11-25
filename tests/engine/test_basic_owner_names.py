"""Actual PyTorch numeric module paths, no neural/ABI computation."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from omni_core import brain as B, model as M
from omni_core.basic_packed_owner import BasicPackedOwner
from omni_core.basic_ternary_codec import iter_pack_scales, iter_pack_trits
from omni_core.basic_ternary_layout import BasicOwnerLayout
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import MIB, ResourcePolicy


class BasicOwnerNameCases(unittest.TestCase):
    def test_real_modulelist_numeric_path_binds_and_reads_without_kernel_or_brain(self):
        with ExitStack() as scope:
            for kind in (B.AdaptiveBrain, M.OmniDecoder):
                scope.enter_context(patch.object(kind, "__init__", side_effect=AssertionError("no full constructor")))
            root = Path(scope.enter_context(tempfile.TemporaryDirectory(prefix="omni-basic-module-name-")))
            policy = ResourcePolicy(root, ram_reserve_bytes=MIB,
                shared_resource_owner_id="basic-module-name", shared_storage_pool_bytes=2 * MIB)
            self.assertIsNone(policy.reading_provider)
            pager = NativeCorePager(root / "pages", cpu_hot_bytes=65536, resource_policy=policy)
            scope.callback(pager.close)
            layout = BasicOwnerLayout(2, 2)
            codes = b"".join(iter_pack_trits((-1, 0, 1, 0), 4))
            scales = b"".join(iter_pack_scales((1.,), 1))
            with pager.construction():
                owner = BasicPackedOwner(layout, policy=policy, owner_id="decoder.blocks.0",
                    codes=codes, scales=scales)
            scope.callback(owner.close)
            tree = torch.nn.Module()
            tree.blocks = torch.nn.ModuleList((owner,))
            self.assertIn("blocks.0", dict(tree.named_modules()))
            pager.bind_names((("decoder.", tree),))
            self.assertEqual(pager._owners[owner].name, owner.owner_id)
            with torch.no_grad(), owner.read_source(torch.ones((1, 2))) as source:
                self.assertIs(source.require(), source)
            self.assertIsNone(owner._kernel)  # No compilation or arithmetic fallback.
            self.assertEqual(pager._owners[owner].pins, 0)
            owner.close()
            for invalid in ("", ".blocks.0", "decoder..0", "decoder.blocks.", "decoder/blocks/0", "decoder.0\0"):
                with pager.construction(), self.assertRaises(ValueError):
                    BasicPackedOwner(layout, policy=policy, owner_id=invalid, codes=codes, scales=scales)


if __name__ == "__main__":
    unittest.main()
