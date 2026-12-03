"""Existing native FFN/bridge selection; no Brain/Decoder construction or run."""
import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch


PACKAGE = "_omni_nap_core_target_components"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
M = importlib.import_module(PACKAGE + ".model")
T = importlib.import_module(PACKAGE + ".nap_core_targets")


class NapCoreTargetTests(unittest.TestCase):
    def setUp(self):
        forbidden = patch.object(M.OmniDecoder, "__init__", side_effect=AssertionError("no full decoder construction"))
        forbidden.start(); self.addCleanup(forbidden.stop)

    def leaf(self):
        root = torch.nn.Module(); block = torch.nn.Module()
        with M.native_packed_initialization(torch.Generator().manual_seed(7)):
            block.feed_forward = M.SwiGLU(2, 3)
        root.blocks = torch.nn.ModuleList((block,))
        return root

    def test_selects_real_original_ffn_up_down_without_changing_geometry_modes_or_bytes(self):
        decoder = self.leaf(); decoder.train()
        brain = types.SimpleNamespace(decoder=decoder)
        before = tuple((id(node), tuple(node._modules), node.training) for node in decoder.modules())
        tensors = {name: value.clone() for name, value in decoder.state_dict().items()}
        targets = T.select_nap_core_targets(brain)
        self.assertEqual([path for path, _ in targets], ["decoder.blocks.0.feed_forward.down", "decoder.blocks.0.feed_forward.up"])
        self.assertEqual({id(owner) for _, owner in targets}, {id(decoder.blocks[0].feed_forward.up), id(decoder.blocks[0].feed_forward.down)})
        self.assertEqual(tuple((id(node), tuple(node._modules), node.training) for node in decoder.modules()), before)
        self.assertTrue(all(torch.equal(value, decoder.state_dict()[name]) for name, value in tensors.items()))

    def test_connected_selection_includes_both_existing_regions_and_shared_bridge(self):
        decoder = torch.nn.Module(); regions = []
        for _ in range(2):
            region = torch.nn.Module(); region.decoder = self.leaf(); regions.append(region)
        decoder.regions = torch.nn.ModuleList(regions)
        with M.native_packed_initialization(torch.Generator().manual_seed(9)):
            decoder.workspace_exchange = M.PackedAdaptiveBitLinear(4, 4, bias=False)
        paths = [path for path, _ in T.select_nap_core_targets(types.SimpleNamespace(decoder=decoder))]
        self.assertEqual(len(paths), 5)
        for index in range(2):
            self.assertIn("decoder.regions." + str(index) + ".decoder.blocks.0.feed_forward.up", paths)
            self.assertIn("decoder.regions." + str(index) + ".decoder.blocks.0.feed_forward.down", paths)
        self.assertIn("decoder.workspace_exchange", paths)

    def test_saved_receiving_base_is_durable_without_selecting_temporary_slots(self):
        old = importlib.import_module(PACKAGE + ".nap_memory")
        decoder = self.leaf(); ffn = decoder.blocks[0].feed_forward
        with M.native_packed_initialization(torch.Generator().manual_seed(11)):
            level = old.NapMemoryLevel(2, 1, 2)
            expert = old.NapLowRankExpert(2, 1)
            level.experts.append(expert); level.routes.append(M.PackedAdaptiveBitLinear(2, 1, bias=False))
        ffn.nap_levels = torch.nn.ModuleList((level,))
        nodes = tuple(decoder.modules())
        targets = T.select_nap_core_targets(types.SimpleNamespace(decoder=decoder))
        self.assertEqual(len(targets), 5)
        memory = [path for path, _ in targets if ".nap_levels." in path]
        self.assertEqual(memory, ["decoder.blocks.0.feed_forward.nap_levels.0.experts.0.a",
            "decoder.blocks.0.feed_forward.nap_levels.0.experts.0.b", "decoder.blocks.0.feed_forward.nap_levels.0.routes.0"])
        self.assertEqual(tuple(decoder.modules()), nodes); self.assertIs(ffn.nap_levels[0].experts[0], expert)

    def test_exact_target_binding_rejects_replaced_or_extra_core_owner(self):
        decoder = self.leaf(); brain = types.SimpleNamespace(decoder=decoder)
        original = T.select_nap_core_targets(brain)
        T.require_nap_core_targets(brain, original)
        with M.native_packed_initialization(torch.Generator().manual_seed(13)):
            decoder.extra = M.PackedAdaptiveBitLinear(2, 2, bias=False)
        with self.assertRaisesRegex(ValueError, "identities changed"):
            T.require_nap_core_targets(brain, original)
        del decoder.extra
        foreign = self.leaf()
        with self.assertRaisesRegex(ValueError, "identities changed"):
            T.require_nap_core_targets(types.SimpleNamespace(decoder=foreign), original)

    def test_clone_resolution_uses_its_own_native_objects_at_exact_original_paths(self):
        one, two = types.SimpleNamespace(decoder=self.leaf()), types.SimpleNamespace(decoder=self.leaf())
        source = T.select_nap_core_targets(one)
        actual = T.resolve_nap_core_targets(two, [path for path, _ in source])
        self.assertEqual([path for path, _ in actual], [path for path, _ in source])
        self.assertTrue(all(left is not right for (_, left), (_, right) in zip(source, actual)))
        self.assertEqual(T.nap_target_paths_sha256(source), T.nap_target_paths_sha256(actual))
        with self.assertRaisesRegex(ValueError, "original native projection paths"):
            T.resolve_nap_core_targets(two, ["decoder.other"])

    def test_cannot_silently_omit_original_ffn_using_an_unsupported_float_owner(self):
        decoder = self.leaf()
        decoder.blocks[0].feed_forward.up = torch.nn.Linear(2, 6)
        with self.assertRaisesRegex(ValueError, "omit or substitute"):
            T.select_nap_core_targets(types.SimpleNamespace(decoder=decoder))

    def test_shared_module_alias_selects_one_actual_authority(self):
        decoder = self.leaf(); decoder.borrowed = decoder.blocks[0].feed_forward.up
        targets = T.select_nap_core_targets(types.SimpleNamespace(decoder=decoder))
        self.assertEqual(len(targets), 2); self.assertEqual(len({id(owner) for _, owner in targets}), 2)

    def test_empty_core_is_not_replaced_by_new_adapter_construction(self):
        decoder = torch.nn.Module()
        with self.assertRaisesRegex(ValueError, "existing projections"):
            T.select_nap_core_targets(types.SimpleNamespace(decoder=decoder))
        self.assertEqual(decoder._modules, {})

    def test_selected_owner_hash_has_same_canonical_name_order_as_native_proof(self):
        one = {"name": "z", "shape": [2, 3], "bias": False, "family": "standard"}
        two = {"name": "a", "shape": [3, 2], "bias": True, "family": "standard"}
        proof = importlib.import_module(PACKAGE + ".nap_evolution_proof")
        self.assertEqual(T.nap_selected_owners_sha256((one, two)), proof.proof_sha256([two, one]))
        self.assertEqual(T.nap_selected_owners_sha256((one, two)), T.nap_selected_owners_sha256((two, one)))

    def add_head(self, root):
        with M.native_packed_initialization(torch.Generator().manual_seed(29)):
            root.language_head = M.PackedAdaptiveBitLinear(2, 3, bias=False)

    def test_shallow_timescales_keep_whole_ffn_slow_and_real_existing_head_fast(self):
        root = self.leaf(); self.add_head(root); brain = types.SimpleNamespace(decoder=root)
        before = tuple(root.modules())
        targets = T.select_nap_core_targets(brain); groups = T.build_nap_parameter_groups(brain)
        self.assertEqual([(row["groupId"], row["period"]) for row in groups], [("fast", 1), ("slow", 20)])
        paths = {row["groupId"]: [targets[index][0] for index in row["targetIndices"]] for row in groups}
        self.assertEqual(paths["fast"], ["decoder.language_head"])
        self.assertEqual(paths["slow"], ["decoder.blocks.0.feed_forward.down", "decoder.blocks.0.feed_forward.up"])
        self.assertEqual(tuple(root.modules()), before)

    def test_depth_groups_cover_every_existing_owner_once_with_divisible_periods(self):
        root = self.leaf(); root.blocks.extend((self.leaf().blocks[0], self.leaf().blocks[0])); self.add_head(root)
        brain = types.SimpleNamespace(decoder=root); targets = T.select_nap_core_targets(brain)
        groups = T.build_nap_parameter_groups(brain)
        self.assertEqual([(row["groupId"], row["period"]) for row in groups], [("fast", 1), ("medium", 4), ("slow", 20)])
        indices = [index for row in groups for index in row["targetIndices"]]
        self.assertEqual(sorted(indices), list(range(len(targets))))
        for index, group in enumerate(groups):
            paths = [targets[position][0] for position in group["targetIndices"]]
            self.assertIn("decoder.blocks." + str(index) + ".feed_forward.up", paths)
            self.assertIn("decoder.blocks." + str(index) + ".feed_forward.down", paths)

    def test_tied_ffn_pairs_receive_one_slowest_requested_group_not_competing_clocks(self):
        root = self.leaf(); root.blocks.extend((self.leaf().blocks[0], self.leaf().blocks[0])); self.add_head(root)
        root.blocks[2].feed_forward = root.blocks[0].feed_forward
        brain = types.SimpleNamespace(decoder=root); targets = T.select_nap_core_targets(brain)
        groups = T.build_nap_parameter_groups(brain)
        slow = next(row for row in groups if row["groupId"] == "slow")
        self.assertEqual([targets[index][0] for index in slow["targetIndices"]],
            ["decoder.blocks.0.feed_forward.down", "decoder.blocks.0.feed_forward.up"])
        all_indices = [index for row in groups for index in row["targetIndices"]]
        self.assertEqual(len(all_indices), len(set(all_indices)))

    def test_connected_regions_use_local_depth_bands_without_splitting_a_shallow_ffn(self):
        root = torch.nn.Module(); first, second = torch.nn.Module(), torch.nn.Module()
        first.decoder, second.decoder = self.leaf(), self.leaf()
        second.decoder.blocks.extend((self.leaf().blocks[0], self.leaf().blocks[0]))
        root.regions = torch.nn.ModuleList((first, second)); self.add_head(root)
        brain = types.SimpleNamespace(decoder=root); targets = T.select_nap_core_targets(brain)
        groups = T.build_nap_parameter_groups(brain)
        slow = next(row for row in groups if row["groupId"] == "slow")
        paths = [targets[index][0] for index in slow["targetIndices"]]
        for suffix in ("up", "down"):
            self.assertIn("decoder.regions.0.decoder.blocks.0.feed_forward." + suffix, paths)
            self.assertIn("decoder.regions.1.decoder.blocks.2.feed_forward." + suffix, paths)

    def test_no_distinct_existing_groups_or_invalid_periods_do_not_add_a_layer(self):
        root = self.leaf(); brain = types.SimpleNamespace(decoder=root); before = tuple(root.modules())
        with self.assertRaisesRegex(ValueError, "distinct existing fast and slow"):
            T.build_nap_parameter_groups(brain)
        self.assertEqual(tuple(root.modules()), before)
        for periods in ((1, 4), (True, 4, 20), (1, 4, 18), (2, 4, 20), (1, 1, 20)):
            with self.subTest(periods=periods), self.assertRaises(ValueError): T.validate_nap_update_intervals(periods)


if __name__ == "__main__": unittest.main()
