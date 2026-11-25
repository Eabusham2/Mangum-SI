"""Tiny native16 FFN topology/checkpoint components; never a brain or decoder.

The saved files contain only these synthetic feed-forward operators. No
saved instance is constructed, loaded, trained, sampled or evaluated here.
"""
from __future__ import annotations

import copy
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch


PACKAGE = "_omni_standard_nap_components"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
N = importlib.import_module(PACKAGE + ".model")
M = importlib.import_module(PACKAGE + ".standard_nap_memory")
P = importlib.import_module(PACKAGE + ".native_core_paging")
B = importlib.import_module(PACKAGE + ".bounded_tensor_io")
T = importlib.import_module(PACKAGE + ".ternary_packing")


class StandardNapMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.directory = tempfile.TemporaryDirectory(prefix="omni-standard-nap-components-")
        self.addCleanup(self.directory.cleanup)
        self.pagers = []
        self.addCleanup(lambda: [pager.close() for pager in reversed(self.pagers)])
        forbidden = patch.object(N.OmniDecoder, "__init__", side_effect=AssertionError("full decoder constructor forbidden"))
        forbidden.start(); self.addCleanup(forbidden.stop)
        self.generator = torch.Generator(device="cpu").manual_seed(17)

    def pager(self):
        pager = P.NativeCorePager(Path(self.directory.name) / ("pages-" + str(len(self.pagers))), cpu_hot_bytes=1024 * 1024)
        self.pagers.append(pager)
        return pager

    def root(self, pager, *, loading=False, widths=(2,)):
        root = torch.nn.Module()
        root.blocks = torch.nn.ModuleList()
        with pager.construction(from_checkpoint=loading), N.native_packed_initialization(self.generator):
            for width in widths:
                block = torch.nn.Module(); block.feed_forward = N.SwiGLU(width, 3)
                root.blocks.append(block)
        root.eval(); pager.bind_names((("decoder.", root),))
        return root

    def add(self, root, pager, index=0, level=0, interval=2, rank=1):
        return M._append_native16(root.blocks[index].feed_forward, level, interval, rank,
            generator=self.generator, pager=pager)

    def checkpoint(self, root, name="components.safetensors"):
        path = Path(self.directory.name) / name
        B.atomic_save_tensors_bounded(path, {"decoder." + key: value for key, value in root.state_dict().items()})
        return B.BoundedTensorFile(path)

    def test_zero_output_growth_keeps_original_children_bytes_and_exact_ffn_result(self):
        pager = self.pager(); root = self.root(pager)
        ffn = root.blocks[0].feed_forward
        up, down = ffn.up, ffn.down
        before = {name: value.clone() for name, value in ffn.state_dict().items()}
        values = torch.tensor([[[.4, -.2], [.2, .7]]])
        global_rng = torch.random.get_rng_state().clone()
        with torch.no_grad(): original = ffn(values)
        expert, route, level = self.add(root, pager)
        with torch.no_grad(): self.assertTrue(torch.equal(original, ffn(values)))
        self.assertIs(ffn.up, up); self.assertIs(ffn.down, down)
        for name, value in before.items(): self.assertTrue(torch.equal(ffn.state_dict()[name], value))
        self.assertTrue(torch.equal(global_rng, torch.random.get_rng_state()))
        self.assertEqual(tuple(expert.parameters()), ())
        self.assertIs(type(expert.a), N.PackedAdaptiveBitLinear)
        self.assertIs(type(expert.b), N.PackedAdaptiveBitLinear)
        self.assertIs(type(route), N.PackedAdaptiveBitLinear)
        self.assertEqual((level.rank, level.interval), (1, 2))

    def test_actual_parameter_and_export_census_include_every_added_native_contact(self):
        pager = self.pager(); root = self.root(pager)
        original = sum(owner.logical_ternary_parameter_count for owner in root.modules() if type(owner) is N.PackedAdaptiveBitLinear)
        original_bytes = sum(value.numel() * value.element_size() for value in root.state_dict().values())
        expert, route, _ = self.add(root, pager)
        added = sum(owner.logical_ternary_parameter_count for owner in (expert.a, expert.b, route))
        self.assertEqual(added, 6)
        self.assertEqual(sum(owner.logical_ternary_parameter_count for owner in root.modules() if type(owner) is N.PackedAdaptiveBitLinear), original + added)
        self.assertEqual(sum(value.numel() * value.element_size() for value in root.state_dict().values()) - original_bytes,
            sum(value.numel() * value.element_size() for owner in (expert.a, expert.b, route) for value in owner.state_dict().values()))
        specs = T.collect_module_ternary_tensors({"decoder": root})
        self.assertEqual(len([spec for spec in specs if ".nap_levels." in spec.name]), 3)
        self.assertEqual(sum(spec.values.numel() for spec in specs), original + added)

    def test_explicit_layout_and_core_bytes_roundtrip_without_full_decoder(self):
        source_pager, target_pager = self.pager(), self.pager()
        root = self.root(source_pager)
        expert, route, _ = self.add(root, source_pager)
        expert.b.fill_ternary_(1); route.fill_ternary_(-1)
        self.add(root, source_pager, level=0, interval=2)
        self.add(root, source_pager, level=1, interval=6, rank=2)
        metadata = M.standard_nap_metadata(root)
        reader = self.checkpoint(root)
        target = self.root(target_pager, loading=True)
        old_up = target.blocks[0].feed_forward.up
        global_rng = torch.random.get_rng_state().clone()
        M.restore_standard_nap_memory(target, metadata, core_specs=reader.specs, core_pager=target_pager)
        B.load_module_bounded(target, reader, "decoder.")
        target_pager.finish_load()
        self.assertIs(target.blocks[0].feed_forward.up, old_up)
        self.assertEqual(M.standard_nap_metadata(target), metadata)
        self.assertTrue(target.__dict__[M.PRESENT])
        self.assertTrue(torch.equal(global_rng, torch.random.get_rng_state()))
        for name, value in root.state_dict().items(): self.assertTrue(torch.equal(value, target.state_dict()[name]), name)
        values = torch.tensor([[[.4, -.2], [.2, .7]]])
        with torch.no_grad(): self.assertTrue(torch.equal(root.blocks[0].feed_forward(values), target.blocks[0].feed_forward(values)))

    def test_nested_parent_paths_keep_distinct_layout_and_original_parameter_names(self):
        source_pager, target_pager = self.pager(), self.pager()
        source, target = torch.nn.Module(), torch.nn.Module()
        source.regions, target.regions = torch.nn.ModuleList(), torch.nn.ModuleList()
        for width in (2, 3):
            source_region, target_region = torch.nn.Module(), torch.nn.Module()
            source_region.decoder = self.root(source_pager, widths=(width,))
            target_region.decoder = self.root(target_pager, widths=(width,), loading=True)
            source.regions.append(source_region); target.regions.append(target_region)
            self.add(source_region.decoder, source_pager, rank=width)
        metadata = M.standard_nap_metadata(source)
        self.assertEqual([row["modulePath"] for row in metadata["feedForwards"]],
            ["regions.0.decoder.blocks.0.feed_forward", "regions.1.decoder.blocks.0.feed_forward"])
        reader = self.checkpoint(source)
        M.restore_standard_nap_memory(target, metadata, core_specs=reader.specs, core_pager=target_pager)
        B.load_module_bounded(target, reader, "decoder.")
        target_pager.finish_load()
        self.assertEqual(M.standard_nap_metadata(target), metadata)
        for name, value in source.state_dict().items(): self.assertTrue(torch.equal(value, target.state_dict()[name]), name)
        self.assertIn("decoder.regions.1.decoder.blocks.0.feed_forward.up._packed_forward_weight", reader.specs)

    def test_rich_parallel_contact_pages_survive_nap_component_checkpoint_restore(self):
        source_pager, target_pager = self.pager(), self.pager()
        source = self.root(source_pager); expert, _, _ = self.add(source, source_pager)
        expert.a.add_parallel_connection_(0, 1, sign=1)
        metadata, reader = M.standard_nap_metadata(source), self.checkpoint(source)
        target = self.root(target_pager, loading=True)
        M.restore_standard_nap_memory(target, metadata, core_specs=reader.specs, core_pager=target_pager)
        B.load_module_bounded(target, reader, "decoder."); target_pager.finish_load()
        restored = target.blocks[0].feed_forward.nap_levels[0].experts[0].a
        self.assertEqual(len(restored.parallel_connections), 1)
        self.assertEqual(restored.logical_ternary_parameter_count, expert.a.logical_ternary_parameter_count)
        for name, value in source.state_dict().items(): self.assertTrue(torch.equal(value, target.state_dict()[name]), name)

    def test_isolated_width_geometry_keeps_nap_owners_parallel_pages_masks_and_counters(self):
        source_pager, target_pager = self.pager(), self.pager()
        source = self.root(source_pager)
        base, _, level = self.add(source, source_pager); self.add(source, source_pager)
        base.a.add_parallel_connection_(0, 1, sign=1)
        level.active_experts = (0,); level.observed_tokens = 7; level.last_update_tokens = 3; level.reset_count = 1
        saved, reader = M.standard_nap_metadata(source), self.checkpoint(source)
        target = self.root(target_pager, loading=True, widths=(4,))
        up, down = target.blocks[0].feed_forward.up, target.blocks[0].feed_forward.down
        with target_pager.construction(from_checkpoint=True):
            result = M.prepare_standard_nap_geometry(source, target, core_pager=target_pager, core_specs=reader.specs)
        self.assertEqual(result["feedForwards"][0]["width"], 4)
        self.assertEqual(result["feedForwards"][0]["levels"], saved["feedForwards"][0]["levels"])
        self.assertEqual(set(dict(source.named_modules())), set(dict(target.named_modules())))
        self.assertEqual(set(source.state_dict()), set(target.state_dict()))
        actual = target.blocks[0].feed_forward.nap_levels[0]
        self.assertEqual((actual.experts[0].a.in_features, actual.experts[0].b.out_features), (4, 4))
        self.assertIs(target.blocks[0].feed_forward.up, up); self.assertIs(target.blocks[0].feed_forward.down, down)
        self.assertEqual(M.standard_nap_metadata(source), saved)

    def test_geometry_without_nap_does_not_add_any_contacts_or_marker(self):
        source_pager, target_pager = self.pager(), self.pager()
        source, target = self.root(source_pager), self.root(target_pager, loading=True, widths=(4,))
        children = tuple(target.modules())
        self.assertIsNone(M.prepare_standard_nap_geometry(source, target, core_pager=target_pager))
        self.assertEqual(tuple(target.modules()), children); self.assertNotIn(M.PRESENT, target.__dict__)

    def test_real_parallel_sort_cache_does_not_change_nap_source_but_learned_contact_does(self):
        from contextlib import nullcontext
        S = importlib.import_module(PACKAGE + ".nap_sampling")
        pager = self.pager(); root = self.root(pager); self.add(root, pager)
        # Actual tiny FFN/native pager, wrapped only with the metadata fields
        # required by the real decoder signature method. No decoder is built.
        root.blocks[0].feed_forward.up.add_parallel_connection_(0, 1, sign=1)
        attention = torch.nn.Module(); attention.rotary = torch.nn.Module()
        attention.rotary.register_buffer("inverse_frequency", torch.tensor([1.]))
        attention.query_chunk_tokens = attention.key_chunk_tokens = 1
        root.blocks[0].attention = attention
        root.experts, root.expert_prototypes = torch.nn.ModuleList(), torch.nn.ModuleList()
        root.global_workspace = torch.nn.Identity(); root.global_workspace.slots = root.global_workspace.query_chunk_slots = 1
        root.config = types.SimpleNamespace(max_seq_len=16, vocab_size=259)
        root.native_core_pager = pager; root._working_pager = lambda: None
        root._generation_signature = types.MethodType(N.OmniDecoder._generation_signature, root)
        facade = types.SimpleNamespace(decoder=root, config=root.config, _trainable_modules=lambda: (root,),
            resource_policy=types.SimpleNamespace(reserve_ram=lambda *_args: nullcontext()))
        pager.cool_to_budget(0)
        before = S.policy_source_identity(facade)
        with torch.no_grad(): root.blocks[0].feed_forward(torch.tensor([[[.2, .4]]]))
        self.assertEqual(S.policy_source_identity(facade), before)
        root.blocks[0].feed_forward.up.fill_ternary_(0)
        self.assertNotEqual(S.policy_source_identity(facade), before)

    def test_appending_and_resetting_to_a_training_ffn_never_enables_slow_contacts(self):
        pager = self.pager(); root = self.root(pager); root.train(True)
        base, _, level = self.add(root, pager)
        temporary, route, _ = self.add(root, pager)
        self.assertTrue(root.blocks[0].feed_forward.up.training)
        self.assertTrue(root.blocks[0].feed_forward.down.training)
        self.assertTrue(all(not child.training for child in level.modules()))
        M._reset_native16(root.blocks[0].feed_forward, 0, 1, generator=self.generator, pager=pager, activate=True)
        self.assertTrue(all(not child.training for child in level.modules()))
        self.assertIs(level.experts[0], base)

    def test_inherited_connected_signature_binds_all_leaf_weights_bridges_and_masks(self):
        from contextlib import nullcontext
        C = importlib.import_module(PACKAGE + ".connected_regions")
        S = importlib.import_module(PACKAGE + ".nap_sampling")
        self.assertIs(C.ConnectedOmniDecoder._generation_signature, N.OmniDecoder._generation_signature)
        pager = self.pager()
        left, right = self.root(pager), self.root(pager)
        for child in (left, right):
            self.add(child, pager); self.add(child, pager)
            attention = torch.nn.Module(); attention.rotary = torch.nn.Module()
            attention.rotary.register_buffer("inverse_frequency", torch.tensor([1.]))
            attention.query_chunk_tokens = attention.key_chunk_tokens = 1
            child.blocks[0].attention = attention
        root = torch.nn.Module(); first, second = torch.nn.Module(), torch.nn.Module()
        first.decoder, second.decoder = left, right
        root.regions = torch.nn.ModuleList((first, second))
        root.blocks = C._BorrowedSequence((left.blocks[0], right.blocks[0]))
        root.experts, root.expert_prototypes = C._BorrowedSequence(()), C._BorrowedSequence(())
        with pager.construction(), N.native_packed_initialization(self.generator):
            root.workspace_exchange = N.PackedAdaptiveBitLinear(4, 4, bias=False)
        root.global_workspace = torch.nn.Identity(); root.global_workspace.slots = root.global_workspace.query_chunk_slots = 1
        root.config = types.SimpleNamespace(max_seq_len=16, vocab_size=259)
        root.native_core_pager = pager; root._working_pager = lambda: None
        root._generation_signature = types.MethodType(C.ConnectedOmniDecoder._generation_signature, root)
        pager.bind_names((("decoder.", root),))
        facade = types.SimpleNamespace(decoder=root, config=root.config, _trainable_modules=lambda: (root,),
            resource_policy=types.SimpleNamespace(reserve_ram=lambda *_args: nullcontext()))
        for owner in (left.blocks[0].feed_forward.up, right.blocks[0].feed_forward.up, root.workspace_exchange):
            before = S.policy_source_identity(facade)
            owner.fill_ternary_(0)
            self.assertNotEqual(S.policy_source_identity(facade), before)
        for child in (left, right):
            before = S.policy_source_identity(facade)
            child.blocks[0].feed_forward.nap_levels[0].active_experts = (0,)
            self.assertNotEqual(S.policy_source_identity(facade), before)

    def test_repeated_restore_does_not_duplicate_inherited_contacts(self):
        pager = self.pager(); root = self.root(pager); self.add(root, pager)
        metadata, reader = M.standard_nap_metadata(root), self.checkpoint(root)
        owners = tuple(root.modules()); state = {name: value.clone() for name, value in root.state_dict().items()}
        M.restore_standard_nap_memory(root, metadata, core_specs=reader.specs, core_pager=pager)
        self.assertEqual(tuple(root.modules()), owners)
        for name, value in state.items(): self.assertTrue(torch.equal(value, root.state_dict()[name]))

    def test_empty_old_ffn_has_no_layout_metadata_or_new_owner(self):
        pager = self.pager(); root = self.root(pager)
        owners, keys = tuple(root.modules()), tuple(root.state_dict())
        self.assertIsNone(M.standard_nap_metadata(root))
        self.assertNotIn(M.PRESENT, root.__dict__)
        self.assertNotIn("nap_levels", root.blocks[0].feed_forward._modules)
        self.assertEqual(tuple(root.modules()), owners); self.assertEqual(tuple(root.state_dict()), keys)

    def test_reset_deactivates_retained_slot_and_reinitializes_only_its_native_owners(self):
        pager = self.pager(); root = self.root(pager)
        ffn = root.blocks[0].feed_forward
        original = {name: value.clone() for name, value in ffn.state_dict().items()}
        base, base_route, _ = self.add(root, pager)
        base_before = {name: value.clone() for name, value in base.state_dict().items()}
        expert, route, level = self.add(root, pager)
        expert.b.fill_ternary_(1); route.fill_ternary_(-1)
        old = (expert.a, expert.b, route)
        owners = len(pager._owners); global_rng = torch.random.get_rng_state().clone()
        result = M._reset_native16(ffn, 0, 1, generator=self.generator, pager=pager)
        self.assertEqual(level.active_indices(), (0,))
        self.assertIs(level.experts[0], base); self.assertIs(level.routes[0], base_route)
        for name, value in base_before.items(): self.assertTrue(torch.equal(value, base.state_dict()[name]))
        self.assertEqual(len(level.experts), 2); self.assertEqual(len(level.routes), 2)
        self.assertEqual(len(pager._owners), owners)
        self.assertTrue(all(owner not in pager._owners for owner in old))
        self.assertFalse(result["record"]["active"])
        self.assertEqual(level.reset_count, 1)
        self.assertNotEqual(result["record"]["stateBeforeSha256"], result["record"]["stateAfterSha256"])
        self.assertNotEqual(result["record"]["constructorRngBeforeSha256"], result["record"]["constructorRngAfterSha256"])
        self.assertTrue(torch.equal(global_rng, torch.random.get_rng_state()))
        self.assertEqual(tuple(result["expert"].parameters()), ())
        for name, value in original.items(): self.assertTrue(torch.equal(value, ffn.state_dict()[name]), name)

    def test_reset_slot_can_be_reused_without_adding_a_level_or_permanent_parameter(self):
        pager = self.pager(); root = self.root(pager)
        _, _, level = self.add(root, pager)
        self.add(root, pager)
        ffn = root.blocks[0].feed_forward
        M._reset_native16(ffn, 0, 1, generator=self.generator, pager=pager, activate=False)
        self.assertEqual(level.active_indices(), (0,))
        before = sum(owner.logical_ternary_parameter_count for owner in root.modules() if type(owner) is N.PackedAdaptiveBitLinear)
        result = M._reset_native16(ffn, 0, 1, generator=self.generator, pager=pager, activate=True)
        self.assertTrue(result["record"]["active"])
        self.assertEqual(level.reset_count, 2)
        self.assertEqual(level.active_indices(), (0, 1)); self.assertEqual(len(level.experts), 2)
        self.assertEqual(sum(owner.logical_ternary_parameter_count for owner in root.modules() if type(owner) is N.PackedAdaptiveBitLinear), before)
        values = torch.tensor([[[.1, .2]]])
        with torch.no_grad(): self.assertTrue(torch.equal(level(values), values))

    def test_persistent_base_cannot_be_reset_reused_or_omitted_from_current_state(self):
        pager = self.pager(); root = self.root(pager)
        base, route, level = self.add(root, pager); self.add(root, pager)
        owners, state = tuple(pager._owners), self.generator.get_state().clone()
        for activate in (False, True):
            with self.assertRaisesRegex(ValueError, "base slot zero"):
                M._reset_native16(root.blocks[0].feed_forward, 0, 0, generator=self.generator, pager=pager, activate=activate)
        self.assertEqual(tuple(pager._owners), owners); self.assertTrue(torch.equal(state, self.generator.get_state()))
        self.assertIs(level.experts[0], base); self.assertIs(level.routes[0], route)
        metadata, reader = M.standard_nap_metadata(root), self.checkpoint(root)
        metadata["feedForwards"][0]["levels"][0]["activeExperts"] = [1]
        with self.assertRaisesRegex(ValueError, "base slot zero"):
            M.validate_standard_nap_metadata(metadata, root, core_specs=reader.specs)

    def test_growth_does_not_unfreeze_existing_persistent_base_during_consolidation(self):
        pager = self.pager(); root = self.root(pager)
        ffn = root.blocks[0].feed_forward
        ffn.train()
        base, base_route, _ = self.add(root, pager)
        base.eval(); base_route.eval()
        modes = tuple((module, module.training) for original in (base, base_route) for module in original.modules())
        added, added_route, _ = self.add(root, pager)
        self.assertFalse(added.training); self.assertFalse(added_route.training)
        # Growth creates frozen slow contacts. The explicit native gradient
        # partition, not parent fast-learning mode, grants their next update.
        self.assertTrue(all(module.training == mode for module, mode in modes))

    def test_inactive_temporary_slots_roundtrip_and_new_slots_do_not_reactivate_old_slots(self):
        source_pager, target_pager = self.pager(), self.pager()
        source = self.root(source_pager); self.add(source, source_pager); self.add(source, source_pager)
        M._reset_native16(source.blocks[0].feed_forward, 0, 1, generator=self.generator, pager=source_pager)
        metadata, reader = M.standard_nap_metadata(source), self.checkpoint(source)
        self.assertEqual(metadata["feedForwards"][0]["levels"][0]["activeExperts"], [0])
        target = self.root(target_pager, loading=True)
        M.restore_standard_nap_memory(target, metadata, core_specs=reader.specs, core_pager=target_pager)
        B.load_module_bounded(target, reader, "decoder."); target_pager.finish_load()
        self.assertEqual(target.blocks[0].feed_forward.nap_levels[0].active_indices(), (0,))
        self.add(target, target_pager)
        self.assertEqual(target.blocks[0].feed_forward.nap_levels[0].active_indices(), (0, 2))

    def test_update_cadence_counters_restore_exactly_and_growth_does_not_invent_observations(self):
        source_pager, target_pager = self.pager(), self.pager()
        source = self.root(source_pager); _, _, level = self.add(source, source_pager)
        level.observed_tokens, level.last_update_tokens, level.reset_count = 17, 12, 3
        self.add(source, source_pager)
        self.assertEqual((level.observed_tokens, level.last_update_tokens, level.reset_count), (17, 12, 3))
        metadata, reader = M.standard_nap_metadata(source), self.checkpoint(source)
        target = self.root(target_pager, loading=True)
        M.restore_standard_nap_memory(target, metadata, core_specs=reader.specs, core_pager=target_pager)
        restored = target.blocks[0].feed_forward.nap_levels[0]
        self.assertEqual((restored.observed_tokens, restored.last_update_tokens, restored.reset_count), (17, 12, 3))
        for key, value in (("observedTokens", -1), ("lastUpdateTokens", 18), ("resetCount", True)):
            changed = copy.deepcopy(metadata); changed["feedForwards"][0]["levels"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                M.validate_standard_nap_metadata(changed, source, core_specs=reader.specs)

    def test_invalid_active_masks_and_implicit_removed_slots_fail_before_allocation(self):
        pager = self.pager(); root = self.root(pager); self.add(root, pager)
        metadata, reader = M.standard_nap_metadata(root), self.checkpoint(root)
        for active in ([], [True], [-1], [1], [0, 0], "0", None):
            changed = copy.deepcopy(metadata); changed["feedForwards"][0]["levels"][0]["activeExperts"] = active
            with self.subTest(active=active), self.assertRaisesRegex(ValueError, "sorted unique"):
                M.validate_standard_nap_metadata(changed, root, core_specs=reader.specs)
        for field in ("activeExperts", "observedTokens", "lastUpdateTokens", "resetCount"):
            incomplete = copy.deepcopy(metadata)
            del incomplete["feedForwards"][0]["levels"][0][field]
            with self.subTest(missing=field), self.assertRaisesRegex(ValueError, "unknown field"):
                M.validate_standard_nap_metadata(incomplete, root, core_specs=reader.specs)

    def test_reset_refuses_active_native_readers_without_replacing_a_slot(self):
        pager = self.pager(); root = self.root(pager); self.add(root, pager); expert, route, level = self.add(root, pager)
        before = self.generator.get_state().clone()
        with pager.use(expert.a, torch.device("cpu")):
            with self.assertRaisesRegex(RuntimeError, "waits for existing native activity"):
                M._reset_native16(root.blocks[0].feed_forward, 0, 1, generator=self.generator, pager=pager)
        self.assertIs(level.experts[1], expert); self.assertIs(level.routes[1], route)
        self.assertTrue(torch.equal(before, self.generator.get_state()))

    def test_reset_constructor_failure_keeps_original_slot_mask_rng_and_owners(self):
        pager = self.pager(); root = self.root(pager); self.add(root, pager); expert, route, level = self.add(root, pager)
        owners, mask, rng = tuple(pager._owners), level.active_indices(), self.generator.get_state().clone()
        def fail_after_a(replacement, width, rank):
            torch.nn.Module.__init__(replacement)
            replacement.a = N.PackedAdaptiveBitLinear(width, rank, bias=False)
            raise RuntimeError("reset fixture failed")
        with patch.object(M.NapLowRankExpert, "__init__", fail_after_a):
            with self.assertRaisesRegex(RuntimeError, "reset fixture failed"):
                M._reset_native16(root.blocks[0].feed_forward, 0, 1, generator=self.generator, pager=pager)
        self.assertEqual(tuple(pager._owners), owners); self.assertEqual(level.active_indices(), mask)
        self.assertIs(level.experts[1], expert); self.assertIs(level.routes[1], route)
        self.assertTrue(torch.equal(rng, self.generator.get_state()))

    def test_invalid_metadata_is_rejected_before_constructor_allocation(self):
        pager = self.pager(); source = self.root(pager); self.add(source, pager)
        metadata, reader = M.standard_nap_metadata(source), self.checkpoint(source)
        target_pager = self.pager(); target = self.root(target_pager, loading=True)
        cases = []
        for field, value in (("version", True), ("format", "different"), ("extra", 1)):
            changed = copy.deepcopy(metadata); changed[field] = value; cases.append(changed)
        for field, value in (("rank", 3), ("updateInterval", 0), ("experts", 10 ** 9)):
            changed = copy.deepcopy(metadata); changed["feedForwards"][0]["levels"][0][field] = value; cases.append(changed)
        changed = copy.deepcopy(metadata); changed["feedForwards"][0]["modulePath"] = "../outside"; cases.append(changed)
        changed = copy.deepcopy(metadata); changed["feedForwards"][0]["width"] = 4; cases.append(changed)
        before = tuple(target_pager._owners)
        for changed in cases:
            with self.subTest(value=changed), self.assertRaises(ValueError):
                M.restore_standard_nap_memory(target, changed, core_specs=reader.specs, core_pager=target_pager)
            self.assertEqual(tuple(target_pager._owners), before)
        self.assertNotIn("nap_levels", target.blocks[0].feed_forward._modules)

    def test_saved_geometry_and_dtype_are_bound_to_each_native_factor(self):
        pager = self.pager(); root = self.root(pager); self.add(root, pager)
        metadata, reader = M.standard_nap_metadata(root), self.checkpoint(root)
        name = "decoder.blocks.0.feed_forward.nap_levels.0.experts.0.a._connection_state"
        for replacement in (None, types.SimpleNamespace(shape=(1, 2), dtype=torch.float32),
                            types.SimpleNamespace(shape=(1, 3), dtype=torch.uint8)):
            specs = dict(reader.specs)
            if replacement is None: specs.pop(name)
            else: specs[name] = replacement
            with self.assertRaisesRegex(ValueError, "shape/dtype"):
                M.validate_standard_nap_metadata(metadata, root, core_specs=specs)

    def test_foreign_missing_or_aliased_memory_owners_are_rejected(self):
        pager = self.pager(); root = self.root(pager, widths=(2, 2))
        expert, route, level = self.add(root, pager)
        root.blocks[1].feed_forward._modules["nap_levels"] = root.blocks[0].feed_forward.nap_levels
        with self.assertRaisesRegex(ValueError, "aliases"): M.standard_nap_metadata(root)
        root.blocks[1].feed_forward._modules.pop("nap_levels")
        level.routes._modules["0"] = torch.nn.Linear(2, 1, bias=False)
        with self.assertRaisesRegex(ValueError, "native16"): M.standard_nap_metadata(root)
        level.routes._modules["0"] = route
        root.other = level
        # Shared module traversal skips aliases, but unregistered replacement
        # schemas cannot supply any extra foreign FP contact under the level.
        root.other = M.NapMemoryLevel(2, 1, 4)
        with self.assertRaisesRegex(ValueError, "outside"): M.standard_nap_metadata(root)

    def test_failed_component_constructor_restores_rng_old_modules_and_pager_owners(self):
        pager = self.pager(); root = self.root(pager)
        ffn, original = root.blocks[0].feed_forward, tuple(pager._owners)
        before = self.generator.get_state().clone()
        def fail_after_a(expert, width, rank):
            torch.nn.Module.__init__(expert)
            expert.a = N.PackedAdaptiveBitLinear(width, rank, bias=False)
            raise RuntimeError("component constructor failed")
        with patch.object(M.NapLowRankExpert, "__init__", fail_after_a):
            with self.assertRaisesRegex(RuntimeError, "constructor failed"): self.add(root, pager)
        self.assertEqual(tuple(pager._owners), original)
        self.assertNotIn("nap_levels", ffn._modules)
        self.assertTrue(torch.equal(before, self.generator.get_state()))

    def test_load_hooks_precede_core_restore_and_save_is_absent_for_untouched_brains(self):
        root = Path(__file__).resolve().parents[2]
        brain = (root / "engine/omni_core/brain.py").read_text()
        restore = brain.index('if metadata.get("nap_memory") is not None:')
        self.assertLess(restore, brain.index('core_reader = BoundedTensorFile(engine_path / "core.safetensors")', restore))
        metadata = brain[brain.index("    def _metadata("):brain.index("    def stage_distributed_training_seal")]
        self.assertIn('if self.decoder.__dict__.get("_standard_nap_memory_present", False):', metadata)
        self.assertIn("**standard_nap", metadata)
        merge = (root / "engine/omni_core/full_merge.py").read_text()
        self.assertLess(merge.index('if saved.get("nap_memory") is not None:'), merge.index("        if not restoring_checkpoint:"))


if __name__ == "__main__": unittest.main()
