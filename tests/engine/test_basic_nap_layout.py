"""Nap Basic layout/recipe DATA only; no native brain constructor or learning."""
import copy
import math
import struct
import unittest
from unittest.mock import patch

from omni_core import brain as B, model as M
from omni_core.config import OmniConfig
from omni_core.basic_brain_factory import build_basic_brain_plan, basic_brain_plan_record
from omni_core.basic_brain_growth_layout import (BasicBrainGrowthEntry, basic_growth_entry_record,
    basic_growth_record, basic_growth_entry_recipe, parse_basic_growth_entries, basic_nap_growth_layout)
from omni_core.basic_connected_layout import (BasicConnectedOwner, owner_record, make_basic_connected_architecture)
from omni_core.basic_connected_growth import parse_basic_connected_growth_record
from omni_core.basic_nap_layout import (validate_basic_nap_layout, current_basic_nap_layout, prefix_basic_nap_layouts)
from omni_core.basic_ternary_layout import BasicOwnerLayout
from omni_core.basic_whole_brain_catalog import _growth_data


def owner(name, rows, columns, *, stream="root", initial=None):
    bits = struct.unpack("<H", struct.pack("<e", math.sqrt(3. / (rows + columns))))[0]
    return owner_record(BasicConnectedOwner(name, BasicOwnerLayout(rows, columns, False), bits, stream, None, initial))


def source_owners(experts=0, *, prefix="decoder.blocks.0.feed_forward", stream="root"):
    values = [owner(prefix + ".up", 8, 4, stream=stream), owner(prefix + ".down", 4, 4, stream=stream),
        owner("decoder.blocks.0.attention.qkv", 12, 4, stream=stream),
        owner("decoder.blocks.0.attention_norm.scale_delta.owner", 1, 4, stream=stream),
        owner("memory_bridge", 4, 16, stream=stream)]
    for index in range(experts): values.extend(pair_owners(prefix, 0, index, stream=stream))
    return values


def pair_owners(prefix, level, expert, *, stream="root"):
    base = prefix + ".nap_levels." + str(level)
    pair = base + ".experts." + str(expert)
    return [owner(pair + ".a", 2, 4, stream=stream), owner(pair + ".b", 4, 2, stream=stream, initial=0),
        owner(base + ".routes." + str(expert), 1, 4, stream=stream, initial=0)]


def layout(path="decoder.blocks.0.feed_forward", experts=1):
    return {"format": "omni-basic-nap-memory-layout", "version": 1, "feedForwards": [{"modulePath": path,
        "width": 4, "levels": [{"updateInterval": 2, "rank": 2, "experts": experts}]}]}


def descriptor(nap=True):
    fields = ("metadataSha256", "stateGeneration", "generationManifestSha256", "domainSha256", "birthSha256",
        "completeStateSha256", "constructorSha256")
    regions = [{"regionId": "r" + str(index), "sourceId": "p" + str(index), "formatVersion": 6,
        **{name: str(index + 1) * 64 for name in fields}, "rngStreams": [{"streamId": "root", "bytes": 16, "sha256": "a" * 64}],
        "dModel": 4, "vsaDimensions": 16, "owners": source_owners(1 if nap and index == 0 else 0)} for index in range(2)]
    shape = dict(dModel=8, vsaDimensions=32, vocabSize=261, regions=2, newRootLayers=1, newRootFeedForward=16,
        newRootHeads=2, routerNeurons=8, workingMemoryItems=8, maxSequenceLength=8, liquidSteps=1, liquidMode="cfc",
        modalityChannels=2, imageSize=8, audioSamples=16, videoFrames=1, seed=7)
    return make_basic_connected_architecture(connected_descriptor_sha256="c" * 64, shape=shape, regions=regions,
        parents=[{"parentId": "p" + str(index), "regionId": "r" + str(index), "generationSha256": "d" * 64} for index in range(2)],
        hardware_tier="micro", sizing={}, nap_memory=layout("decoder.regions.0.decoder.blocks.0.feed_forward") if nap else None)


class BasicNapLayoutCases(unittest.TestCase):
    def setUp(self):
        self.brain = patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("brain construction forbidden"))
        self.decoder = patch.object(M.OmniDecoder, "__init__", side_effect=AssertionError("decoder construction forbidden"))
        self.brain.start(); self.decoder.start()
        self.addCleanup(self.brain.stop); self.addCleanup(self.decoder.stop)

    def plan(self):
        return build_basic_brain_plan(OmniConfig(d_model=4, idea_dim=4, vsa_dim=16, n_layers=1,
            n_heads=2, d_ff=8, router_neurons=4, max_seq_len=8, modality_channels=2,
            image_size=8, audio_samples=16, video_frames=2, working_memory_slots=8))

    def test_solo_receipt_round_trip_counts_only_three_new_plain_owners(self):
        plan = self.plan()
        entries = (BasicBrainGrowthEntry("nap-expert", 0, 1, 8, (0, 0, 2, 2)),
            BasicBrainGrowthEntry("nap-expert", 1, 1, 8, (0, 0, 2, 2)))
        record = basic_growth_record(plan, entries)
        self.assertEqual((record["version"], record["experts"], record["layers"]), (2, 0, 1))
        self.assertEqual(len(record["owners"]), 6)
        self.assertEqual(parse_basic_growth_entries(record, plan), entries)
        requests, recipes, buffers = basic_growth_entry_recipe(plan, entries[0])
        self.assertEqual(tuple((item.declaration.layout.rows, item.declaration.layout.columns, item.declaration.layout.bias)
            for item in recipes), ((2, 4, False), (4, 2, False), (1, 4, False)))
        self.assertEqual(tuple(item.initial_level for item in requests), (None, 0, 0))
        self.assertEqual(buffers, ())
        _growth_data(record, basic_brain_plan_record(plan), {"owners": []})

    def test_never_nap_growth_keeps_legacy_wire_shape_and_version(self):
        plan = self.plan(); record = basic_growth_record(plan, ())
        self.assertEqual(record, {"format": "omni-basic-decoder-growth", "version": 1, "bornLayers": 1,
            "experts": 0, "layers": 1, "entries": [], "owners": []})
        entry = BasicBrainGrowthEntry("expert", 0, 1, 8)
        self.assertEqual(set(basic_growth_entry_record(entry)), {"kind", "first", "count", "contextTokens"})
        value = descriptor(False)
        self.assertNotIn("napMemory", value)

    def test_receiving_memory_hierarchy_rejects_missing_or_duplicate_frontiers(self):
        plan = self.plan()
        for entry in (BasicBrainGrowthEntry("nap-expert", 1, 1, 8, (0, 0, 2, 2)),
                      BasicBrainGrowthEntry("nap-expert", 0, 1, 8, (0, 1, 2, 2)),
                      BasicBrainGrowthEntry("nap-expert", 0, 1, 8, (1, 0, 2, 2)),
                      BasicBrainGrowthEntry("nap-expert", 0, 1, 8, (0, 0, 2, 5))):
            with self.subTest(entry=entry), self.assertRaises(ValueError): basic_growth_record(plan, (entry,))
        first = BasicBrainGrowthEntry("nap-expert", 0, 1, 8, (0, 0, 2, 2))
        with self.assertRaises(ValueError): basic_growth_record(plan, (first, first))
        with self.assertRaises(ValueError):
            basic_growth_record(plan, (first, BasicBrainGrowthEntry("nap-expert", 0, 1, 8, (0, 1, 3, 2))))

    def test_explicit_born_layout_covers_every_actual_a_b_and_route(self):
        value = descriptor()
        self.assertEqual(validate_basic_nap_layout(value["napMemory"], value["owners"], connected=True), value["napMemory"])
        with self.assertRaises(ValueError): validate_basic_nap_layout(None, value["owners"], connected=True)
        changed = copy.deepcopy(value["napMemory"]); changed["feedForwards"][0]["levels"][0]["experts"] = 2
        with self.assertRaises(ValueError): validate_basic_nap_layout(changed, value["owners"], connected=True)
        missing = [owner for owner in value["owners"] if not owner["name"].endswith("nap_levels.0.routes.0")]
        with self.assertRaises(ValueError): validate_basic_nap_layout(value["napMemory"], missing, connected=True)

    def test_solo_current_layout_and_nested_merge_prefix_preserve_cadence(self):
        entry = BasicBrainGrowthEntry("nap-expert", 0, 1, 8, (0, 0, 2, 2))
        metadata = {"config": {"native_architecture": {"formatVersion": 6}, "d_model": 4}}
        current = current_basic_nap_layout(metadata, {"growth": {"entries": [basic_growth_entry_record(entry)]}}, source_owners(1))
        self.assertEqual(current, layout())
        merged = prefix_basic_nap_layouts((current, None))
        nested = prefix_basic_nap_layouts((merged, None))
        self.assertEqual(nested["feedForwards"][0]["modulePath"],
            "decoder.regions.0.decoder.regions.0.decoder.blocks.0.feed_forward")
        self.assertEqual(nested["feedForwards"][0]["levels"], current["feedForwards"][0]["levels"])

    def test_connected_postbirth_append_does_not_duplicate_born_contacts(self):
        value = descriptor(); path = "decoder.regions.0.decoder"
        original = next(owner for owner in value["owners"] if owner["name"] == "decoder.regions.0.memory_bridge")
        entry = BasicBrainGrowthEntry("nap-expert", 1, 1, 8, (0, 0, 2, 2))
        added = pair_owners(path + ".blocks.0.feed_forward", 0, 1, stream=original["rngStream"])
        owners = [*value["owners"], *added]
        growth = {"format": "omni-basic-connected-decoder-growth", "version": 2, "leaves": [{"modulePath": path,
            "streamId": original["rngStream"], "bornLayers": 1, "bornExperts": 0, "layers": 1, "experts": 0,
            "entries": [basic_growth_entry_record(entry)], "owners": [item["name"] for item in added]}]}
        parsed = parse_basic_connected_growth_record(growth, value, owners)
        self.assertEqual(parsed[0].entries, (entry,))
        current = current_basic_nap_layout({"config": {"native_architecture": value}}, {"growth": growth}, owners)
        self.assertEqual(current["feedForwards"][0]["levels"][0]["experts"], 2)
        wrong = copy.deepcopy(growth); wrong["leaves"][0]["entries"][0]["first"] = 0
        with self.assertRaises(ValueError): parse_basic_connected_growth_record(wrong, value, owners)
        self.assertEqual(basic_nap_growth_layout((entry,), initial={0: ((2, 2, 1),)}), {0: ((2, 2, 2),)})


if __name__ == "__main__": unittest.main()
