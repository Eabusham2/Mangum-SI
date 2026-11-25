"""New used-address DATA controls only: no Root/MSS/model/Source fixture."""
import struct
import unittest

from omni_core.basic_ternary_layout import BasicTernarySpec
from omni_core.basic_cortical_inspection import (
    basic_memory_used_addresses, basic_memory_tile_names, iter_basic_mapped_contact_values,
)


class BasicMemoryAddressDataTests(unittest.TestCase):
    def test_new_holes_keep_physical_addresses_and_original_record_ordinals(self):
        vectors = [["a", 0, 17, 0], ["b", 0, 3, 1], ["c", 1, 63, 2]]
        edges = [["x", 127, {}], ["y", 130, {}], ["z", 128, {}]]
        result = basic_memory_used_addresses(vectors, edges, 2, 2)
        self.assertEqual(result["vectors"], (((3, 1, "b"), (17, 0, "a")), ((63, 2, "c"),)))
        self.assertEqual(result["contacts"], (((127, 0, "x"),), ((0, 2, "z"), (2, 1, "y"))))
        with self.assertRaises(ValueError): basic_memory_used_addresses(vectors, edges, 2**52, 2)
        with self.assertRaises(ValueError): basic_memory_used_addresses(vectors + [["d", 0, 17, 3]], edges, 2, 2)

    def test_new_original_tile_names_bind_to_current_nested_owners_without_rewriting(self):
        path = "decoder.regions.0.decoder.regions.1.memory"
        owners = [{"name": path + ".vectors.blocks.0", "role": "vector"},
                  {"name": path + ".edges.blocks.0", "role": "edge"}]
        raw_vectors, raw_edges = ["memory.vectors.blocks.0"], ["memory.edges.blocks.0"]
        self.assertEqual(basic_memory_tile_names(path, owners, raw_vectors, raw_edges), "memory")
        self.assertEqual(raw_vectors, ["memory.vectors.blocks.0"])
        with self.assertRaises(ValueError):
            basic_memory_tile_names(path, owners, raw_vectors, ["other.memory.edges.blocks.0"])

    def test_new_mapped_reads_decode_only_the_requested_physical_trits(self):
        spec = BasicTernarySpec(256)
        trits = [index % 3 - 1 for index in range(256)]
        first = sum((trits[i] + 1) * 3**i for i in range(128))
        second = sum((trits[i + 128] + 1) * 3**i for i in range(128))
        codes = (first | (second << 203)).to_bytes(spec.code_bytes, "little")
        scales = struct.pack("<ee", 1., .5)
        addresses = [3, 17, 127, 128, 130, 255]
        result = list(iter_basic_mapped_contact_values(spec,
            lambda start, count: codes[start:start + count], lambda start, count: scales[start:start + count], addresses))
        self.assertEqual(result, [(i, trits[i], 1. if i < 128 else .5) for i in addresses])


if __name__ == "__main__": unittest.main()
