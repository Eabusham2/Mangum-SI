"""DRAFT source controls for ABI6 closed DATA; no model/runtime construction.

Deliberately opt-in until the new CPP/layout/loader/control sources have been
peer-reviewed. Importing this test does not import the new production modules.
"""
import importlib
import os
from pathlib import Path
import sys
import types
import unittest


ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(os.environ.get("OMNI_BASIC_CONV_ABI6_REVIEWED") == "1", "draft ABI6 sources await peer review")
class BasicConvolutionLayoutCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        package_name = "_omni_basic_convolution_layout_contract"
        package = types.ModuleType(package_name)
        package.__path__ = [str(ROOT / "engine/omni_core")]
        sys.modules[package_name] = package
        cls.layout = importlib.import_module(package_name + ".basic_convolution_layout")

    def declaration(self, dimensions=1, transposed=False, **fields):
        values = dict(module_name="media.encoder.0", dimensions=dimensions, transposed=transposed,
            in_channels=14, out_channels=14, kernel_size=3, groups=2)
        values.update(fields)
        return self.layout.BasicConvolutionDeclaration(**values)

    def test_exact_matrix_layouts_and_separate_bias_table_data(self):
        for dimensions in (1, 2, 3):
            for transposed in (False, True):
                declaration = self.declaration(dimensions, transposed)
                name, layout, scale = self.layout.validate_convolution_declaration(declaration)
                volume = 3 ** dimensions
                self.assertEqual((layout.rows, layout.columns),
                    (14 * volume, 7) if transposed else (14, 7 * volume))
                self.assertFalse(layout.bias)
                self.assertEqual(layout.weights.count, 14 * 7 * volume)
                self.assertEqual(name, "media.encoder.0.owner")
                self.assertEqual(len(scale), 2)
                bias = self.layout.convolution_bias_declaration(declaration)
                self.assertEqual((bias.module_name, bias.entries, bias.dimensions, bias.initial_level),
                    ("media.encoder.0.bias_values", 1, 14, 0))
                self.assertEqual(declaration.bias_owner_name, "media.encoder.0.bias_values.owner")
                self.assertIsNone(self.layout.convolution_bias_declaration(self.declaration(dimensions, transposed, bias=False)))
        self.assertNotIn("torch", sys.modules)

    def test_real_standard_and_transposed_constructor_signatures_normalize_to_same_data(self):
        function = self.layout.convolution_declaration_from_constructor
        standard = function("media.conv", 2, False, (6, 10, (2, 3), (2, 1), (1, 2), (1, 2), 2, False), {"scale": .25})
        self.assertEqual((standard.stride, standard.padding, standard.dilation, standard.groups, standard.bias),
            ((2, 1), (1, 2), (1, 2), 2, False))
        transpose = function("media.conv", 2, True, (6, 10, (2, 3), (2, 1), (1, 2), (1, 0), 2, False, (1, 2)), {"scale": .25})
        self.assertEqual((transpose.stride, transpose.padding, transpose.dilation, transpose.output_padding),
            ((2, 1), (1, 2), (1, 2), (1, 0)))
        geometry = self.layout.BasicConvolutionGeometry(transpose, 2, (3, 4))
        self.assertEqual(geometry.output_shape, (5, 4))
        self.assertEqual(geometry.input_elements, 2 * 6 * 3 * 4)
        self.assertEqual(geometry.output_elements, 2 * 10 * 5 * 4)
        words = geometry.words()
        self.assertEqual(len(words), self.layout.BASIC_CONVOLUTION_GEOMETRY_WORDS)
        self.assertEqual(words[:7], (1, 2, 1, 2, 6, 10, 2))
        self.assertEqual(words[7:13], (3, 4, 1, 2, 3, 1))
        self.assertEqual(words[22:25], (1, 0, 0))

    def test_closed_record_round_trip_and_exact_namespace_no_live_authority(self):
        for dimensions in (1, 2, 3):
            for transposed in (False, True):
                declaration = self.declaration(dimensions, transposed)
                record = self.layout.convolution_view_record(declaration)
                restored = self.layout.parse_convolution_view(record, shared_scale=declaration.shared_scale)
                self.assertEqual(restored, declaration)
                for changed in (dict(record, ownerPath="foreign.owner"), dict(record, biasOwnerPath="foreign.bias"),
                        dict(record, paddingMode="reflect"), dict(record, callback="grant"), dict(record, kind="conv4d")):
                    with self.assertRaises((TypeError, ValueError)):
                        self.layout.parse_convolution_view(changed, shared_scale=declaration.shared_scale)
                with self.assertRaises((AttributeError, TypeError)):
                    declaration.groups = 1

    def test_refuse_strings_nonzero_modes_lossy_or_unsupported_geometry(self):
        for fields in ({"padding": "same"}, {"padding": "valid"}, {"padding_mode": "reflect"},
                {"padding_mode": "replicate"}, {"padding_mode": "circular"}, {"groups": True},
                {"groups": 3}, {"kernel_size": 1.5}, {"in_channels": 14.0}, {"bias": 1},
                {"stride": 0}, {"padding": -1}, {"dilation": 0}, {"output_padding": 1},
                {"shared_scale": 0.}, {"shared_scale": float("nan")}, {"shared_scale": True}):
            with self.subTest(fields=fields), self.assertRaises((TypeError, ValueError, OverflowError)):
                self.declaration(**fields)
        with self.assertRaises(ValueError):
            self.declaration(transposed=True, stride=2, dilation=1, output_padding=2)
        function = self.layout.convolution_declaration_from_constructor
        for args, keywords in (((1, 2, 3), {"output_size": [4]}), ((1, 2, 3), {"online_learning_rate": 0.}),
                ((1, 2, 3), {"in_channels": 1}), ((1, 2), {})):
            with self.assertRaises((TypeError, ValueError)):
                function("media.conv", 1, False, args, keywords)

    def test_safe_arithmetic_empty_batch_and_depthwise_multiplier(self):
        declaration = self.declaration(in_channels=3, out_channels=6, groups=3, kernel_size=3, padding=1)
        geometry = self.layout.BasicConvolutionGeometry(declaration, 0, (5,))
        self.assertEqual((geometry.output_shape, geometry.input_elements, geometry.output_elements), ((5,), 0, 0))
        safe = (1 << 53) - 1
        for batch, shape in ((True, (5,)), (1, (0,)), (1, (safe,))):
            with self.assertRaises((TypeError, ValueError)):
                self.layout.BasicConvolutionGeometry(declaration, batch, shape)
        wide = self.declaration(dimensions=2, in_channels=1, out_channels=1, groups=1, kernel_size=1)
        with self.assertRaises(ValueError):
            self.layout.BasicConvolutionGeometry(wide, 0, (safe, 2))


if __name__ == "__main__":
    unittest.main()
