import unittest

from omni_core.basic_convolution_layout import BasicConvolutionDeclaration, BasicConvolutionGeometry
from omni_core.mini_littlebit import MiniLayout, MiniPath, pack_payload
from omni_core.mini_littlebit_ops import PackedMiniProjection


class MiniProjectionTests(unittest.TestCase):
    def setUp(self):
        layout = MiniLayout(2, 2, (1,))
        path = MiniPath((2, 3), (0.5, 2), (4,), (1, -1), (1, -1))
        self.projection = PackedMiniProjection(layout, pack_payload(layout, (path,)))

    def test_projection_input_adjoint_and_embedding_are_distinct_views(self):
        self.assertEqual(self.projection.forward((3, 1)), (-4, 6))
        self.assertEqual(self.projection.input_adjoint((2, -1)), (14, -56))
        self.assertEqual(self.projection.gather((1, 0, 1), padding_idx=0), ((-6, 24), (0, 0), (-6, 24)))
        with self.assertRaisesRegex(ValueError, "index"):
            self.projection.gather((-1,))

    def test_grouped_convolution_uses_only_each_output_groups_input(self):
        declaration = BasicConvolutionDeclaration("mini.conv", 1, False, 2, 2, 2, groups=2)
        geometry = BasicConvolutionGeometry(declaration, 1, (3,))
        actual = self.projection.convolve(geometry, (1, 2, 3, 4, 5, 6), bias=(1, -1))
        self.assertEqual(actual, (-27, -39, 95, 113))

    def test_transposed_convolution_scatter_with_overlapping_taps(self):
        declaration = BasicConvolutionDeclaration("mini.conv", 1, True, 2, 2, 2, groups=2, bias=False)
        geometry = BasicConvolutionGeometry(declaration, 1, (2,))
        layout = MiniLayout(4, 1, (1,))
        path = MiniPath((1, 2, 3, 4), (1,), (1,), (1, 1, -1, 1), (1,))
        projection = PackedMiniProjection(layout, pack_payload(layout, (path,)))
        self.assertEqual(projection.convolve(geometry, (1, 2, 10, 20)), (1, 4, 4, -30, -20, 80))

    def test_published_bytes_must_be_immutable(self):
        with self.assertRaisesRegex(ValueError, "immutable"):
            PackedMiniProjection(self.projection.layout, bytearray(self.projection.payload))


if __name__ == "__main__":
    unittest.main()
