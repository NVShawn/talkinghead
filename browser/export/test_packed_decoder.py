"""Run with the ONNX export environment: python browser/export/test_packed_decoder.py."""
import unittest

try:
    import ml_dtypes
    import numpy as np
    import onnx  # noqa: F401 — optional model export dependency
except ModuleNotFoundError as exc:
    raise unittest.SkipTest('Install ONNX export dependencies for this benchmark test') from exc

from packed_decoder import quantize


class PackedWeights(unittest.TestCase):
    def test_encoding_and_channel_scales(self):
        # Signed extrema, zero, and two channels with a thousandfold scale difference.
        w = np.array([[-3, 0, 3], [-.003, 0, .003], [0, 0, 0]], dtype=np.float16).reshape(3, 1, 1, 3)
        for fmt, dtype in [('fp8', ml_dtypes.float8_e4m3fn), ('int8', np.int8)]:
            with self.subTest(fmt=fmt):
                codes, scale = quantize(w, fmt)
                self.assertEqual(codes.nbytes, w.size)
                self.assertEqual(scale.shape, (3, 1, 1, 1))
                decoded = codes.view(dtype).astype(np.float32) * scale
                np.testing.assert_array_equal(decoded.astype(np.float16), w)
                self.assertTrue(np.isfinite(decoded).all())


if __name__ == '__main__':
    unittest.main()
