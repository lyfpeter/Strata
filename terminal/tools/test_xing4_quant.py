"""xing4_quant.py: the Q6_K / Q4_K / IQ4_XS / IQ2_XS encoders, against ggml's reference bytes and the gguf-py decoders."""

import hashlib
import unittest

import numpy as np

import xing4_quant as Q


def _gguf():
    from _paths import add_gguf_py
    add_gguf_py()
    import gguf
    return gguf


def _sample() -> np.ndarray:
    """A deterministic mix that exercises the branches: ordinary values, zeros, constants, tiny values, outliers."""
    rng = np.random.default_rng(20261217)
    x = rng.standard_normal((128, 256)).astype(np.float32)
    x[:16] = 0
    x[16:32] = 1
    x[32:48] *= np.float32(1e-7)
    x[48] = np.linspace(-50, 50, 256, dtype=np.float32)
    x[49] = np.linspace(0, 1, 256, dtype=np.float32)
    return x


class ReferenceBytes(unittest.TestCase):
    def test_q6_k_is_byte_identical_to_the_ggml_reference(self):
        # Produced by engine/third_party/strata-ggml/ggml/src/ggml-quants.c quantize_row_q6_K_ref on _sample().
        self.assertEqual(hashlib.sha256(Q.quantize_q6_k(_sample()).tobytes()).hexdigest(),
                         "4c3b2c86a46119faf14e39c4e308323376db569d72bd5a007dc218f34976f5db")

    def test_q4_k_is_byte_identical_to_the_ggml_reference(self):
        self.assertEqual(hashlib.sha256(Q.quantize_q4_k(_sample()).tobytes()).hexdigest(),
                         "466854a0d31c31ecfd2bbff3e767fe56cb55fac4b932d607f237503bd679ea3d")

    def test_iq4_xs_is_byte_identical_to_the_ggml_reference(self):
        # Produced by engine/third_party/strata-ggml/ggml/src/ggml-quants.c quantize_row_iq4_xs_ref on _sample().
        self.assertEqual(hashlib.sha256(Q.quantize_iq4_xs(_sample()).tobytes()).hexdigest(),
                         "45a17a2e207bbcf30831377a3a90c31c285c12165cc51b19e7680dc3756d6388")

    def test_iq2_xs_is_byte_identical_to_the_ggml_reference(self):
        # Produced by engine/third_party/strata-ggml/ggml/src/ggml-quants.c quantize_row_iq2_xs_impl on
        # _sample() with unit importance weights (qw=1, no imatrix).  A different hash is a bug, not a
        # reason to loosen the assertion.
        q = Q.quantize_iq2_xs(_sample())
        self.assertEqual(q.shape, (128, 74))
        self.assertEqual(q.nbytes, 9472)
        self.assertEqual(hashlib.sha256(q.tobytes()).hexdigest(),
                         "8fef4c456e1248ed0921d1bcf9626d0db69a18c25f30dff1676467526dd9b54b")

    def test_zero_blocks_are_zero_bytes(self):
        z = np.zeros((4, 256), np.float32)
        self.assertEqual(int(np.count_nonzero(Q.quantize_q6_k(z))), 0)
        self.assertEqual(int(np.count_nonzero(Q.quantize_q4_k(z))), 0)

    def test_zero_iq4_xs_blocks_dequantize_to_zero(self):
        gguf = _gguf()
        z = np.zeros((4, 256), np.float32)
        q = Q.quantize_iq4_xs(z)
        d = gguf.quants.dequantize(q, gguf.GGMLQuantizationType.IQ4_XS)
        self.assertEqual(float(np.max(np.abs(d))), 0.0)

    def test_zero_iq2_xs_blocks_are_zero_and_dequantize_to_zero(self):
        gguf = _gguf()
        z = np.zeros((4, 256), np.float32)
        q = Q.quantize_iq2_xs(z)
        self.assertEqual(int(np.count_nonzero(q)), 0)
        d = gguf.quants.dequantize(q, gguf.GGMLQuantizationType.IQ2_XS)
        self.assertEqual(float(np.max(np.abs(d))), 0.0)


class RoundTrip(unittest.TestCase):
    def test_q6_k_dequantizes_close(self):
        gguf = _gguf()
        x = np.random.default_rng(1).standard_normal((32, 256)).astype(np.float32)
        q = Q.quantize_tensor(x, gguf.GGMLQuantizationType.Q6_K)
        d = gguf.quants.dequantize(q.reshape(-1, 210), gguf.GGMLQuantizationType.Q6_K)
        self.assertLess(float(np.sqrt(np.mean((d - x) ** 2))), 0.03)
        self.assertLess(float(np.max(np.abs(d - x))), 0.08)

    def test_q4_k_dequantizes_close(self):
        gguf = _gguf()
        x = np.random.default_rng(2).standard_normal((32, 256)).astype(np.float32)
        q = Q.quantize_tensor(x, gguf.GGMLQuantizationType.Q4_K)
        d = gguf.quants.dequantize(q.reshape(-1, 144), gguf.GGMLQuantizationType.Q4_K)
        self.assertLess(float(np.sqrt(np.mean((d - x) ** 2))), 0.12)
        self.assertLess(float(np.max(np.abs(d - x))), 0.3)

    def test_iq4_xs_dequantizes_close(self):
        gguf = _gguf()
        x = np.random.default_rng(3).standard_normal((32, 256)).astype(np.float32)
        q = Q.quantize_tensor(x, gguf.GGMLQuantizationType.IQ4_XS)
        d = gguf.quants.dequantize(q.reshape(-1, 136), gguf.GGMLQuantizationType.IQ4_XS)
        self.assertLess(float(np.sqrt(np.mean((d - x) ** 2))), 0.09)
        self.assertLess(float(np.max(np.abs(d - x))), 0.4)

    def test_iq2_xs_dequantizes_close(self):
        gguf = _gguf()
        x = np.random.default_rng(5).standard_normal((32, 256)).astype(np.float32)
        q = Q.quantize_tensor(x, gguf.GGMLQuantizationType.IQ2_XS)
        d = gguf.quants.dequantize(q.reshape(-1, 74), gguf.GGMLQuantizationType.IQ2_XS)
        self.assertLess(float(np.sqrt(np.mean((d - x) ** 2))), 0.35)
        self.assertLess(float(np.max(np.abs(d - x))), 2.0)

    def test_constant_blocks_survive(self):
        gguf = _gguf()
        x = np.ones((2, 256), np.float32)
        for qtype, size in ((gguf.GGMLQuantizationType.Q6_K, 210), (gguf.GGMLQuantizationType.Q4_K, 144),
                            (gguf.GGMLQuantizationType.IQ4_XS, 136)):
            q = Q.quantize_tensor(x, qtype)
            d = gguf.quants.dequantize(q.reshape(-1, size), qtype)
            self.assertLess(float(np.max(np.abs(d - x))), 0.01, qtype.name)

    def test_iq2_xs_constant_blocks_survive(self):
        gguf = _gguf()
        for value in (1.0, -1.0):
            x = np.full((2, 256), value, np.float32)
            q = Q.quantize_tensor(x, gguf.GGMLQuantizationType.IQ2_XS)
            d = gguf.quants.dequantize(q.reshape(-1, 74), gguf.GGMLQuantizationType.IQ2_XS)
            self.assertLess(float(np.max(np.abs(d - x))), 0.1, value)


class ShapeAndDispatch(unittest.TestCase):
    def test_tensor_shapes_follow_the_blocks(self):
        gguf = _gguf()
        x = np.zeros((3, 5, 512), np.float32)
        self.assertEqual(Q.quantize_tensor(x, gguf.GGMLQuantizationType.Q6_K).shape, (3, 5, 2 * 210))
        self.assertEqual(Q.quantize_tensor(x[..., :256], gguf.GGMLQuantizationType.Q4_K).shape, (3, 5, 144))
        self.assertEqual(Q.quantize_tensor(x[..., :256], gguf.GGMLQuantizationType.IQ4_XS).shape, (3, 5, 136))
        self.assertEqual(Q.quantize_tensor(x, gguf.GGMLQuantizationType.IQ2_XS).shape, (3, 5, 2 * 74))

    def test_a_row_that_is_not_a_whole_number_of_blocks_is_refused(self):
        gguf = _gguf()
        with self.assertRaises(ValueError):
            Q.quantize_tensor(np.zeros((2, 250), np.float32), gguf.GGMLQuantizationType.Q6_K)

    def test_a_type_without_an_encoder_is_refused(self):
        class T:
            name = "Q5_K"
        with self.assertRaises(KeyError):
            Q.quantize_tensor(np.zeros((1, 256), np.float32), T())


    def test_parallel_workers_are_byte_identical_to_the_serial_loop(self):
        gguf = _gguf()
        arr = np.random.default_rng(4242).standard_normal((512, 256), dtype=np.float32)
        for qtype, _ in ((gguf.GGMLQuantizationType.Q6_K, 0), (gguf.GGMLQuantizationType.Q4_K, 0),
                         (gguf.GGMLQuantizationType.IQ4_XS, 0)):
            serial = Q.quantize_tensor(arr, qtype, workers=1)
            for workers in (2, 4, 8):
                self.assertEqual(Q.quantize_tensor(arr, qtype, workers=workers).tobytes(), serial.tobytes(),
                                 (qtype, workers))

    def test_iq2_xs_serial_and_fork_are_byte_identical(self):
        # 4096 blocks is the first row count where quantize_tensor's n // 2048 gives parts > 1.
        gguf = _gguf()
        arr = np.random.default_rng(31415).standard_normal((4096, 256)).astype(np.float32)
        serial = Q.quantize_tensor(arr, gguf.GGMLQuantizationType.IQ2_XS, workers=1)
        forked = Q.quantize_tensor(arr, gguf.GGMLQuantizationType.IQ2_XS, workers=2)
        self.assertEqual(forked.tobytes(), serial.tobytes())

if __name__ == "__main__":
    unittest.main()
