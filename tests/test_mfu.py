import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hnet.hnet import HNet
from hnet.mfu import ModelFlops, peak_tflops, utilization


class MfuTest(unittest.TestCase):
    def test_sliding_window_and_separate_packed_sequences(self):
        cfg = SimpleNamespace(dict_size=6, context_len=4, ed_hidden=16, en_layers=1,
                              en_heads=2, d_hidden=32, n_layers=1, n_heads=4, window_size=2)
        estimate = ModelFlops(HNet(**vars(cfg)), cfg)
        boundaries = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 1]], dtype=torch.bool)
        outer = 2 * (4 * 16**2 + 3 * 16 * 42) + 3 * 16**2 + 16 * 6
        inner = 4 * 32**2 + 3 * 32 * 85
        # Each outer context has 1+2+2+2 pairs. Inner lengths 1,3 have 1+6.
        expected = 6 * (8 * outer + 4 * inner) + 12 * (2 * 2 * 7 * 16 + 7 * 32)
        self.assertEqual(estimate(boundaries).item(), expected)

    @patch("torch.cuda.get_device_name", return_value="NVIDIA A10G")
    def test_interval_fraction(self, _):
        peak = peak_tflops(torch.device("cuda"), None)
        self.assertEqual(utilization(50e12, 2, peak)["performance/mfu"], 0.2)
        self.assertEqual(peak_tflops(torch.device("cpu"), 5), 5)
        self.assertNotIn("performance/mfu", utilization(50e12, 2, None))
        with self.assertRaises(ValueError):
            peak_tflops(torch.device("cpu"), 0)
