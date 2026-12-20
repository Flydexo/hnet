import unittest
from unittest.mock import patch

import torch

from hnet.hnet import Decoder, HNet
from hnet.train_hnet import gradient_norm, routing_metrics
from hnet.transformer import MultiHeadAttention, VariableLengthMultiHeadAttention


class MetricsTest(unittest.TestCase):
    def test_routing_includes_final_and_singleton_chunks(self):
        # Chunk lengths [1, 2, 1, 4], with only a forced boundary in row two.
        b = torch.tensor([[1, 1, 0, 1], [1, 0, 0, 0]])
        p = b.float()
        metrics = routing_metrics(p, b)
        self.assertEqual(metrics["routing/boundary_fraction"], 0.5)
        self.assertEqual(metrics["routing/compression_ratio"], 2)
        self.assertEqual(metrics["routing/mean_probability"], 0.5)
        self.assertEqual(metrics["routing/probability_std"], 0.5)
        self.assertEqual(metrics["routing/forced_only_fraction"], 0.5)
        self.assertAlmostEqual(metrics["routing/non_forced_boundary_fraction"], 1/3)
        self.assertAlmostEqual(metrics["routing/chunk_length_p50"], 1.5)
        self.assertAlmostEqual(metrics["routing/chunk_length_p95"], 3.7)

    def test_probability_quantiles_exclude_forced_positions(self):
        p = torch.tensor([[1., .1, .2, .3, .4, .5]])
        metrics = routing_metrics(p, p >= .5)
        self.assertAlmostEqual(metrics["routing/probability_p01"], .104, places=6)
        self.assertAlmostEqual(metrics["routing/probability_p50"], .3, places=6)
        self.assertAlmostEqual(metrics["routing/probability_p99"], .496, places=6)
        self.assertAlmostEqual(metrics["routing/non_forced_boundary_fraction"], .2)
        singleton = routing_metrics(torch.ones(2, 1), torch.ones(2, 1))
        self.assertNotIn("routing/probability_p50", singleton)
        self.assertNotIn("routing/non_forced_boundary_fraction", singleton)
        self.assertEqual(singleton["routing/forced_only_fraction"], 1.)

    def test_layer_metrics_propagate_to_all_stacks(self):
        model = HNet(dict_size=6, context_len=4, ed_hidden=16, en_layers=2,
                     en_heads=2, d_hidden=32, n_layers=1, n_heads=4)
        ids = torch.tensor([[1, 2, 1, 3], [4, 3, 5, 1]])
        # Substitute the GPU attention kernels on CPU, but exercise the actual
        # residual branches, router, packed layout, decoder, and readout.
        def attention(module, x, cu=None):
            if isinstance(module, VariableLengthMultiHeadAttention):
                self.assertIsNotNone(cu)
                self.assertEqual(cu[-1].item(), len(x))
            return module.w(x)

        metrics = {}
        with patch.object(MultiHeadAttention, "forward", attention), \
             patch.object(VariableLengthMultiHeadAttention, "forward", attention):
            outputs = model(ids, metrics=metrics)
            for measured, plain in zip(outputs, model(ids)):
                torch.testing.assert_close(measured, plain)
            outputs[0].sum().backward()
        suffixes = ("pre_attention_rms", "post_attention_norm_rms", "std_attention_residual",
                    "pre_ffn_rms", "post_ffn_norm_rms", "std_ffn_residual")
        expected = {f"layers/{stack}/{i}/{suffix}" for stack, depth in
                    (("encoder", 2), ("inner", 1), ("decoder", 2))
                    for i in range(depth) for suffix in suffixes}
        self.assertEqual({key for key in metrics if key.startswith("layers/")}, expected)
        for key in expected:
            self.assertFalse(metrics[key].requires_grad)
            if "_norm_rms" in key:
                self.assertAlmostEqual(metrics[key].item(), 1., places=5)

    def test_gradient_norm_does_not_clip(self):
        layer = torch.nn.Linear(2, 1)
        layer.weight.grad = torch.tensor([[3., 4.]])
        self.assertEqual(gradient_norm(layer).item(), 5.)
        self.assertEqual(layer.weight.grad.norm().item(), 5.)

    def test_activation_metrics_are_detached_and_do_not_change_output(self):
        decoder = Decoder(1, 2)
        with torch.no_grad():
            decoder.linear.weight.fill_(2.)
        z = torch.tensor([[3.]], requires_grad=True)
        args = (z, torch.tensor([[1., 0.]]), torch.tensor([[True, False]]),
                torch.ones(1, 2, 1), torch.tensor([0, 1], dtype=torch.int32))
        metrics = {}
        output = decoder(*args, metrics=metrics)
        torch.testing.assert_close(output, decoder(*args))
        self.assertEqual(metrics["activation/residual_rms"].item(), 2.)
        self.assertEqual(metrics["activation/main_rms"].item(), 3.)
        self.assertFalse(any(value.requires_grad for value in metrics.values()))
        output.sum().backward()
        self.assertEqual(z.grad.item(), 2.)
