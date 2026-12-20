import unittest

import torch

from hnet.hnet import Decoder
from hnet.train_hnet import gradient_norm, routing_metrics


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
        self.assertAlmostEqual(metrics["routing/chunk_length_p50"], 1.5)
        self.assertAlmostEqual(metrics["routing/chunk_length_p95"], 3.7)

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
