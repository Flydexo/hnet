import unittest

import torch

from hnet.ema_kernels import decoder_ema, ema_backend


def reference(z, p, lengths):
    """Run the original recurrence independently on each unpadded sequence."""
    states = []
    for xs, gates in zip(z.split(lengths), p.split(lengths)):
        if len(xs) == 0:
            continue
        state = xs[0]
        states.append(state)
        for x, gate in zip(xs[1:].unbind(), gates[1:].unbind()):
            state = gate * x + (1 - gate) * state
            states.append(state)
    return torch.stack(states)


class DecoderEMATest(unittest.TestCase):
    def test_pytorch_recurrence_and_gradients(self):
        z = torch.tensor([[2.0], [6.0], [9.0], [-4.0]], requires_grad=True)
        p = torch.tensor([0.25, 0.5, 0.0, 0.1], requires_grad=True)
        smooth_z = decoder_ema(z, p, torch.tensor([0, 3, 4]))
        grad_z, grad_p = torch.autograd.grad(smooth_z.sum(), (z, p))

        torch.testing.assert_close(smooth_z[:, 0], torch.tensor([2., 4., 4., -4.]))
        torch.testing.assert_close(grad_z[:, 0], torch.tensor([2., 1., 0., 1.]))
        torch.testing.assert_close(grad_p, torch.tensor([0., 8., 5., 0.]))

    def test_singletons(self):
        z = torch.randn(4, 3, requires_grad=True)
        p = torch.rand(4, requires_grad=True)
        out = decoder_ema(z, p, torch.arange(5, dtype=torch.int32))
        dz, dp = torch.autograd.grad(out.sum(), (z, p))
        torch.testing.assert_close(out, z)
        torch.testing.assert_close(dz, torch.ones_like(z))
        torch.testing.assert_close(dp, torch.zeros_like(p))

    def test_gradcheck(self):
        z = torch.randn(7, 3, dtype=torch.double, requires_grad=True)
        p = torch.rand(7, dtype=torch.double, requires_grad=True)
        cu = torch.tensor([0, 3, 4, 7], dtype=torch.int32)
        self.assertTrue(torch.autograd.gradcheck(decoder_ema, (z, p, cu)))

    def assert_matches_pytorch(self, device, dtype):
        torch.manual_seed(0)
        lengths = [1, 0, 127, 128, 129, 513, 2]
        cu = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
        count = sum(lengths)
        z = torch.randn(count, 130, device=device, dtype=dtype)[:, ::2]
        p = torch.rand(count * 2, device=device, dtype=dtype)[::2]
        # Force non-negligible carries across the 128-row tile boundaries.
        p[cu[-3]:cu[-2]] = 0.01
        z.requires_grad_()
        p.requires_grad_()

        expected = reference(z.float().cpu(), p.float().cpu(), lengths).to(dtype)
        actual = decoder_ema(z, p, cu.to(device))
        self.assertEqual(actual.dtype, dtype)
        grad_out = torch.randn_like(actual)
        expected_grads = torch.autograd.grad(expected, (z, p), grad_out.cpu())
        actual_grads = torch.autograd.grad(actual, (z, p), grad_out)

        tolerance = 1e-4 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(actual.cpu(), expected, atol=tolerance, rtol=tolerance)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(
                actual_grad, expected_grad, atol=tolerance, rtol=tolerance
            )
        starts = cu[:-1].long()
        torch.testing.assert_close(actual[starts], z[starts], atol=0, rtol=0)
        self.assertEqual(torch.count_nonzero(actual_grads[1][starts]).item(), 0)

    def test_packed_cpu(self):
        self.assert_matches_pytorch("cpu", torch.float32)

    @unittest.skipUnless(
        torch.cuda.is_available() and ema_backend(torch.device("cuda")) == "triton",
        "requires CUDA and Triton",
    )
    def test_triton_scan_matches_pytorch(self):
        self.assert_matches_pytorch("cuda", torch.float32)

    @unittest.skipUnless(
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and ema_backend(torch.device("cuda")) == "triton",
        "requires CUDA BF16 and Triton",
    )
    def test_triton_scan_uses_float32_accumulation(self):
        self.assert_matches_pytorch("cuda", torch.bfloat16)
