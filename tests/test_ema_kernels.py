import unittest

import torch

from hnet.ema_kernels import decoder_ema, ema_backend


class DecoderEMATest(unittest.TestCase):
    def test_pytorch_recurrence_and_gradients(self):
        z = torch.tensor([[[2.0], [6.0], [9.0]]], requires_grad=True)
        p = torch.tensor([[0.25, 0.5, 0.0]], requires_grad=True)
        smooth_z = decoder_ema(z, p)
        grad_z, grad_p = torch.autograd.grad(smooth_z.sum(), (z, p))

        torch.testing.assert_close(smooth_z, torch.tensor([[[2.0], [4.0], [4.0]]]))
        torch.testing.assert_close(grad_z, torch.tensor([[[2.0], [1.0], [0.0]]]))
        torch.testing.assert_close(grad_p, torch.tensor([[0.0, 8.0, 5.0]]))

    def assert_matches_pytorch(self, device, dtype, length):
        torch.manual_seed(0)
        # Slices exercise the contiguous copies for both inputs.
        z = torch.randn(2, length, 130, device=device, dtype=dtype)[..., ::2]
        p = torch.rand(2, length * 2, device=device, dtype=dtype)[:, ::2]
        z.requires_grad_()
        p.requires_grad_()

        expected = decoder_ema(z.float().cpu(), p.float().cpu()).to(dtype)
        actual = decoder_ema(z, p)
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
        torch.testing.assert_close(actual[:, 0], z[:, 0], atol=0, rtol=0)
        self.assertEqual(torch.count_nonzero(actual_grads[1][:, 0]).item(), 0)

    @unittest.skipUnless(
        torch.cuda.is_available() and ema_backend(torch.device("cuda")) == "triton",
        "requires CUDA and Triton",
    )
    def test_triton_scan_matches_pytorch(self):
        for length in (127, 513):
            with self.subTest(length=length):
                self.assert_matches_pytorch("cuda", torch.float32, length)

    @unittest.skipUnless(
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and ema_backend(torch.device("cuda")) == "triton",
        "requires CUDA BF16 and Triton",
    )
    def test_triton_scan_uses_float32_accumulation(self):
        self.assert_matches_pytorch("cuda", torch.bfloat16, 513)
