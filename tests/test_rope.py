import unittest

import torch

from hnet.transformer import MultiHeadAttention, RoPE, VariableLengthMultiHeadAttention


def reference(sequence):
    """Independent complex-valued reference for one sequence on CPU."""
    length, _, _, dim = sequence.shape
    freq = 10000.0 ** (-torch.arange(0, dim, 2).float() / dim)
    phase = torch.outer(torch.arange(length).float(), freq)
    rotation = torch.polar(torch.ones_like(phase), phase)
    pairs = torch.view_as_complex(sequence[:, :2].float().unflatten(-1, (-1, 2)))
    qk = torch.view_as_real(pairs * rotation[:, None, None, :]).flatten(-2)
    return torch.cat((qk.to(sequence.dtype), sequence[:, 2:]), dim=1)


class RotaryTest(unittest.TestCase):
    def check_rotations(self, device, dtype):
        torch.manual_seed(17)
        rope = RoPE(16, 8).to(device)
        for lengths in (None, [3, 1, 8, 2]):
            with self.subTest(lengths=lengths):
                shape = (2, 6) if lengths is None else (sum(lengths),)
                src = torch.randn(*shape, 3, 4, 16, dtype=dtype, requires_grad=True)
                x = src.detach().to(device).requires_grad_()
                if lengths is None:
                    expected = torch.stack([reference(seq) for seq in src])
                    actual = rope(x)
                else:
                    cu = torch.tensor([0, *lengths]).cumsum(0, dtype=torch.int32).to(device)
                    expected = torch.cat([reference(seq) for seq in src.split(lengths)])
                    actual = rope(x, cu)
                tol = 2e-5 if dtype == torch.float32 else 2e-2
                torch.testing.assert_close(actual.cpu(), expected, atol=tol, rtol=tol)
                torch.testing.assert_close(actual[..., 2, :, :], x[..., 2, :, :], atol=0, rtol=0)
                grad = torch.randn_like(src)
                actual.backward(grad.to(device))
                expected.backward(grad)
                torch.testing.assert_close(x.grad.cpu(), src.grad, atol=tol, rtol=tol)

    def test_native(self):
        self.check_rotations("cpu", torch.float32)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_metal(self):
        self.check_rotations("mps", torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA and FlashAttention")
    def test_flash_rotary(self):
        self.check_rotations("cuda", torch.bfloat16)

    @unittest.skipUnless(torch.backends.mps.is_available() or torch.cuda.is_available(),
                         "requires Metal or CUDA FlashAttention")
    def test_packed_attention_matches_independent_sequences(self):
        device = "cuda" if torch.cuda.is_available() else "mps"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        torch.manual_seed(42)
        dense = MultiHeadAttention(64, 4, 16, window_size=16).to(device, dtype)
        packed = VariableLengthMultiHeadAttention(64, 4, 16).to(device, dtype)
        packed.load_state_dict(dense.state_dict())
        x = torch.randn(22, 64, device=device, dtype=dtype, requires_grad=True)
        cu = torch.tensor([0, 5, 6, 22], device=device, dtype=torch.int32)
        actual = packed(x, cu)
        expected = torch.cat([dense(seq[None])[0] for seq in x.split([5, 1, 16])])
        tol = 2e-2 if device == "cuda" else 1e-4
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
        grad = torch.randn_like(actual)
        dx = torch.autograd.grad(actual, x, grad)[0]
        ref_dx = torch.autograd.grad(expected, x, grad)[0]
        torch.testing.assert_close(dx, ref_dx, atol=tol, rtol=tol)
