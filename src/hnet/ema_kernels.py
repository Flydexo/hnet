"""Segmented EMA over packed H-Net decoder states."""

from importlib.util import find_spec

import torch
from torch.autograd.function import once_differentiable

if find_spec("triton") is not None:
    import triton
    import triton.language as tl
else:
    triton = None


def ema_backend(device: torch.device) -> str:
    return "triton" if device.type == "cuda" and triton is not None else "pytorch"


def decoder_ema(z: torch.Tensor, p: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
    """Smooth packed states [C, D] using gates [C] and cumulative offsets [B+1].

    cu must be nondecreasing from 0 to C. Each sequence starts at z[start],
    independent of p[start]. The result has the same packed layout as z.
    """
    if z.ndim != 2 or p.shape != (z.shape[0],):
        raise ValueError("expected states [C, D] and gates [C]")
    if cu.ndim != 1 or cu.numel() < 2 or cu.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected integer cumulative offsets [B+1]")
    if z.device != p.device or z.device != cu.device:
        raise ValueError("states, gates and offsets must share a device")

    if ema_backend(z.device) == "triton":
        return _PackedEMA.apply(z, p, cu)

    offsets = cu.tolist()
    if offsets[0] != 0 or offsets[-1] != len(z) or offsets != sorted(offsets):
        raise ValueError("offsets must be nondecreasing from 0 to C")
    dtype = torch.promote_types(z.dtype, p.dtype)
    acc = torch.promote_types(dtype, torch.float32)
    z, p = z.to(acc), p.to(acc)
    # Force the first gate to one while retaining a zero gradient for singletons.
    first = torch.zeros_like(p, dtype=torch.bool)
    first[cu[:-1][cu[:-1] < len(z)].long()] = True
    gates = p.masked_fill(first, 1.0)
    states = []
    for start, end in zip(offsets, offsets[1:]):
        if start == end:
            continue
        state = gates[start] * z[start]
        states.append(state)
        for t in range(start + 1, end):
            state = gates[t] * z[t] + (1 - gates[t]) * state
            states.append(state)
    return (torch.stack(states) if states else z * gates[:, None]).to(dtype)


if triton is not None:

    @triton.jit
    def _compose(a_left, b_left, a_right, b_right):
        return a_right * a_left, a_right * b_left + b_right

    @triton.jit
    def _packed_scan(
        X, P, CU, Z, H, OUT, GRAD_P,
        D: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
        BACKWARD: tl.constexpr,
    ):
        seq = tl.program_id(0)
        start = tl.load(CU + seq).to(tl.int64)
        end = tl.load(CU + seq + 1).to(tl.int64)
        length = end - start
        row = tl.arange(0, BLOCK_T)
        d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        carry = tl.full((BLOCK_D,), 0.0, tl.float32)

        # Each program owns a sequence and feature tile. Only the final
        # partial block needs masking, regardless of neighboring lengths.
        for block in range(0, tl.cdiv(length, BLOCK_T)):
            step = block * BLOCK_T + row
            t = end - 1 - step if BACKWARD else start + step
            valid = step < length
            mask = valid[:, None] & (d[None, :] < D)
            idx = t[:, None] * D + d[None, :]
            x = tl.load(X + idx, mask, other=0.0).to(tl.float32)
            gate = tl.load(P + t, valid, other=0.0).to(tl.float32)
            gate = tl.where(t == start, 1.0, gate)

            if BACKWARD:
                # dh[t] = upstream[t] + (1 - p[t+1]) * dh[t+1]
                following = tl.load(P + t + 1, valid & (t + 1 < end), other=1.0)
                a = 1.0 - following.to(tl.float32)
                b = x
            else:
                a = 1.0 - gate
                b = gate[:, None] * x

            # Invalid lanes compose as identity, so the final lane always
            # carries the state of the last valid row into the next block.
            a = tl.where(valid, a, 1.0)
            a = tl.broadcast_to(a[:, None], (BLOCK_T, BLOCK_D))
            mul, bias = tl.associative_scan((a, b), 0, _compose)
            state = mul * carry[None, :] + bias
            carry = tl.sum(tl.where(row[:, None] == BLOCK_T - 1, state, 0.0), axis=0)

            if BACKWARD:
                tl.store(OUT + idx, gate[:, None] * state, mask)
                z = tl.load(Z + idx, mask, other=0.0).to(tl.float32)
                prev = tl.load(H + idx - D, mask & (t[:, None] > start), other=0.0)
                dp = tl.sum(state * (z - prev), axis=1)
                # All feature tiles contribute to the same scalar gate.
                tl.atomic_add(GRAD_P + t, dp, valid & (t > start), sem="relaxed")
            else:
                tl.store(OUT + idx, state, mask)


def _launch_scan(x, p, cu, *, z=None, h=None):
    backward = z is not None
    hidden = x.shape[1]
    block_d = 32
    grid = (cu.numel() - 1, triton.cdiv(hidden, block_d))
    if backward:
        out = torch.empty_like(z)
        grad_p = torch.zeros_like(p, dtype=torch.float32)
    else:
        out = torch.empty_like(x, dtype=torch.float32)
        # Forward never reads the backward-only pointers.
        z, h, grad_p = x, out, p
    _packed_scan[grid](
        x, p, cu, z, h, out, grad_p,
        D=hidden, BLOCK_T=128, BLOCK_D=block_d, BACKWARD=backward,
    )
    if backward:
        return out, grad_p.to(p.dtype), None
    return out


class _PackedEMA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, p, cu):
        z, p, cu = z.contiguous(), p.contiguous(), cu.contiguous()
        h = _launch_scan(z, p, cu)
        ctx.save_for_backward(z, p, cu, h)
        return h.to(torch.promote_types(z.dtype, p.dtype))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        z, p, cu, h = ctx.saved_tensors
        return _launch_scan(grad_output.contiguous(), p, cu, z=z, h=h)
