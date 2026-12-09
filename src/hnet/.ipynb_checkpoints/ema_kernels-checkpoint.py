"""Hierarchical EMA scan for the H-Net decoder."""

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


def decoder_ema(z: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Smooth [batch, chunks, hidden] states with one gate per chunk.

    The first state is z[:, 0], independent of the first gate.
    """
    if z.shape[1] == 1:
        return z

    if ema_backend(z.device) == "triton":
        return _ParallelEMA.apply(z, p)

    states = [z[:, 0]]
    for t in range(1, z.shape[1]):
        gate = p[:, t, None]
        states.append(gate * z[:, t] + (1 - gate) * states[-1])
    return torch.stack(states, dim=1)


if triton is not None:

    @triton.jit
    def _compose(a_left, b_left, a_right, b_right):
        return a_right * a_left, a_right * b_left + b_right

    @triton.jit
    def _local_scan(
        X, P, A_LOCAL, B_LOCAL, A_SUMMARY, B_SUMMARY,
        T: tl.constexpr, D: tl.constexpr, N_CHUNKS: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr, BACKWARD: tl.constexpr,
    ):
        batch = tl.program_id(0)
        chunk = tl.program_id(1)
        tile = tl.program_id(2)
        row = tl.arange(0, BLOCK_T)
        col = tl.arange(0, BLOCK_D)
        step = chunk * BLOCK_T + row
        d = tile * BLOCK_D + col
        t = T - 1 - step if BACKWARD else step
        valid_t = step < T
        mask = valid_t[:, None] & (d[None, :] < D)
        offsets = (batch.to(tl.int64) * T + t[:, None]) * D + d[None, :]
        x = tl.load(X + offsets, mask, other=0).to(tl.float32)

        if BACKWARD:
            # Traverse gradients from right to left using the next gate.
            next_gate = tl.load(
                P + batch * T + t + 1, valid_t & (t + 1 < T), other=0
            ).to(tl.float32)
            a = tl.where(t == T - 1, 0.0, 1.0 - next_gate)
            b = x
        else:
            gate = tl.load(P + batch * T + t, valid_t, other=0).to(tl.float32)
            gate = tl.where(t == 0, 1.0, gate)
            a = 1.0 - gate
            b = gate[:, None] * x

        # Padded timesteps hold the identity affine map.
        a = tl.where(valid_t, a, 1.0)
        a = tl.broadcast_to(a[:, None], (BLOCK_T, BLOCK_D))
        a_prefix, b_prefix = tl.associative_scan((a, b), 0, _compose)
        tl.store(B_LOCAL + offsets, b_prefix, mask)

        last_row = row == BLOCK_T - 1
        b_last = tl.sum(tl.where(last_row[:, None], b_prefix, 0.0), axis=0)
        summary = (batch * N_CHUNKS + chunk) * D + d
        tl.store(B_SUMMARY + summary, b_last, d < D)

        # The multiplier is shared across features, so tile zero writes it.
        if tile == 0:
            a_scalar = tl.sum(tl.where(col[None, :] == 0, a_prefix, 0.0), axis=1)
            tl.store(A_LOCAL + batch * T + t, a_scalar, valid_t)
            a_last = tl.sum(tl.where(last_row, a_scalar, 0.0), axis=0)
            tl.store(A_SUMMARY + batch * N_CHUNKS + chunk, a_last)

    @triton.jit
    def _summary_scan(
        A_SUMMARY, B_SUMMARY, INCOMING,
        D: tl.constexpr, N_CHUNKS: tl.constexpr,
        BLOCK_C: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        batch = tl.program_id(0)
        tile = tl.program_id(1)
        chunk = tl.arange(0, BLOCK_C)
        d = tile * BLOCK_D + tl.arange(0, BLOCK_D)
        offsets = (batch * N_CHUNKS + chunk[:, None]) * D + d[None, :]
        a = tl.load(
            A_SUMMARY + batch * N_CHUNKS + chunk, chunk < N_CHUNKS, other=1
        )
        b = tl.load(
            B_SUMMARY + offsets, (chunk[:, None] < N_CHUNKS) & (d[None, :] < D), other=0
        )
        a = tl.broadcast_to(a[:, None], (BLOCK_C, BLOCK_D))
        _, prefix = tl.associative_scan((a, b), 0, _compose)

        # Shift the inclusive prefixes to obtain each chunk's incoming state.
        tl.store(
            INCOMING + offsets + D, prefix,
            (chunk[:, None] + 1 < N_CHUNKS) & (d[None, :] < D),
        )
        tl.store(INCOMING + batch * N_CHUNKS * D + d, 0.0, d < D)

    @triton.jit
    def _correct_scan(
        A_LOCAL, B_LOCAL, INCOMING, Z, P, H, OUT, GRAD_P,
        T: tl.constexpr, D: tl.constexpr, N_CHUNKS: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr, BACKWARD: tl.constexpr,
    ):
        batch = tl.program_id(0)
        chunk = tl.program_id(1)
        tile = tl.program_id(2)
        step = chunk * BLOCK_T + tl.arange(0, BLOCK_T)
        d = tile * BLOCK_D + tl.arange(0, BLOCK_D)
        t = T - 1 - step if BACKWARD else step
        valid_t = step < T
        mask = valid_t[:, None] & (d[None, :] < D)
        p_offsets = batch * T + t
        offsets = (batch.to(tl.int64) * T + t[:, None]) * D + d[None, :]
        a = tl.load(A_LOCAL + p_offsets, valid_t, other=1)
        b = tl.load(B_LOCAL + offsets, mask, other=0)
        incoming = tl.load(
            INCOMING + (batch * N_CHUNKS + chunk) * D + d, d < D, other=0
        )
        result = a[:, None] * incoming[None, :] + b

        if BACKWARD:
            gate = tl.load(P + p_offsets, valid_t, other=0).to(tl.float32)
            gate = tl.where(t == 0, 1.0, gate)
            tl.store(OUT + offsets, gate[:, None] * result, mask)

            z = tl.load(Z + offsets, mask, other=0).to(tl.float32)
            h_prev = tl.load(H + offsets - D, mask & (t[:, None] > 0), other=0)
            grad_p = tl.sum(tl.where(mask, result * (z - h_prev), 0.0), axis=1)
            # Hidden tiles contribute to a shared gate gradient.
            tl.atomic_add(GRAD_P + p_offsets, grad_p, valid_t & (t > 0), sem="relaxed")
        else:
            tl.store(OUT + offsets, result, mask)


def _launch_scan(x, p, *, z=None, h=None):
    batch, length, hidden = x.shape
    block_t, block_d = 128, 32
    n_chunks = triton.cdiv(length, block_t)
    hidden_tiles = triton.cdiv(hidden, block_d)
    grid = (batch, n_chunks, hidden_tiles)
    backward = z is not None
    fp32 = {"device": x.device, "dtype": torch.float32}

    a_local = torch.empty((batch, length), **fp32)
    b_local = torch.empty(x.shape, **fp32)
    a_summary = torch.empty((batch, n_chunks), **fp32)
    b_summary = torch.empty((batch, n_chunks, hidden), **fp32)
    incoming = torch.empty_like(b_summary)

    _local_scan[grid](
        x, p, a_local, b_local, a_summary, b_summary,
        length, hidden, n_chunks, block_t, block_d, backward,
    )
    _summary_scan[(batch, hidden_tiles)](
        a_summary, b_summary, incoming, hidden, n_chunks,
        triton.next_power_of_2(n_chunks), block_d,
    )

    if backward:
        out = torch.empty_like(z)
        grad_p = torch.zeros(p.shape, **fp32)
    else:
        out = torch.empty_like(b_local)
        # The forward specialization does not read these arguments.
        z, h, grad_p = x, out, p

    _correct_scan[grid](
        a_local, b_local, incoming, z, p, h, out, grad_p,
        length, hidden, n_chunks, block_t, block_d, backward,
    )
    if backward:
        return out, grad_p.to(p.dtype)
    return out


class _ParallelEMA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, p):
        z, p = z.contiguous(), p.contiguous()
        h = _launch_scan(z, p)
        ctx.save_for_backward(z, p, h)
        return h.to(torch.promote_types(z.dtype, p.dtype))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        z, p, h = ctx.saved_tensors
        return _launch_scan(grad_output.contiguous(), p, z=z, h=h)
