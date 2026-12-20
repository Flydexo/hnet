import torch
from torch import nn
from functools import reduce
from mup import MuReadout

class RoPE(nn.Module):
    """Rotate adjacent Q/K pairs within each head, leaving V unchanged."""

    def __init__(self, head_dim, context_len):
        super().__init__()
        if head_dim % 2:
            raise ValueError("RoPE requires an even head dimension")
        freq = 10000.0 ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        angles = torch.outer(torch.arange(context_len, dtype=torch.float32), freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, qkv, cu_seqlens=None):
        # Merge Q and K heads for one rotation over [B,T,2H,D] or [C,2H,D].
        qk = qkv[..., :2, :, :].flatten(-3, -2)
        if qkv.is_cuda:
            # The Metal flash_attn shim does not expose the Triton submodule.
            from flash_attn.layers.rotary import apply_rotary_emb

            rotated = apply_rotary_emb(
                qk, self.cos, self.sin, interleaved=True, inplace=False,
                cu_seqlens=cu_seqlens, max_seqlen=self.cos.size(0),
            )
        else:
            if cu_seqlens is None:
                positions = slice(0, qk.size(1))
            else:
                # Subtract each sequence's packed start to reset its chunk positions.
                starts = torch.repeat_interleave(
                    cu_seqlens[:-1], cu_seqlens.diff(), output_size=qk.size(0)
                )
                positions = torch.arange(qk.size(0), device=qk.device) - starts
            cos = self.cos[positions].unsqueeze(-2)
            sin = self.sin[positions].unsqueeze(-2)
            even, odd = qk[..., ::2], qk[..., 1::2]
            rotated = torch.stack(
                (even * cos - odd * sin, even * sin + odd * cos), dim=-1
            ).flatten(-2).to(qkv.dtype)

        rotated = rotated.unflatten(-2, (2, qkv.size(-2)))
        return torch.cat((rotated, qkv[..., 2:, :, :]), dim=-3)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len, window_size=128, *, use_mup=False, mup_attention_numerator=1.0):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_hidden // n_heads
        self.context_len = context_len
        self.window_size = window_size
        self.qkv = nn.Linear(d_hidden, 3 * d_hidden, bias=False)
        self.w = nn.Linear(d_hidden, d_hidden, bias=False)
        self.rope = RoPE(self.d_head, context_len)

        assert d_hidden % n_heads == 0
        assert self.d_head % 2 == 0
        self.softmax_scale = mup_attention_numerator / self.d_head if use_mup else None
        if window_size < 1:
            raise ValueError("window_size must be positive")

    def forward(self, x, cu=None):
        from flash_attn import flash_attn_qkvpacked_func

        batch, length, channels = x.shape
        assert length <= self.context_len

        qkv = self.qkv(x).reshape(batch, length, 3, self.n_heads, self.d_head)

        output = flash_attn_qkvpacked_func(
            self.rope(qkv), causal=True, window_size=(self.window_size - 1, 0),
            softmax_scale=self.softmax_scale,
        )

        return self.w(output.reshape(batch, length, channels))

class NormedAttention(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len, varlen=False, window_size=128, *, use_mup=False, mup_attention_numerator=1.0):
        super().__init__()
        self.norm = nn.RMSNorm(d_hidden)
        if varlen:
            self.mla = VariableLengthMultiHeadAttention(d_hidden, n_heads, context_len, use_mup=use_mup, mup_attention_numerator=mup_attention_numerator)
        else:
            self.mla = MultiHeadAttention(d_hidden, n_heads, context_len, window_size, use_mup=use_mup, mup_attention_numerator=mup_attention_numerator)

    def forward(self, x, cu=None, metrics=None, layer_idx=0):
        normed = self.norm(x)
        attention_residual = self.mla(normed, cu)
        if metrics is not None:
            metrics[f"layers/{layer_idx}/pre_attention_rms"] = x.detach().float().square().mean().sqrt()
            metrics[f"layers/{layer_idx}/post_attention_norm_rms"] = normed.detach().float().square().mean().sqrt()
            metrics[f"layers/{layer_idx}/std_attention_residual"] = attention_residual.detach().float().std(correction=0)
        return attention_residual

class NormedFFN(nn.Module):
    def __init__(self, d_hidden):
        super().__init__()
        self.norm = nn.RMSNorm(d_hidden)
        self.ffn = SwiGLU(d_hidden)

    def forward(self, x, cu, metrics=None, layer_idx=0):
        normed = self.norm(x)
        residual = self.ffn(normed)
        if metrics is not None:
            metrics[f"layers/{layer_idx}/pre_ffn_rms"] = x.detach().float().square().mean().sqrt()
            metrics[f"layers/{layer_idx}/post_ffn_norm_rms"] = normed.detach().float().square().mean().sqrt()
            metrics[f"layers/{layer_idx}/std_ffn_residual"] = residual.detach().float().std(correction=0)
        return residual

class TransformerBlock(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len, varlen=False, window_size=128, *, use_mup=False, mup_attention_numerator=1.0):
        super().__init__()
        self.layers = nn.ModuleList([
            NormedAttention(d_hidden, n_heads, context_len, varlen, window_size, use_mup=use_mup, mup_attention_numerator=mup_attention_numerator),
            NormedFFN(d_hidden)
        ])

    def forward(self, x, cu=None, metrics=None, layer_idx=0):
        return reduce(lambda x, layer: layer(x, cu, metrics=metrics, layer_idx=layer_idx)+x, self.layers, x)

class VariableLengthMultiHeadAttention(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len, *, use_mup=False, mup_attention_numerator=1.0):
        super().__init__()
        self.n_heads = n_heads
        self.d_hidden = d_hidden
        self.qkv = nn.Linear(d_hidden, 3 * d_hidden, bias=False)
        self.w = nn.Linear(d_hidden, d_hidden, bias=False)
        self.d_head = d_hidden // n_heads
        self.context_len = context_len
        self.rope = RoPE(self.d_head, context_len)

        assert d_hidden % n_heads == 0
        assert self.d_head % 2 == 0
        self.softmax_scale = mup_attention_numerator / self.d_head if use_mup else None


    def forward(self, x, cu):
        from flash_attn import flash_attn_varlen_qkvpacked_func

        C, D = x.shape # total chunks, d_hidden

        qkv = self.qkv(x).reshape(-1, 3, self.n_heads, self.d_head)
        output = flash_attn_varlen_qkvpacked_func(
            self.rope(qkv, cu_seqlens=cu), cu, self.context_len, causal=True,
            softmax_scale=self.softmax_scale,
        )

        return self.w(output.reshape(C, D))

class Transformer(nn.Module):
    def __init__(
        self, dict_size, d_hidden, n_layers, n_heads, context_len, varlen=False, window_size=128, *, use_mup=False, mup_attention_numerator=1.0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(dict_size, d_hidden)
        self.layers = nn.ModuleList(
            TransformerBlock(d_hidden, n_heads, context_len, varlen, window_size, use_mup=use_mup, mup_attention_numerator=mup_attention_numerator)
            for _ in range(n_layers)
        )
        self.norm = nn.RMSNorm(d_hidden)
        self.varlen = varlen
        readout = MuReadout if use_mup else nn.Linear
        self.lm_head = readout(d_hidden, dict_size, bias=False)

    def initialize(self, layer_scaling):
        with torch.no_grad():
            for layer in self.layers:
                layer.layers[0].mla.w.weight.mul_(layer_scaling)
                layer.layers[1].ffn.w2.weight.mul_(layer_scaling)

    def compute_hidden_layer(self, x, embed=True, cu=None, metrics=None, *, stack=None):
        if embed:
            x = self.embedding(x)
        for i, layer in enumerate(self.layers):
            layer_idx = f"{stack}/{i}" if stack is not None else i
            x = layer(x, cu=cu, metrics=metrics, layer_idx=layer_idx)
        return self.norm(x)

    def forward(self, x, embed=True, cu=None, metrics=None, *, stack=None):
        return self.lm_head(self.compute_hidden_layer(x, embed, cu, metrics=metrics, stack=stack))

class SwiGLU(nn.Module):
    def __init__(self, d_hidden):
        super().__init__()
        self.silu = nn.SiLU()
        h = (8*d_hidden)//3
        self.w = nn.Linear(d_hidden, h, bias=False)
        self.v = nn.Linear(d_hidden, h, bias=False)
        self.w2 = nn.Linear(h, d_hidden, bias=False)

    def forward(self,x):
        return self.w2(self.silu(self.w(x))*self.v(x))
