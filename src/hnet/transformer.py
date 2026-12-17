import torch
from torch import nn
import torch.nn.functional as F
from datasets import load_dataset
from functools import reduce
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch.nn.attention.varlen import varlen_attn
from flash_attn import flash_attn_varlen_qkvpacked_func, flash_attn_qkvpacked_func

class ChunkedRoPE(nn.Module):
    def __init__(self, d_hidden, context_len):
        super().__init__()
        self.context_len = context_len
        self.d_hidden = d_hidden
        theta = 10000 ** (-torch.arange(0, self.d_hidden, 2) / self.d_hidden)
        positions = torch.arange(0, self.context_len)
        A = positions.unsqueeze(1) * theta.unsqueeze(0)
        self.register_buffer(
            "cos",
             A.cos(),
            persistent=False
        )
        self.register_buffer(
            "sin",
             A.sin(),
            persistent=False
        )

    def forward(self, x):
        #B, H, T, D = x.shape
        B, T, D = x.shape
        x_even = x[...,::2]
        x_odd = x[...,1::2]

        cos = self.cos[0:T,...]
        sin = self.sin[0:T,...]

        re = x_even * cos - x_odd * sin
        ro = x_even * sin + x_odd * cos

        return torch.stack((re, ro), dim=-1).flatten(start_dim=-2, end_dim=-1)

class RoPE(nn.Module):
    def __init__(self, d_hidden, context_len):
        super().__init__()
        self.context_len = context_len
        self.d_hidden = d_hidden
        theta = 10000 ** (-torch.arange(0, self.d_hidden, 2) / self.d_hidden)
        positions = torch.arange(0, self.context_len)
        A = positions.unsqueeze(1) * theta.unsqueeze(0)
        self.register_buffer(
            "cos",
             A.cos(),
            persistent=False
        )
        self.register_buffer(
            "sin",
             A.sin(),
            persistent=False
        )

    def forward(self, x):
        #B, H, T, D = x.shape
        B, T, D = x.shape
        x_even = x[...,::2]
        x_odd = x[...,1::2]

        cos = self.cos[0:T,...]
        sin = self.sin[0:T,...]

        re = x_even * cos - x_odd * sin
        ro = x_even * sin + x_odd * cos

        return torch.stack((re, ro), dim=-1).flatten(start_dim=-2, end_dim=-1)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len, window_size=128):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_hidden // n_heads
        self.context_len = context_len
        self.window_size = window_size
        self.qkv = nn.Linear(d_hidden, 3 * d_hidden, bias=False)
        self.w = nn.Linear(d_hidden, d_hidden, bias=False)
        self.scale = self.d_head ** -0.5
        #self.rope = RoPE(d_hidden, context_len)

        assert d_hidden % n_heads == 0
        assert self.d_head % 2 == 0
        if window_size < 1:
            raise ValueError("window_size must be positive")

        # slopes = 2.0 ** (-torch.arange(1, n_heads // 2 + 1, dtype=torch.float32))
        # self.register_buffer(
        #     "slopes", torch.cat([slopes, slopes.new_zeros(n_heads % 2), -slopes])
        # )

    def forward(self, x, cu=None):
        batch, length, channels = x.shape
        assert length <= self.context_len

        qkv = self.qkv(x).reshape(batch, length, 3, self.n_heads, self.d_head)

        output = flash_attn_qkvpacked_func(qkv, causal=True, window_size=(-1, 0))

        # q, k, v = self.qkv(x).reshape(
        #     batch, length, 3, self.n_heads, self.d_head
        # ).unbind(dim=2)
        # q = self.rope(q)
        # k = self.rope(k)
        # slopes = self.slopes.float()

        # if x.is_cuda:
        #     from flash_sigmoid import flash_attn_func

        #     # FlashSigmoid requires fp16 or bf16, including when evaluating without autocast.
        #     if q.dtype == torch.float32:
        #         q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
        #     output = flash_attn_func(
        #         q, k, v, causal=True, window_size=(self.window_size - 1, 0),
        #         alibi_slopes=slopes,
        #     ).to(x.dtype)
        # else:
        #     positions = torch.arange(length, device=x.device)
        #     distance = positions[:, None] - positions
        #     allowed = (distance >= 0) & (distance < self.window_size)
        #     scores = (q.transpose(1, 2) @ k.permute(0, 2, 3, 1)) * self.scale
        #     scores = scores - slopes[:, None, None] * distance
        #     weights = scores.sigmoid().masked_fill(~allowed, 0).to(v.dtype)
        #     output = (weights @ v.transpose(1, 2)).transpose(1, 2)

        return self.w(output.reshape(batch, length, channels))

class NormedAttention(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len, varlen=False, window_size=128):
        super().__init__()
        self.norm = nn.RMSNorm(d_hidden)
        if varlen:
            self.mla = VariableLengthMultiHeadAttention(d_hidden, n_heads, context_len)
        else:
            self.mla = MultiHeadAttention(d_hidden, n_heads, context_len, window_size)

    def forward(self, x, cu=None):
        normed = self.norm(x)
        return self.mla(normed, cu)

class NormedFFN(nn.Module):
    def __init__(self, d_hidden):
        super().__init__()
        self.norm = nn.RMSNorm(d_hidden)
        self.ffn = SwiGLU(d_hidden)

    def forward(self, x, cu):
        return self.ffn(self.norm(x))

class TransformerBlock(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len, varlen=False, window_size=128):
        super().__init__()
        self.layers = nn.ModuleList([
            NormedAttention(d_hidden, n_heads, context_len, varlen, window_size),
            NormedFFN(d_hidden)
        ])

    def forward(self, x, cu=None):
        return reduce(lambda x, layer: layer(x, cu)+x, self.layers, x)

class VariableLengthMultiHeadAttention(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len):
        super().__init__()
        self.n_heads = n_heads
        self.d_hidden = d_hidden
        self.qkv = nn.Linear(d_hidden, 3*d_hidden, bias=False)
        self.w = nn.Linear(d_hidden, d_hidden, bias=False)
        self.d_head = d_hidden // n_heads
        self.context_len = context_len
        self.scale = self.d_head ** -0.5

        assert d_hidden % n_heads == 0
        assert self.d_head % 2 == 0


    def forward(self, x, cu):
        C, D = x.shape # total chunks, d_hidden

        qkv = self.qkv(x).reshape(-1, 3, self.n_heads, self.d_head)

        # q,k,v = self.qkv(x).split(self.d_hidden, dim=-1)

        # k = self.rope(k.view(-1,self.n_heads,self.d_head), cu)
        # q = self.rope(q.view(-1,self.n_heads,self.d_head), cu)
        # v = v.view(-1,self.n_heads,self.d_head)

        output = flash_attn_varlen_qkvpacked_func(qkv, cu, self.context_len, window_size=(-1, 0))
        # output = flash_attn_varlen_func(q, k, v, cu, cu, self.context_len, self.context_len, window_size=(-1, 0))

        return self.w(output.reshape(C, D))

class Transformer(nn.Module):
    def __init__(self, dict_size, d_hidden, n_layers, n_heads, context_len, varlen=False, window_size=128):
        super().__init__()
        self.embedding = nn.Embedding(dict_size, d_hidden)
        self.layers = nn.ModuleList(
            TransformerBlock(d_hidden, n_heads, context_len, varlen, window_size)
            for _ in range(n_layers)
        )
        self.norm = nn.RMSNorm(d_hidden)
        self.varlen = varlen
        self.lm_head = nn.Linear(d_hidden, dict_size,bias=False)

    def compute_hidden_layer(self, x, embed=True, cu=None):
        if embed:
            x = self.embedding(x)
        output  = reduce(lambda x, layer: layer(x, cu), self.layers, x)
        return self.norm(output)

    def forward(self, x, embed=True, cu=None):
        return self.lm_head(self.compute_hidden_layer(x, embed, cu))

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
