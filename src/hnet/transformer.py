import torch
from torch import nn
import torch.nn.functional as F
from datasets import load_dataset
from functools import reduce
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch.nn.attention.varlen import varlen_attn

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
    def __init__(self, d_hidden, n_heads, context_len):
        super().__init__()
        self.n_heads = n_heads
        self.d_hidden = d_hidden
        self.qkv = nn.Linear(d_hidden, 3*d_hidden, bias=False)
        self.w = nn.Linear(d_hidden, d_hidden, bias=False)
        self.d_head = d_hidden // n_heads
        self.context_len = context_len
        self.scale = self.d_head ** -0.5

        self.register_buffer(
            "causal_mask",
             torch.ones(context_len, context_len).tril(),
            persistent=False
        )

        assert d_hidden % n_heads == 0
        assert self.d_head % 2 == 0

        self.mla = torch.nn.MultiheadAttention(d_hidden, n_heads, bias=False, batch_first=True)


    def forward(self, x, cu=None):
        B, T, C = x.shape

        assert T <= self.context_len

        q,k,v = self.qkv(x).split(self.d_hidden, dim=-1)

        attention_mask = self.causal_mask[:T,:T]

        output, _ = self.mla(
            q, k, v, attn_mask=attention_mask, need_weights=False, is_causal=True
        )

        return output

class NormedAttention(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len, varlen=False):
        super().__init__()
        self.norm = nn.LayerNorm(d_hidden)
        if varlen:
            self.mla = VariableLengthMultiHeadAttention(d_hidden, n_heads, context_len)
        else:
            self.mla = MultiHeadAttention(d_hidden, n_heads, context_len)

    def forward(self, x, cu=None):
        normed = self.norm(x)
        return self.mla(normed, cu)

class NormedFFN(nn.Module):
    def __init__(self, d_hidden):
        super().__init__()
        self.norm = nn.LayerNorm(d_hidden)
        self.ffn = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, d_hidden)
        )

    def forward(self, x, cu):
        return self.ffn(self.norm(x))

class TransformerBlock(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len, varlen=False):
        super().__init__()
        self.layers = nn.ModuleList([
            NormedAttention(d_hidden, n_heads, context_len, varlen),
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

        self.register_buffer(
            "causal_mask",
             torch.ones(context_len, context_len).tril(),
            persistent=False
        )

        assert d_hidden % n_heads == 0
        assert self.d_head % 2 == 0


    def forward(self, x, cu):
        C, D = x.shape # total chunks, d_hidden

        q,k,v = self.qkv(x).split(self.d_hidden, dim=-1)

        k = k.view(-1,self.n_heads,self.d_head)
        q = q.view(-1,self.n_heads,self.d_head)
        v = v.view(-1,self.n_heads,self.d_head)

        output = varlen_attn(q, k, v, cu, cu, self.context_len, self.context_len, window_size=(-1, 0))

        print(x.shape, output.shape)

        return output.reshape(C, D)

class Transformer(nn.Module):
    def __init__(self, dict_size, d_hidden, n_layers, n_heads, context_len, varlen=False):
        super().__init__()
        self.embedding = nn.Embedding(dict_size, d_hidden)
        if not varlen:
            self.rope = RoPE(d_hidden, context_len)
        self.layers = nn.ModuleList([TransformerBlock(d_hidden, n_heads, context_len, varlen)  for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_hidden)
        self.varlen = varlen

    def compute_hidden_layer(self, x, embed=True, cu=None):
        if embed:
            x = self.embedding(x)
        if not self.varlen:
            x = self.rope(x)
        output  = reduce(lambda x, layer: layer(x, cu), self.layers, x)
        return self.norm(output)

    def forward(self, x, embed=True, cu=None):
        return self.compute_hidden_layer(x, embed, cu)@self.embedding.weight.T

class SwiGLU(nn.Module):
    def __init__(self, d_hidden):
        super().__init__()
        self.w = nn.Linear(d_hidden, d_hidden, bias=False)
        self.v = nn.Linear(d_hidden, d_hidden, bias=False)
        self.w2 = nn.Linear(d_hidden, d_hidden, bias=False)

    def forward(self,x):
        return self.w2(nn.SiLU(self.w(x))*self.v(x))
