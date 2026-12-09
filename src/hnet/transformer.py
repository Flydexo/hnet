import torch
from torch import nn
import torch.nn.functional as F
from datasets import load_dataset
from functools import reduce
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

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

        print(x_even.shape, cos.shape)
        
        re = x_even * cos - x_odd * sin
        ro = x_even * sin + x_odd * cos

        return torch.stack((re, ro), dim=-1).flatten(start_dim=-2, end_dim=-1)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len):
        super().__init__()
        self.n_heads = n_heads
        self.d_hidden = d_hidden

        self.register_buffer(
            "causal_mask",
             torch.ones(context_len, context_len, dtype=torch.bool).triu(diagonal=1),
             persistent=False
        )

        assert d_hidden % n_heads == 0

        self.mla = torch.nn.MultiheadAttention(d_hidden, n_heads, bias=False, batch_first=True)

    def forward(self, x, mask=None):
        length = x.shape[1]
        attention_mask = self.causal_mask[:length, :length]
        if mask is not None:
            attention_mask = attention_mask | (mask == 0)

        output, _ = self.mla(
            x, x, x, attn_mask=attention_mask, need_weights=False, is_causal=mask is None
        )
        return output

class NormedAttention(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len):
        super().__init__()
        self.norm = nn.LayerNorm(d_hidden)
        self.mla = MultiHeadAttention(d_hidden, n_heads, context_len)

    def forward(self, x, mask):
        normed = self.norm(x)
        return self.mla(normed, mask)

class NormedFFN(nn.Module):
    def __init__(self, d_hidden):
        super().__init__()
        self.norm = nn.LayerNorm(d_hidden)
        self.ffn = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, d_hidden)
        )

    def forward(self, x, mask):
        return self.ffn(self.norm(x))

class TransformerBlock(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len):
        super().__init__()
        self.layers = nn.ModuleList([
            NormedAttention(d_hidden, n_heads, context_len),
            NormedFFN(d_hidden)
        ])

    def forward(self, x, mask):
        return reduce(lambda x, layer: layer(x, mask)+x, self.layers, x)

class Transformer(nn.Module):
    def __init__(self, dict_size, d_hidden, n_layers, n_heads, context_len):
        super().__init__()
        self.embedding = nn.Embedding(dict_size, d_hidden)
        self.rope = RoPE(d_hidden, context_len)
        self.layers = nn.ModuleList([TransformerBlock(d_hidden, n_heads, context_len)  for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_hidden)

    def compute_hidden_layer(self, x, mask=None, embed=True):
        if embed:
            x = self.embedding(x)
        x = self.rope(x)
        output  = reduce(lambda x, layer: layer(x, mask), self.layers, x)
        return self.norm(output)

    def forward(self, x, mask=None, embed=True):
        return self.compute_hidden_layer(x, mask, embed)@self.embedding.weight.T