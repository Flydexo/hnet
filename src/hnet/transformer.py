import torch
from torch import nn
import torch.nn.functional as F
from datasets import load_dataset
from functools import reduce
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

class MultiHeadAttention(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len):
        super().__init__()
        self.n_heads = n_heads
        self.d_hidden = d_hidden
        self.qkv = nn.Linear(d_hidden, 3*d_hidden, bias=False)
        self.w = nn.Linear(d_hidden, d_hidden, bias=False)
        self.d_head = d_hidden // n_heads
        self.context_len = context_len
        theta = 10000 ** (-torch.arange(0, self.d_head, 2) / self.d_head)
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
        self.scale = self.d_head ** -0.5

        self.register_buffer(
            "causal_mask",
             torch.ones(context_len, context_len).tril(),
            persistent=False
        )

        assert d_hidden % n_heads == 0
        assert self.d_head % 2 == 0


    def _apply_rope(self, x):
        B, H, T, D = x.shape
        x_even = x[...,::2]
        x_odd = x[...,1::2]

        cos = self.cos[0:T,...]
        sin = self.sin[0:T,...]

        re = x_even * cos - x_odd * sin
        ro = x_even * sin + x_odd * cos

        return torch.stack((re, ro), dim=-1).flatten(start_dim=-2, end_dim=-1)

    def forward(self, x, mask=1):
        B, T, C = x.shape

        assert T <= self.context_len
        
        q,k,v = self.qkv(x).split(self.d_hidden, dim=-1)

        k = k.view(B,T,self.n_heads,-1).transpose(1,2)
        q = q.view(B,T,self.n_heads,-1).transpose(1,2)
        v = v.view(B,T,self.n_heads,-1).transpose(1,2)

        q = self._apply_rope(q)
        k = self._apply_rope(k)

        attention_mask = self.causal_mask[:T,:T]*mask
        
        qk = (q@k.transpose(-1,-2))*self.scale
        qk = qk.masked_fill(attention_mask == 0, float("-inf"))
        output = F.softmax(qk, dim=-1)
        output = output@v
        output = output.transpose(1,2).reshape(B, T, -1)
        
        return self.w(output)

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
        self.layers = nn.ModuleList([TransformerBlock(d_hidden, n_heads, context_len)  for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_hidden)

    def compute_hidden_layer(self, x, mask=1, embed=True):
        if embed:
            x = self.embedding(x)
        output  = reduce(lambda x, layer: layer(x, mask), self.layers, x)
        return self.norm(output)

    def forward(self, x, mask=1, embed=True):
        return self.compute_hidden_layer(x, mask, embed)@self.embedding.weight.T