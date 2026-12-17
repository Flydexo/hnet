import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from hnet.ema_kernels import decoder_ema
from hnet.transformer import Transformer

class Encoder(nn.Module):
    def __init__(self, d_hidden):
        super().__init__()
        self.d_hidden = d_hidden
        self.q = nn.Linear(d_hidden, d_hidden, bias=False)
        self.k = nn.Linear(d_hidden, d_hidden, bias=False)
        self.register_buffer(
            "one",
            torch.tensor([1]).unsqueeze(1),
            persistent=False
        )
        self.register_buffer(
            "zero",
            torch.tensor([0]).unsqueeze(1),
            persistent=False
        )

    def forward(self, x):
        B, T, D = x.shape
        q = self.q(x)[:, 1:, :]
        k = self.k(x)[:, :-1, :]
        nq = torch.linalg.vector_norm(q, dim=-1)
        nk = torch.linalg.vector_norm(k, dim=-1)
        dot_prod = (q * k).sum(-1)
        p = 0.5 * (1 - dot_prod / (nq * nk))
        p = torch.concat(
            (self.one.expand(p.shape[0], 1), p),
            dim=1,
        )
        with torch.autocast("cuda", enabled=False):
            b = (p.float()) >= 0.5
        # cu = b.reshape(-1)*torch.arange(1, B*T+1, device=x.device)
        # idx = torch.cat((self.zero, cu.nonzero()), dim=0)
        # cu = cu[idx].reshape(-1).to(torch.int32)
        # x = x.reshape(-1, x.shape[-1])
        # return x, p, b, cu

        lengths = b.sum(dim=1, dtype=torch.int32)          # (32,)
        ends = lengths.cumsum(dim=0, dtype=torch.int32)
        cu = torch.cat((ends.new_zeros(1), ends))          # (33,), starts at 0, ends at 9200
        return x[b], p, b, cu


class Decoder(nn.Module):
    def __init__(self, d_hidden, context_len):
        super().__init__()
        self.context_len = context_len
        self.linear = nn.Linear(d_hidden, d_hidden, bias=False)

    def forward(self, z, p, b, x, cu):

        ############
        # lengths = cu[1:] - cu[:-1]
        # #width = int(lengths.max().item())
        # width = self.context_len

        # t = torch.arange(width, device=z.device)
        # valid = t[None, :] < lengths[:, None]
        # rows = (cu[:-1, None] + t[None, :]).masked_fill(~valid, 0)

        # z_dense = z[rows].masked_fill(~valid[..., None], 0)
        # #p_dense = p[rows].masked_fill(~valid, 0)
        # p_dense = p
        # smooth_z = decoder_ema(z_dense, p_dense)

        ############


        #smooth_z = decoder_ema(z, p[:, :z.shape[1]])
        #
        lengths = cu[1:] - cu[:-1]                     # (B,)
        t = torch.arange(self.context_len, device=z.device)
        valid = t[None, :] < lengths[:, None]          # (B, context_len)
        rows = (cu[:-1, None] + t[None, :]).masked_fill(~valid, 0)

        z_dense = z[rows].masked_fill(~valid[..., None], 0)
        p_dense = p[b][rows].masked_fill(~valid, 0)
        smooth_z = decoder_ema(z_dense, p_dense)

        c = torch.where(b, p, 1 - p)
        ste_c = (c + (1 - c).detach()).unsqueeze(-1)
        b = b.long()
        chunk_indices = b.cumsum(dim=1) - 1
        batch_indices = torch.arange(smooth_z.shape[0], device=smooth_z.device).unsqueeze(1)
        z = smooth_z[batch_indices, chunk_indices]
        z = ste_c * z

        z = z + self.linear(x)
        return z


class DimIncreaser(nn.Module):
    def __init__(self, input_d, output_d):
        super().__init__()
        self.vector = nn.Parameter(torch.randn(output_d - input_d))

    def forward(self, x):
        ones = [1 for _ in range(len(x.shape) - 1)]
        dims = [d for d in x.shape[:-1]]
        return torch.concat((x, self.vector.view(*ones, -1).expand(*dims, -1)), dim=-1)


class DimDecreaser(nn.Module):
    def __init__(self, input_d, output_d):
        super().__init__()
        self.input_d = input_d
        self.output_d = output_d

    def forward(self, x):
        return x[..., :self.output_d]


class HNet(nn.Module):
    def __init__(
        self, dict_size, context_len, ed_hidden, en_layers, en_heads, d_hidden, n_layers, n_heads,
        window_size=128,
    ):
        super().__init__()
        self.encoder_sequence_model = Transformer(
            dict_size=dict_size, d_hidden=ed_hidden, n_layers=en_layers,
            n_heads=en_heads, context_len=context_len, window_size=window_size,
        )
        self.decoder_sequence_model = Transformer(
            dict_size=dict_size, d_hidden=ed_hidden, n_layers=en_layers,
            n_heads=en_heads, context_len=context_len, window_size=window_size,
        )
        self.encoder = Encoder(ed_hidden)
        self.increase_dim = DimIncreaser(ed_hidden, d_hidden)
        self.transformer = Transformer(
            dict_size=1, d_hidden=d_hidden, n_layers=n_layers,
            n_heads=n_heads, context_len=context_len, varlen=True
        )
        self.decrease_dim = DimDecreaser(d_hidden, ed_hidden)
        self.decoder = Decoder(ed_hidden, context_len)

    def forward(self, input_bytes):
        x = self.encoder_sequence_model.compute_hidden_layer(input_bytes)
        encoded, p, b, cu = self.encoder(x)
        encoded = self.increase_dim(encoded)
        encoded_logits = self.transformer.compute_hidden_layer(encoded, cu=cu, embed=False)
        z = self.decoder(self.decrease_dim(encoded_logits), p, b, x, cu)
        logits = self.decoder_sequence_model(z, embed=False)
        return logits, p, b.to(torch.int64)
