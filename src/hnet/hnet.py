import torch
from torch import nn
from hnet.ema_kernels import decoder_ema
from hnet.transformer import Transformer
import torch.nn.init as init
from mup import init as mup_init
from torch.nn.functional import normalize

class Encoder(nn.Module):
    def __init__(self, d_hidden):
        super().__init__()
        self.d_hidden = d_hidden
        self.q = nn.Linear(d_hidden, d_hidden, bias=False)
        self.k = nn.Linear(d_hidden, d_hidden, bias=False)
        init.eye_(self.q.weight)
        init.eye_(self.k.weight)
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
        q = normalize(q.float(), dim=-1, eps=1e-8)
        k = normalize(k.float(), dim=-1, eps=1e-8)
        cos_sim = (q * k).sum(-1)
        p = (0.5 * (1-cos_sim)).clamp(0, 1)
        p = torch.concat(
            (self.one.expand(p.shape[0], 1), p),
            dim=1,
        )
        with torch.autocast("cuda", enabled=False):
            b = (p.float()) >= 0.5

        lengths = b.sum(dim=1, dtype=torch.int32)          # (32,)
        ends = lengths.cumsum(dim=0, dtype=torch.int32)
        cu = torch.cat((ends.new_zeros(1), ends))          # (33,), starts at 0, ends at 9200
        return x[b], p, b, cu


class Decoder(nn.Module):
    def __init__(self, d_hidden, context_len):
        super().__init__()
        self.context_len = context_len
        self.linear = nn.Linear(d_hidden, d_hidden, bias=False)
        init.zeros_(self.linear.weight)

    def forward(self, z, p, b, x, cu, metrics=None):
        smooth_z = decoder_ema(z, p[b], cu)
        c = torch.where(b, p, 1 - p)
        ste_c = (c + (1 - c).detach()).unsqueeze(-1)
        chunk_indices = cu[:-1, None] + b.cumsum(dim=1) - 1
        z = smooth_z[chunk_indices]
        z = ste_c * z

        residual = self.linear(x)
        if metrics is not None:
            metrics["activation/residual_rms"] = residual.detach().float().square().mean().sqrt()
            metrics["activation/main_rms"] = z.detach().float().square().mean().sqrt()
        return z + residual


class DimIncreaser(nn.Module):
    def __init__(self, input_d, output_d):
        super().__init__()
        self.vector = nn.Parameter(torch.zeros(output_d - input_d))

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
        window_size=128, *, use_mup=False, mup_attention_numerator=1.0,
    ):
        super().__init__()
        self.use_mup = use_mup
        self.encoder_sequence_model = Transformer(
            dict_size=dict_size, d_hidden=ed_hidden, n_layers=en_layers,
            n_heads=en_heads, context_len=context_len, window_size=window_size, use_mup=use_mup, mup_attention_numerator=mup_attention_numerator,
        )
        self.decoder_sequence_model = Transformer(
            dict_size=dict_size, d_hidden=ed_hidden, n_layers=en_layers,
            n_heads=en_heads, context_len=context_len, window_size=window_size, use_mup=use_mup, mup_attention_numerator=mup_attention_numerator,
        )
        self.encoder = Encoder(ed_hidden)
        self.increase_dim = DimIncreaser(ed_hidden, d_hidden)
        self.transformer = Transformer(
            dict_size=1, d_hidden=d_hidden, n_layers=n_layers,
            n_heads=n_heads, context_len=context_len, varlen=True, use_mup=use_mup, mup_attention_numerator=mup_attention_numerator,
        )
        self.decrease_dim = DimDecreaser(d_hidden, ed_hidden)
        self.decoder = Decoder(ed_hidden, context_len)

    def initialize(self, std=None, e_layer_scaling=1.0, layer_scaling=1.0):
        """Optionally reinitialize transformer matrices, then scale residual outputs once.

        For custom μP initialization, call after set_base_shapes(..., rescale_params=False).
        Router identity matrices, the decoder's zero skip projection, and 1D parameters
        keep their original initialization.
        """
        initializer = mup_init.trunc_normal_ if self.use_mup else init.trunc_normal_
        for stack, scale in (
            (self.encoder_sequence_model, e_layer_scaling),
            (self.transformer, layer_scaling),
            (self.decoder_sequence_model, e_layer_scaling),
        ):
            if std is not None:
                for parameter in stack.parameters():
                    if parameter.dim() == 2:
                        initializer(parameter, std=std, a=-3*std, b=3*std)
            if scale != 1.0:
                stack.initialize(scale)


    def forward(self, input_bytes, *, metrics=None):
        x = self.encoder_sequence_model.compute_hidden_layer(input_bytes, metrics=metrics, stack="encoder")
        encoded, p, b, cu = self.encoder(x)
        encoded = self.increase_dim(encoded)
        encoded_logits = self.transformer.compute_hidden_layer(encoded, cu=cu, embed=False, metrics=metrics, stack="inner")
        z = self.decoder(self.decrease_dim(encoded_logits), p, b, x, cu, metrics=metrics)
        logits = self.decoder_sequence_model(z, embed=False, metrics=metrics, stack="decoder")
        return logits, p, b.to(torch.int64)
