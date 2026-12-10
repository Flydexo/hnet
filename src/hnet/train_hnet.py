"""Train H-Net with the notebook's next-token training loop."""

import os
from pathlib import Path

import hydra
import torch
import trackio
from datasets import load_dataset
from dotenv import load_dotenv
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from hnet.ema_kernels import decoder_ema, ema_backend
from hnet.transformer import Transformer
from torch.profiler import profile, ProfilerActivity, record_function

TOKENIZER = {"<pad>": 0, "A": 1, "T": 2, "C": 3, "G": 4, "N": 5}


class Encoder(nn.Module):
    def __init__(self, d_hidden):
        super().__init__()
        self.d_hidden = d_hidden
        self.q = nn.Linear(d_hidden, d_hidden)
        self.k = nn.Linear(d_hidden, d_hidden)

    def forward(self, x):
        q = self.q(x)[:, 1:, :]
        k = self.k(x)[:, :-1, :]
        nq = torch.linalg.vector_norm(q, dim=-1)
        nk = torch.linalg.vector_norm(k, dim=-1)
        dot_prod = (q * k).sum(-1)
        p = 0.5 * (1 - dot_prod / (nq * nk))
        p = torch.concat(
            (torch.tensor([1]).to(p.device).unsqueeze(1).expand(p.shape[0], 1), p),
            dim=1,
        )
        with torch.autocast("cuda", enabled=False):
            b = (p.float()) >= 0.5
        x = pad_sequence([x[i][b[i]] for i in range(x.shape[0])], batch_first=True)
        return x, p, b


class Decoder(nn.Module):
    def __init__(self, d_hidden):
        super().__init__()
        self.linear = nn.Linear(d_hidden, d_hidden)

    def forward(self, z, p, b, x):
        smooth_z = decoder_ema(z, p[:, :z.shape[1]])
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
        self, dict_size, context_len, ed_hidden, en_layers, en_heads, d_hidden, n_layers, n_heads
    ):
        super().__init__()
        self.sequence_model = Transformer(
            dict_size=dict_size, d_hidden=ed_hidden, n_layers=en_layers,
            n_heads=en_heads, context_len=context_len,
        )
        self.encoder = Encoder(ed_hidden)
        self.increase_dim = DimIncreaser(ed_hidden, d_hidden)
        self.transformer = Transformer(
            dict_size=1, d_hidden=d_hidden, n_layers=n_layers,
            n_heads=n_heads, context_len=context_len,
        )
        self.decrease_dim = DimDecreaser(d_hidden, ed_hidden)
        self.decoder = Decoder(ed_hidden)

    def forward(self, input_bytes):
        x = self.sequence_model.compute_hidden_layer(input_bytes)
        encoded, p, b = self.encoder(x)
        encoded = self.increase_dim(encoded)
        encoded_logits = self.transformer.compute_hidden_layer(encoded, embed=False)
        z = self.decoder(self.decrease_dim(encoded_logits), p, b, x)
        logits = self.sequence_model(z, embed=False)
        return logits, p, b.to(torch.int64)


def ratio_loss(probabilities, boundaries, compression_ratio):
    probability_sum = probabilities.sum(dim=1)
    boundary_sum = boundaries.sum(dim=1)
    n = compression_ratio
    loss = n / (n - 1) * (
        (n - 1) * probability_sum * boundary_sum
        + (1 - probability_sum) * (1 - boundary_sum)
    )
    return loss.mean()


@hydra.main(version_base="1.3", config_path="conf", config_name="hnet")
def main(cfg: DictConfig) -> None:
    load_dotenv(Path(get_original_cwd()) / ".env")
    device = torch.device(cfg.device)
    context_len = cfg.model.context_len
    dataset = load_dataset(
        cfg.data.name, split=cfg.data.split, token=os.getenv("HF_TOKEN") or None
    )
    dataset = dataset.shuffle(seed=cfg.data.shuffle_seed).with_format("torch")

    train_set, test_set = torch.utils.data.dataset.random_split(dataset, [0.8, 0.2])

    dataloader = DataLoader(
        train_set, num_workers=cfg.data.num_workers, batch_size=cfg.data.batch_size
    )

    test_dataloader = DataLoader(
        test_set, num_workers=cfg.data.num_workers, batch_size=cfg.data.batch_size
    )

    model = HNet(**cfg.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.lr)
    ce_loss = nn.CrossEntropyLoss()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    trackio.init(
        project=cfg.trackio.project,
        name=cfg.trackio.run_name,
        server_url=os.getenv("TRACKIO_SERVER_URL"),
        config={
            **OmegaConf.to_container(cfg, resolve=True),
            "ema_backend": ema_backend(device),
            "total_params": total_params,
            "trainable_params": trainable_params,
        },
    )
    try:
        # L = len(dataloader)
        limit = 1000
        events = []
        lengths = []
        vram = []

        def save_trace(prof):
            trace_path = Path(get_original_cwd()) / cfg.trace_path
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            prof.export_chrome_trace(str(trace_path))
            print(f"Saved trace to {trace_path}")

        schedule = torch.profiler.schedule(
            wait=100,
            warmup=3,
            active=2,
            repeat=1,
        )
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=True,
            schedule=schedule,
            on_trace_ready=save_trace,
        ) as prof:
            with record_function("training_loop"):
                for i, batch in enumerate(dataloader):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    with record_function("loading & transforming batch"):
                        sequences = batch["sequence"]
                        encoded_sequences = [torch.tensor([TOKENIZER[c] for c in seq]) for seq in sequences]
                        padded = pad_sequence(encoded_sequences, batch_first=True, padding_value=0)
                        chunks_in_batch = len(sequences) * (encoded_sequences[0].shape[-1] // context_len)
                        input_ids = padded.view(chunks_in_batch, -1)[..., :context_len].to(device)
                    with torch.autocast("cuda", torch.bfloat16):
                        with record_function("model forward"):
                            logits, p, b = model(input_ids)
                        logits = logits[:, :-1, :].transpose(-2, -1)
                        target = input_ids[..., 1:]
                        cross_entropy = ce_loss(logits, target)
                        routing_loss = ratio_loss(p, b, cfg.loss.compression_ratio)
                        batch_loss = cross_entropy + cfg.loss.ratio_loss_coefficient*routing_loss
                    with record_function("backward"):
                        batch_loss.backward()
                    with record_function("optimizing"):
                        optimizer.step()
                        optimizer.zero_grad()
                    end.record()
                    events.append((start, end))
                    lengths.append(float(input_ids.shape[0]*input_ids.shape[1]))
                    vram.append(torch.cuda.max_memory_allocated())
                    prof.step()
                    if i == limit:
                        break
        torch.cuda.synchronize()
        times = []
        for (start,end) in events:
            times.append(start.elapsed_time(end))

        mean_time_per_batch = torch.tensor(times).mean()
        tokens_per_batch = torch.tensor(lengths).mean()
        throughput = tokens_per_batch/mean_time_per_batch
        peak_vram = torch.tensor(vram).max()
        print(f"Tok/s: {(throughput*1000).round().item()}")
        print(f"Peak VRAM: {(peak_vram / 1024**2).round().item()} MB")

            # loss_value = batch_loss.item()
            # cross_entropy_value = cross_entropy.item()
            # trackio.log(
            #     {
            #         "train/loss": loss_value,
            #         "train/cross_entropy": cross_entropy_value,
            #         "train/ratio_loss": routing_loss.item(),
            #     },
            #     step=i,
            # )

            # print(loss_value, cross_entropy_value, f"{i / L * 100}%")

        # if cfg.checkpoint_path is not None:
        #     checkpoint_path = Path(get_original_cwd()) / cfg.checkpoint_path
        #     checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        #     torch.save(
        #         {
        #             "model": model.state_dict(),
        #             "model_config": OmegaConf.to_container(cfg.model, resolve=True),
        #         },
        #         checkpoint_path,
        #     )
        #     print(f"Saved checkpoint to {checkpoint_path}")

        # for i, batch in enumerate(test_dataloader):
        #     sequences = batch["sequence"]
        #     encoded_sequences = [torch.tensor([TOKENIZER[c] for c in seq]) for seq in sequences]
        #     padded = pad_sequence(encoded_sequences, batch_first=True, padding_value=0)
        #     chunks_in_batch = len(sequences) * (encoded_sequences[0].shape[-1] // context_len)
        #     input_ids = padded.view(chunks_in_batch, -1)[..., :context_len].to(device)
        #     logits, p, b = model(input_ids)
        #     logits = logits[:, :-1, :].transpose(-2, -1)
        #     target = input_ids[..., 1:]
        #     cross_entropy = ce_loss(logits, target)
        #     cross_entropy_value = cross_entropy.item()
        #     trackio.log(
        #         {
        #             "test/cross_entropy": cross_entropy_value,
        #         },
        #         step=i,
        #     )


    finally:
        trackio.finish()

    print(f"Total: {total_params:,} | Trainable: {trainable_params:,}")


if __name__ == "__main__":
    main()
