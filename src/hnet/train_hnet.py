"""Train H-Net with the notebook's next-token training loop."""

import os
from pathlib import Path

import hydra
from sympy.printing.codeprinter import Lambda
import torch
from torch.optim import lr_scheduler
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
from contextlib import contextmanager
from hnet.hnet import HNet
from torch.optim.lr_scheduler import LambdaLR
import math
from torch.nn.utils import clip_grad_norm_
import numpy as np

@contextmanager
def maybe_profile(activities, record_shapes,
    profile_memory,
    schedule,
    on_trace_ready, enabled: bool):
    if not enabled:
        yield None
        return

    with torch.profiler.profile(
        activities=activities,
        schedule=schedule,
        profile_memory=profile_memory,
        on_trace_ready=on_trace_ready,
        record_shapes=record_shapes
    ) as prof:
        yield prof

TOKENIZER = {"<pad>": 0, "A": 1, "T": 2, "C": 3, "G": 4, "N": 5}

LUT = np.full(256, 255, dtype=np.uint8)

for base, token in TOKENIZER.items():
    if len(base) == 1:
        LUT[ord(base)] = token


def tokenize(batch):
    sequences = batch["sequence"]

    raw = np.frombuffer(
        "".join(sequences).encode("ascii"),
        dtype=np.uint8,
    )

    ids = LUT[raw].reshape(len(sequences), -1)

    if (ids == 255).any():
        raise ValueError("Unknown DNA base")

    return {"input_ids": ids}

def ratio_loss(probabilities, boundaries, compression_ratio):
    probability_sum = probabilities.float().mean(dim=1)
    boundary_sum = boundaries.float().mean(dim=1)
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
    train_set = load_dataset(
        cfg.data.name, split=cfg.data.train_split, token=os.getenv("HF_TOKEN") or None
    )
    train_set = train_set.map(tokenize, batched=True, remove_columns=train_set.column_names, num_proc=cfg.data.num_proc).with_format("torch")

    test_set = load_dataset(
        cfg.data.name, split=cfg.data.test_split, token=os.getenv("HF_TOKEN") or None
    )
    test_set = test_set.map(tokenize, batched=True, remove_columns=test_set.column_names, num_proc=cfg.data.num_proc).with_format("torch")

    dataloader = DataLoader(
        train_set, num_workers=cfg.data.num_workers, batch_size=cfg.data.batch_size, pin_memory=device.type =="cuda"
    )

    test_dataloader = DataLoader(
        test_set, num_workers=cfg.data.num_workers, batch_size=cfg.data.batch_size, pin_memory=device.type =="cuda"
    )

    model = HNet(**cfg.model).to(device)

    if cfg.compilation.enabled:
        model = torch.compile(
            model,
            fullgraph=cfg.compilation.fullgraph,
            dynamic=cfg.compilation.dynamic,
            backend=cfg.compilation.backend,
            mode=cfg.compilation.mode
        )

    # Optimizer

    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    optim_groups = [
        {"params": decay_params},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(optim_groups, lr=cfg.optimizer.lr, betas=(cfg.optimizer.beta1, cfg.optimizer.beta2))


    ce_loss = nn.CrossEntropyLoss(ignore_index=TOKENIZER["<pad>"])
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    def lambda_scheduler(step):
        if step < cfg.optimizer.warmup_steps:
            return step/cfg.optimizer.warmup_steps
        elif step < (1-cfg.optimizer.lr_decay)*cfg.optimizer.steps:
            return 1.0
        else:
            return 1.0-math.sqrt((cfg.optimizer.steps-step)/(cfg.optimizer.lr_decay*cfg.optimizer.steps))

    scheduler = LambdaLR(optimizer, lr_lambda=lambda step: lambda_scheduler(step))

    trackio.init(
        project=cfg.trackio.project,
        name=cfg.trackio.run_name,
        server_url=os.getenv("TRACKIO_SERVER_URL"),
        config={
            **OmegaConf.to_container(cfg, resolve=True),
            "ema_backend": ema_backend(device),
            "sequence_attention_backend": "flash_sigmoid" if device.type == "cuda" else "torch",
            "total_params": total_params,
            "trainable_params": trainable_params,
        },
    )
    try:
        # L = len(dataloader)
        limit = cfg.optimizer.steps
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
        with maybe_profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=True,
            schedule=schedule,
            on_trace_ready=save_trace,
            enabled=cfg.profiling.enabled
        ) as prof:
            with record_function("training_loop"):
                for i, batch in enumerate(dataloader):
                    if cfg.device == "cuda":
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                    with record_function("loading & transforming batch"):
                        sequences = batch["sequence"]
                        #encoded_sequences = [torch.tensor([TOKENIZER[c] for c in seq]) for seq in sequences]
                        #padded = pad_sequence(encoded_sequences, batch_first=True, padding_value=0)
                        #chunks_in_batch = len(sequences) * (encoded_sequences[0].shape[-1] // context_len)
                        #input_ids = padded.view(chunks_in_batch, -1)[..., :context_len].to(device)
                        #
                        ids = batch["input_ids"].to(device, dtype=torch.long, non_blocking=True)
                    with torch.autocast("cuda", torch.bfloat16):
                        targets = torch.zeros_like(ids)
                        targets[:, :-1] = ids[:, 1:]

                        input_ids = ids.view(-1, context_len)
                        targets = targets.view(-1, context_len)

                        with record_function("model forward"):
                            logits, p, b = model(input_ids)
                        logits = logits[:, :-1, :].transpose(-2, -1)
                        cross_entropy = ce_loss(logits, targets)
                        routing_loss = ratio_loss(p, b, cfg.loss.compression_ratio)
                        batch_loss = cross_entropy + cfg.loss.ratio_loss_coefficient*routing_loss
                    with record_function("backward"):
                        batch_loss.backward()
                    with record_function("optimizing"):
                        clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad()
                    if cfg.device == "cuda":
                        end.record()
                        events.append((start, end))
                        lengths.append(float(input_ids.shape[0]*input_ids.shape[1]))
                        vram.append(torch.cuda.max_memory_allocated())
                    if cfg.profiling.enabled:
                        prof.step()
                    if i == limit:
                        break
                    if i % 10 == 0:
                        trackio.log({
                            "train/loss": batch_loss.item(),
                            "train/cross_entropy": cross_entropy.item(),
                            "train/ratio_loss": routing_loss.item(),
                        }, step=i)

        if cfg.device == "cuda":
            torch.cuda.synchronize()
            times = []
            for (start,end) in events:
                times.append(start.elapsed_time(end))

            mean_time_per_batch = torch.tensor(times).mean()
            tokens_per_batch = torch.tensor(lengths).mean()
            throughput = tokens_per_batch/mean_time_per_batch
            peak_vram = torch.tensor(vram).max()
            tokens_per_second = (throughput * 1000).item()
            peak_vram_mb = (peak_vram / 1024**2).item()
            print(f"Tok/s: {tokens_per_second:.0f}")
            print(f"Peak VRAM: {peak_vram_mb:.0f} MB")
            trackio.log({
                "train/tokens_per_second": tokens_per_second,
                "train/peak_vram_mb": peak_vram_mb,
                "train/loss": batch_loss.item(),
                "train/cross_entropy": cross_entropy.item(),
                "train/ratio_loss": routing_loss.item(),
            })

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

        for i, batch in enumerate(test_dataloader):
            ids = batch["input_ids"]
            targets = torch.zeros_like(ids)
            targets[:,:-1] = ids[:,1:]
            input_ids = ids.view(-1, context_len).to(device)
            targets = targets.view(-1, context_len).to(device)
            logits, p, b = model(input_ids)
            cross_entropy = ce_loss(logits.transpose(1, 2), targets)
            cross_entropy_value = cross_entropy.item()
            trackio.log(
                {
                    "test/cross_entropy": cross_entropy_value,
                },
                step=i,
            )


    finally:
        trackio.finish()

    print(f"Total: {total_params:,} | Trainable: {trainable_params:,}")


if __name__ == "__main__":
    main()
