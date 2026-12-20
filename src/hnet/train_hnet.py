"""Train H-Net with the notebook's next-token training loop."""

import os
from io import BytesIO
from time import perf_counter
from pathlib import Path

from datasets.iterable_dataset import islice
from hydra.core.hydra_config import HydraConfig
import hydra
import torch
import trackio
from datasets import load_dataset
from dotenv import load_dotenv
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader

from hnet.ema_kernels import ema_backend
from torch.profiler import ProfilerActivity, record_function
from contextlib import contextmanager
from hnet.hnet import HNet
from hnet.mfu import ModelFlops, peak_tflops, utilization
from torch.optim.lr_scheduler import LambdaLR
import math
from torch.nn.utils import clip_grad_norm_
import numpy as np
from mup import MuAdamW, set_base_shapes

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
    sequences = batch["seq"]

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


@torch.no_grad()
def routing_metrics(probabilities, boundaries):
    # Every context starts with a forced boundary. The next row's first
    # boundary closes the previous row's last chunk, including singleton rows.
    mask = boundaries.bool().cpu().numpy()
    starts = np.flatnonzero(mask)
    lengths = np.diff(starts, append=mask.size)
    p50, p95 = np.percentile(lengths, [50, 95])
    probs = probabilities.float()
    return {
        "routing/boundary_fraction": starts.size / mask.size,
        "routing/mean_probability": probs.mean().item(),
        "routing/compression_ratio": mask.size / starts.size,
        "routing/chunk_length_p50": float(p50),
        "routing/chunk_length_p95": float(p95),
        "routing/probability_std": probs.std(correction=0).item(),
        "routing/forced_only_fraction": float((mask.sum(axis=1) == 1).mean()),
    }


def gradient_norm(module):
    grads = [param.grad for param in module.parameters() if param.grad is not None]
    return nn.utils.get_total_norm(grads)


def synchronized_time(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    return perf_counter()


def artifact_path(configured, filename):
    if configured:
        return Path(get_original_cwd()) / configured
    return Path(HydraConfig.get().runtime.output_dir) / filename


def profile_schedule(steps):
    # Reserve the active steps first, even for one-step smoke tests.
    active = min(2, steps)
    warmup = min(3, steps - active)
    return torch.profiler.schedule(
        wait=min(100, steps - warmup - active), warmup=warmup, active=active, repeat=1
    )


def ablation_endpoints(limit, warmup, decay, interval):
    if interval <= 0 or limit % interval or not 0 < decay < interval:
        raise ValueError("Ablation needs a multiple of the interval and a shorter positive decay")
    # Skip budgets whose decay would interrupt warmup.
    ends = [n for n in range(interval, limit + 1, interval) if n - decay >= warmup]
    if not ends:
        raise ValueError("No complete decay fits after warmup")
    return ends


def initialization_settings(cfg):
    options = cfg.get("initialization", {})
    std = options.get("std")
    if std is not None and (not math.isfinite(std) or std <= 0):
        raise ValueError("initialization.std must be finite and positive, or null")
    outer_scale = inner_scale = 1.0
    if options.get("depth_scaling", False):
        for ref, depth in ((options.base_en_layers, cfg.model.en_layers),
                           (options.base_n_layers, cfg.model.n_layers)):
            if ref <= 0 or depth <= 0:
                raise ValueError("Depth scaling requires positive reference and actual depths")
        outer_scale = math.sqrt(options.base_en_layers / cfg.model.en_layers)
        inner_scale = math.sqrt(options.base_n_layers / cfg.model.n_layers)
    return std, outer_scale, inner_scale


def plateau_checkpoint_steps(warmup, decay_start):
    """Round the eleven plateau boundaries to completed optimizer updates."""
    return {
        warmup + ((decay_start - warmup) * t + 5) // 10
        for t in range(11)
    }


@hydra.main(version_base="1.3", config_path="conf", config_name="hnet")
def main(cfg: DictConfig) -> None:

    torch.manual_seed(cfg.seed)

    load_dotenv(Path(get_original_cwd()) / ".env")
    device = torch.device(cfg.device)
    context_len = cfg.model.context_len
    mup_config = cfg.get("mup", {})
    use_mup = mup_config.get("enabled", False)
    attention_numerator = mup_config.get("attention_numerator", 1.0)
    init_std, e_layer_scaling, layer_scaling = initialization_settings(cfg)
    if use_mup and (not math.isfinite(attention_numerator) or attention_numerator <= 0):
        raise ValueError("mup.attention_numerator must be finite and positive")
    start_step = 0
    start_tokens = 0
    resume = None
    continuation = cfg.get("resume_checkpoint")
    if continuation and cfg.get("resume_pre_decay"):
        raise ValueError("Choose only one checkpoint resume mode")
    completed_rows = 0
    saved_scheduler = None
    if continuation:
        resume = torch.load(continuation, map_location="cpu", weights_only=True)
        start_step = resume["step"]
        start_tokens = resume["model_tokens"]
        original = resume["config"]
        if (cfg.optimizer.ablation_interval or original["optimizer"].get("ablation_interval", 0)
                or not 0 < start_step <= cfg.optimizer.steps
                or resume["scheduler"]["last_epoch"] != start_step
                or resume.get("updates", start_step) != start_step):
            raise ValueError("Checkpoint continuation requires an unbranched training schedule")
        if resume["model_config"] != cfg.model:
            raise ValueError("Checkpoint model does not match model configuration")
        for group, keys in {
            "data": ("name", "revision", "train_split", "batch_size", "shuffle_seed",
                     "skip_filtered_prefix", "allow_repeat"),
            "optimizer": ("lr", "beta1", "beta2", "weight_decay", "warmup", "lr_decay", "steps"),
            "mup": ("enabled", "attention_numerator", "base"),
        }.items():
            for key in keys:
                if original.get(group, {}).get(key) != cfg.get(group, {}).get(key):
                    raise ValueError(f"Checkpoint continuation requires matching {group}.{key}")
        if cfg.data.allow_repeat:
            raise ValueError("Checkpoint continuation requires a one-pass training dataset")
        completed_rows = start_step * cfg.data.batch_size
        saved_scheduler = resume["scheduler"]
        print(f"Restoring update {start_step} of {cfg.optimizer.steps} from {continuation}")
    elif cfg.get("resume_pre_decay"):
        # This source job consumed the filtered rows in order. Exclude all
        # branches, including the final decay after the saved checkpoint.
        resume = torch.load(cfg.resume_pre_decay, map_location="cpu", weights_only=True)
        start_step = resume["step"]
        start_tokens = resume["model_tokens"]
        original = resume["config"]
        if cfg.optimizer.ablation_interval or not 0 < start_step < cfg.optimizer.steps:
            raise ValueError("Resume requires one longer, unbranched schedule")
        if resume["scheduler"]["last_epoch"] != start_step or resume["model_config"] != cfg.model:
            raise ValueError("Checkpoint step or model mismatch")
        original_mup = original.get("mup", {})
        if original_mup.get("enabled", False) != use_mup:
            raise ValueError("Resume requires matching parameterization (mup.enabled)")
        if use_mup and original_mup.get("attention_numerator", 1.0) != attention_numerator:
            raise ValueError("Resume requires matching μP attention scaling")
        if use_mup and any(
            original_mup.get("base", {}).get(key) != cfg.mup.base[key]
            for key in ("ed_hidden", "d_hidden")
        ):
            raise ValueError("Resume requires matching muP base widths")
        if any(original["data"][k] != cfg.data[k] for k in ("name", "train_split", "batch_size")):
            raise ValueError("Resume requires the original training split and batch size")
        if any(original["optimizer"][k] != cfg.optimizer[k] for k in ("lr", "beta1", "beta2")):
            raise ValueError("Resume requires matching AdamW settings")
        if cfg.data.skip_filtered_prefix < resume["updates"] * cfg.data.batch_size:
            raise ValueError("Excluded prefix is shorter than the source job at checkpoint")

    train_set = None
    if start_step < cfg.optimizer.steps:
        train_set = load_dataset(
            cfg.data.name, split=cfg.data.train_split, revision=cfg.data.get("revision"), token=os.getenv("HF_TOKEN") or None
        ).filter(lambda seq: 'X' not in seq["seq"])
        skip = cfg.data.get("skip_filtered_prefix", 0)
        if resume is not None and not continuation:
            required = (cfg.optimizer.steps - start_step) * cfg.data.batch_size
            if len(train_set) - skip < required:
                raise ValueError(f"Need {required} fresh rows after excluding {skip}")
            print(f"Excluding {skip} filtered rows before shuffle; using {required} of {len(train_set) - skip}")
        if skip:
            train_set = train_set.select(range(skip, len(train_set)))
        train_set = train_set.map(tokenize, batched=True, remove_columns=train_set.column_names, num_proc=cfg.data.num_proc).with_format("torch")
        train_set = train_set.shuffle(seed=cfg.data.shuffle_seed)
        if completed_rows:
            train_set = train_set.select(range(completed_rows, len(train_set)))
            print(f"Skipped {completed_rows} previously consumed rows after shuffle")

    test_set = load_dataset(
        cfg.data.name, split=cfg.data.test_split, revision=cfg.data.get("revision"), token=os.getenv("HF_TOKEN") or None
    ).filter(lambda seq: 'X' not in seq["seq"])
    test_set = test_set.map(tokenize, batched=True, remove_columns=test_set.column_names, num_proc=cfg.data.num_proc).with_format("torch")

    dataloader = None if train_set is None else DataLoader(
        train_set, num_workers=cfg.data.num_workers, batch_size=cfg.data.batch_size, pin_memory=device.type =="cuda"
    )

    test_dataloader = DataLoader(
        test_set, num_workers=cfg.data.num_workers, batch_size=cfg.data.batch_size, pin_memory=device.type =="cuda"
    )

    model = HNet(
        **cfg.model, use_mup=use_mup, mup_attention_numerator=attention_numerator
    ).to(device)
    if use_mup:
        # Match the target's parameter names at any depth. Only vary width
        # between the shape references so vocabulary size stays finite.
        reference = dict(cfg.mup.base)
        reference.update(
            dict_size=cfg.model.dict_size, en_layers=cfg.model.en_layers, n_layers=cfg.model.n_layers
        )
        wider = {
            **reference,
            "ed_hidden": 2 * reference["ed_hidden"],
            "d_hidden": 2 * reference["d_hidden"],
        }
        with torch.device("meta"):
            base_reference = HNet(**reference)
            wider_reference = HNet(**wider)
        # Default PyTorch init needs MuReadout's usual conversion; explicit
        # μP-aware initialization below already sets the correct readout scale.
        set_base_shapes(model=model, base=base_reference, delta=wider_reference,
                        rescale_params=init_std is None)

    if init_std is not None or e_layer_scaling != 1.0 or layer_scaling != 1.0:
        model.initialize(init_std, e_layer_scaling, layer_scaling)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    base_model = model
    activation_checkpointing = cfg.compilation.get("activation_checkpointing", False)
    if activation_checkpointing:
        for stack in (model.encoder_sequence_model, model.transformer, model.decoder_sequence_model):
            stack.activation_checkpointing = True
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
        {"params": decay_params, "weight_decay": cfg.optimizer.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    adamw = MuAdamW if use_mup else torch.optim.AdamW
    optimizer = adamw(optim_groups, lr=cfg.optimizer.lr, betas=(cfg.optimizer.beta1, cfg.optimizer.beta2))


    if resume is not None:
        base_model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        if resume.get("cpu_rng") is not None:
            torch.set_rng_state(resume["cpu_rng"])
        if device.type == "cuda" and resume.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(resume["cuda_rng"], device)
        del resume

    # Track the live parameter groups even when both stages share a schedule.
    groups = {id(param): group for group in optimizer.param_groups for param in group["params"]}
    outer_group = groups[id(base_model.encoder_sequence_model.norm.weight)]
    inner_group = groups[id(base_model.transformer.norm.weight)]

    ce_loss = nn.CrossEntropyLoss(ignore_index=TOKENIZER["<pad>"])
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    limit = cfg.optimizer.steps
    if limit < 1 or (start_step < limit and not dataloader):
        raise ValueError("Training requires a positive update count and a nonempty dataset")
    warmup = int(cfg.optimizer.warmup * limit)
    decay = int(cfg.optimizer.lr_decay * limit)
    if min(cfg.optimizer.warmup, cfg.optimizer.lr_decay) < 0 or cfg.optimizer.warmup + cfg.optimizer.lr_decay > 1:
        raise ValueError("Warmup and decay fractions must be nonnegative and sum to at most one")

    interval = cfg.optimizer.get("ablation_interval", 0)
    save_plateau = cfg.optimizer.get("plateau_checkpoints", False)
    if save_plateau and (interval or not 0 < warmup < limit - decay < limit):
        raise ValueError("Plateau checkpoints require warmup, a plateau and decay on one training path")
    save_steps = plateau_checkpoint_steps(warmup, limit - decay) if save_plateau else set()
    allow_repeat = cfg.data.get("allow_repeat", True)
    if train_set is not None and not allow_repeat and (limit - start_step) * cfg.data.batch_size > len(train_set):
        raise ValueError("Training budget exceeds the available full batches; refusing to reuse rows")
    endpoints = ablation_endpoints(limit, warmup, decay, interval) if interval else []
    if endpoints:
        required = (limit + (len(endpoints) - 1) * decay) * cfg.data.batch_size
        if len(train_set) < required:
            raise ValueError(f"Need {required} distinct training rows, found {len(train_set)}")
        print(f"Using {required} of {len(train_set)} filtered training rows without wrapping")
    endpoint = endpoints[0] if interval else limit

    def lambda_scheduler(step):
        if step >= endpoint:
            return 0.0
        if step < warmup:
            return (step + 1) / warmup
        if step < endpoint - decay:
            return 1.0
        return 1.0 - math.sqrt((step - (endpoint - decay)) / decay)

    # Rebuild the schedule for the new horizon. LambdaLR advances once in
    # its constructor, so the first resumed step uses lambda(start_step).
    scheduler = LambdaLR(optimizer, lr_lambda=lambda_scheduler, last_epoch=start_step - 1)
    if saved_scheduler is not None:
        scheduler.load_state_dict(saved_scheduler)
    if start_step:
        print(f"Resumed step {start_step} at LR {outer_group['lr']}; decay after {limit - decay}")

    report_compute = cfg.profiling.get("log_model_flops", False)
    estimate = ModelFlops(base_model, cfg.model) if cfg.profiling.enabled or report_compute else None
    peak = peak_tflops(device, cfg.profiling.peak_tflops) if estimate else None
    checkpoint = artifact_path(cfg.checkpoint_path, "model.pt")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    def state(step):
        return {
            "model": base_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "model_config": OmegaConf.to_container(cfg.model, resolve=True),
            "config": OmegaConf.to_container(cfg, resolve=True),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }

    log_training = cfg.trackio.get("log_training", True)
    tracking_started = False

    def start_tracking():
        nonlocal tracking_started
        if tracking_started:
            return
        trackio.init(
            project=cfg.trackio.project,
            name=cfg.trackio.run_name,
            server_url=os.getenv("TRACKIO_SERVER_URL") or None,
            config={
                **OmegaConf.to_container(cfg, resolve=True),
                "peak_tflops": peak,
                "ema_backend": ema_backend(device),
                "sequence_attention_backend": "metal_flash_attn" if device.type == "mps" else "flash_attn",
                "total_params": total_params,
                "trainable_params": trainable_params,
                "initialization_outer_scale": e_layer_scaling,
                "initialization_inner_scale": layer_scaling,
            },
        )
        tracking_started = True

    def evaluate(log_step, extra):
        model.eval()
        with torch.inference_mode():
            total_loss = 0.0
            total_tokens = 0

            eval_batches = test_dataloader
            if cfg.optimizer.test_steps is not None:
                eval_batches = islice(test_dataloader, cfg.optimizer.test_steps)
            for batch in eval_batches:
                ids = batch["input_ids"]
                targets = torch.zeros_like(ids)
                targets[:,:-1] = ids[:,1:]
                input_ids = ids.view(-1, context_len).to(device)
                targets = targets.view(-1, context_len).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits, p, b = model(input_ids)
                    cross_entropy = nn.functional.cross_entropy(
                        logits.transpose(1, 2), targets, ignore_index=ce_loss.ignore_index, reduction="sum"
                    )
                cross_entropy_value = cross_entropy.item()

                total_loss += cross_entropy_value
                total_tokens += (targets != 0).sum().item()

            val_ce = total_loss / total_tokens
        model.train()
        if cfg.optimizer.test_steps is None:
            extra = {**extra, "val/examples": len(test_set), "val/target_tokens": total_tokens}
        start_tracking()
        trackio.log({
            "test/cross_entropy": val_ce,
            "val/cross_entropy": val_ce,
            "val/bits_per_base": val_ce / math.log(2),
            **extra,
        }, step=log_step)
        print(f"Evaluation at update {log_step}: CE={val_ce:.7f} {extra}")

    if log_training:
        start_tracking()
    try:
        events = []
        lengths = []
        vram = []

        def save_trace(prof):
            trace_path = artifact_path(cfg.trace_path, "trace.json")
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            prof.export_chrome_trace(str(trace_path))
            print(f"Saved trace to {trace_path}")

        activities = [ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)
        with maybe_profile(
            activities=activities,
            record_shapes=True,
            profile_memory=True,
            schedule=profile_schedule(limit) if cfg.profiling.enabled else None,
            on_trace_ready=save_trace,
            enabled=cfg.profiling.enabled,
        ) as prof:
            with record_function("training_loop"):
                step = start_step
                updates = start_step
                bases_seen = 0
                model_bases = start_tokens
                snapshot = None
                interval_bases = 0
                interval_flops = 0
                total_model_flops = 0
                interval_start = synchronized_time(device) if log_training else None
                while step < limit:
                    for batch in dataloader:
                        log_step = log_training and (step == start_step or (step + 1) % 10 == 0 or step + 1 == limit or step + 1 in save_steps)
                        metrics = {} if log_step else None
                        bases = batch["input_ids"].numel()
                        interval_bases += bases
                        bases_seen += bases
                        model_bases += bases
                        if device.type == "cuda" and cfg.profiling.enabled:
                            start = torch.cuda.Event(enable_timing=True)
                            end = torch.cuda.Event(enable_timing=True)
                            start.record()
                        with record_function("loading & transforming batch"):
                            ids = batch["input_ids"].to(device, dtype=torch.long, non_blocking=True)
                        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            targets = torch.zeros_like(ids)
                            targets[:, :-1] = ids[:, 1:]

                            input_ids = ids.view(-1, context_len)
                            targets = targets.view(-1, context_len)

                            with record_function("model forward"):
                                logits, p, b = model(input_ids, metrics=metrics)
                            logits = logits.transpose(-2, -1)
                            cross_entropy = ce_loss(logits, targets)
                            routing_loss = ratio_loss(p, b, cfg.loss.compression_ratio)
                            weighted_ratio_loss = cfg.loss.ratio_loss_coefficient * routing_loss
                            batch_loss = cross_entropy + weighted_ratio_loss
                        with record_function("backward"):
                            batch_loss.backward()
                        with record_function("optimizing"):
                            if log_step:
                                router_norm = gradient_norm(base_model.encoder)
                                inner_norm = gradient_norm(base_model.transformer)
                                outer_lr, inner_lr = outer_group["lr"], inner_group["lr"]
                            global_norm = clip_grad_norm_(model.parameters(), max_norm=1.0)
                            optimizer.step()
                            scheduler.step()
                            optimizer.zero_grad()
                        step += 1
                        updates += 1
                        if device.type == "cuda" and cfg.profiling.enabled:
                            end.record()
                            events.append((start, end))
                            lengths.append(float(input_ids.shape[0]*input_ids.shape[1]))
                            vram.append(torch.cuda.max_memory_allocated())
                        if estimate:
                            interval_flops += estimate(b)
                        if prof is not None:
                            prof.step()
                        if log_step:
                            elapsed = synchronized_time(device) - interval_start
                            performance = {}
                            if estimate:
                                logged_flops = interval_flops.item()
                                performance = utilization(logged_flops, elapsed, peak)
                                total_model_flops += logged_flops
                                if report_compute:
                                    performance["train/cumulative_model_flops"] = total_model_flops
                                    performance["train/input_tokens"] = model_bases
                                interval_flops = 0
                            trackio.log({
                                **performance,
                                "train/loss": batch_loss.item(),
                                "train/cross_entropy": cross_entropy.item(),
                                "train/ratio_loss": routing_loss.item(),
                                "train/weighted_ratio_loss": weighted_ratio_loss.item(),
                                "train/lr": outer_lr,
                                **routing_metrics(p, b),
                                "grad/global_norm": global_norm.item(),
                                "grad/router_norm": router_norm.item(),
                                "grad/inner_norm": inner_norm.item(),
                                **{key: value.item() for key, value in metrics.items()},
                                "activation/logit_rms": logits.detach().float().square().mean().sqrt().item(),
                                "optim/lr_outer": outer_lr,
                                "optim/lr_inner": inner_lr,
                                "performance/bases_per_second": interval_bases / elapsed,
                                **({"ablation/model_step": step, "ablation/model_tokens": model_bases,
                                    "ablation/job_tokens": bases_seen, "ablation/endpoint": endpoint,
                                    "ablation/in_decay": int(step > endpoint - decay)} if interval else {}),
                            }, step=updates)
                            interval_bases = 0
                            interval_start = perf_counter()
                        if step in save_steps:
                            path = checkpoint.with_name(f"model-step-{step:05d}.pt")
                            torch.save({**state(step), "model_tokens": model_bases,
                                        "job_tokens": bases_seen, "updates": updates}, path)
                            print(f"Saved checkpoint to {path}")
                            if log_training:
                                interval_start = perf_counter()
                        if interval and step == endpoint - decay:
                            # Serialize before the branch mutates parameters or Adam moments.
                            snapshot = BytesIO()
                            torch.save({
                                **state(step), "model_tokens": model_bases, "job_tokens": bases_seen,
                                "updates": updates, "endpoint": endpoint,
                            }, snapshot)
                            path = checkpoint.with_name(f"pre-decay-{step}.pt")
                            path.write_bytes(snapshot.getvalue())
                            print(f"Saved {path} at update {updates}")
                            interval_start = synchronized_time(device) if log_training else None
                        if interval and step == endpoint:
                            path = checkpoint if step == limit else checkpoint.with_name(f"model-{step}.pt")
                            torch.save({**state(step), "model_tokens": model_bases,
                                        "job_tokens": bases_seen, "updates": updates}, path)
                            evaluate(updates, {"ablation/budget_steps": step,
                                               "ablation/budget_tokens": model_bases})
                            if step < limit:
                                # Rewind training state but keep the one-pass data iterator advancing.
                                snapshot.seek(0)
                                saved = torch.load(snapshot, weights_only=True)
                                base_model.load_state_dict(saved["model"])
                                optimizer.load_state_dict(saved["optimizer"])
                                scheduler.load_state_dict(saved["scheduler"])
                                torch.set_rng_state(saved["cpu_rng"])
                                if device.type == "cuda":
                                    torch.cuda.set_rng_state(saved["cuda_rng"], device)
                                step = saved["step"]
                                model_bases = saved["model_tokens"]
                                endpoint += interval
                                # AdamW.load_state_dict replaces the parameter-group dictionaries.
                                groups = {id(p): g for g in optimizer.param_groups for p in g["params"]}
                                outer_group = groups[id(base_model.encoder_sequence_model.norm.weight)]
                                inner_group = groups[id(base_model.transformer.norm.weight)]
                                del saved
                                snapshot = None
                                interval_start = synchronized_time(device) if log_training else None
                        if step == limit:
                            break
                    if (interval or start_step or not allow_repeat) and step < limit:
                        raise RuntimeError("Training data exhausted; refusing to reuse rows")

        if not interval and start_step < limit:
            torch.save({**state(step), "model_tokens": model_bases, "job_tokens": bases_seen}, checkpoint)
            print(f"Saved checkpoint to {checkpoint}")

        if events:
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
            if log_training:
                trackio.log({
                    "train/tokens_per_second": tokens_per_second,
                    "train/peak_vram_mb": peak_vram_mb,
                }, step=updates)

        if not interval:
            evaluate(step, {})

    finally:
        if tracking_started:
            trackio.finish()

    print(f"Total: {total_params:,} | Trainable: {trainable_params:,}")


if __name__ == "__main__":
    main()
