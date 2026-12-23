"""Log final checkpoints, training histories and exact ARC scores to Trackio."""

import argparse
import json
import math
import struct
from pathlib import Path
import trackio
import numpy as np
from dotenv import load_dotenv
from data import score, grid, pair, tasks

PROJECT = "arc-agi-hnet"
REVISION = "399030444e0ab0cc8b4e199870fb20b863846f34"


def report(folder, root, job, mixed=False, job_log=None):
    if job_log:
        assert mixed
        lines = job_log.read_text().splitlines()
        assert "train.bin: OK" in lines
        events = [json.loads(line) for line in lines if line.startswith('{"step":')]
        metrics = json.loads(lines[-1])
        assert metrics["eval/tasks"] == 400 and metrics["eval/grids"] == 419
        metrics["train/peak_gpu_mib"] = int(
            lines[lines.index("Final ARC evaluation") - 1]
        )
        assert sum(e["train/targets"] for e in events) == 524288000
    else:
        score(root, folder / "predictions.txt", raw=mixed)
        metrics = json.loads((folder / "predictions.metrics").read_text())
        events = [
            json.loads(line)
            for line in (folder / "metrics.jsonl").read_text().splitlines()
        ]
    config = {}
    for line in (folder / "run.cfg").read_text().splitlines():
        key, val = line.lstrip("#").split("=", 1)
        try:
            config[key] = json.loads(val)
        except ValueError:
            config[key] = val
    ctx = config.get("context_len", 512)
    truncated = no_full_demo = 0
    for _, task in tasks(root, "evaluation"):
        lengths = [len(pair(p, 0, mixed)) for p in task["train"]]
        for test in task["test"]:
            query = 2 + len(grid(test["input"], 0, mixed))
            truncated += 1 + sum(lengths) + query > ctx
            no_full_demo += lengths[-1] + query > ctx
    metrics.update(
        {"eval/truncated_prompts": truncated, "eval/no_complete_demo": no_full_demo}
    )
    assert config["arch"] == folder.name and events[-1]["step"] == config["steps"]
    assert events[-1]["train/input_tokens"] == (524288000 if mixed else 98304000)
    if job_log:
        # Fixed 256-byte H-Net base architecture, as measured in the baseline.
        assert config["arch"] == "hnet" and config["vocab"] == 256
        params, active = 2045504, 2012480
    else:
        with (folder / "model.safetensors").open("rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        params = sum(math.prod(t["shape"]) for t in header.values())
        inactive = {
            "transformer.embedding.weight",
            "transformer.lm_head.weight",
            "encoder_sequence_model.lm_head.weight",
            "decoder_sequence_model.embedding.weight",
        }
        active = sum(
            math.prod(t["shape"]) for k, t in header.items() if k not in inactive
        )
    if folder.name == "transformer":
        config["ratio_weight"] = 0
        config.pop("ratio", None)
    for split in ("training", "evaluation"):
        sizes = []
        for _, task in tasks(root, split):
            demos = 1 + sum(len(pair(p, 0, mixed)) for p in task["train"])
            sizes.extend(demos + len(pair(test, 0, mixed)) for test in task["test"])
        config[split + "_median_problem_bytes"] = float(np.median(sizes))
        config[split + "_mean_problem_bytes"] = float(np.mean(sizes))
        for limit in (512, 1024, 2048, 4096):
            config[f"{split}_fraction_fit_{limit}"] = float(
                np.mean(np.array(sizes) <= limit)
            )
    config.update(
        dataset="fchollet/ARC-AGI",
        revision=REVISION,
        train_split="training",
        eval_split="evaluation",
        train_tasks=400,
        context=ctx,
        window=config.get("window_size", 256),
        gpu="a10g-small",
        job=job,
        params=params,
        active_params=active,
        augmentation="D4, shuffle pairs and permute nonzero colors",
        augmentation_seed=42,
        encoding="two cells per byte",
        guesses="greedy, rotations 0/90/180",
        architecture="4x64 / 8x128 / 4x64" if folder.name == "hnet" else "10x128",
    )
    if mixed:
        assert config["ratio_weight"] == config["shuffle"] == 0
        assert config["batch"] == 32 and ctx == 4096
        assert all(e["train/loss"] == e["train/cross_entropy"] for e in events)
        config.update(
            dataset="ARC-AGI-1 + Go + Boxoban + Othello + Tetris",
            encoding="one byte per cell",
            objective="next-byte CE",
            go_source="quintic/go9x9 final-9x9-v1 host-0-00000 train",
            boxoban_source="unfiltered/train/000-009",
            stream_sha256="2212d933e1eb8751ebce8d7d88f3af8242a38374b2297327aac8b106c019f2e6",
        )
        for source in ("arc", "go", "sokoban", "othello", "tetris"):
            fraction = 0.5 if source == "arc" else 0.125
            config[source + "_fraction"] = fraction
            metrics["data/" + source + "_bytes"] = int(
                events[-1]["train/input_tokens"] * fraction
            )
    peak = folder / "peak_mib"
    if not job_log and peak.exists():
        metrics["train/peak_gpu_mib"] = int(peak.read_text())
    metrics["model/context_len"] = ctx
    metrics["model/window_size"] = config["window"]
    events[-1].update(metrics)
    events[-1].update({"model/parameters": params, "model/active_parameters": active})
    trackio.init(
        project=PROJECT,
        name=("mixed-raw-" if mixed else "") + f"{folder.name}-{ctx}-{job[-8:]}",
        config=config,
        auto_log_gpu=False,
        auto_log_cpu=False,
        capture_console=False,
    )
    for event in events:
        step = event.pop("step")
        if folder.name == "transformer":
            for key in (
                "train/compression",
                "train/ratio_loss",
                "train/graph_fallbacks",
            ):
                event.pop(key, None)
        trackio.log(event, step=step)
    trackio.finish()


if __name__ == "__main__":
    load_dotenv(".env")
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("job")
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--job-log", type=Path)
    args = parser.parse_args()
    report(args.folder, args.data, args.job, args.mixed, args.job_log)
