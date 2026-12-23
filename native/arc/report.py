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


def report(folder, root, job):
    score(root, folder / "predictions.txt")
    metrics = json.loads((folder / "predictions.metrics").read_text())
    truncated = no_full_demo = 0
    for _, task in tasks(root, "evaluation"):
        lengths = [len(pair(p, 0)) for p in task["train"]]
        for test in task["test"]:
            query = 2 + len(grid(test["input"], 0))
            truncated += 1 + sum(lengths) + query > 512
            no_full_demo += lengths[-1] + query > 512
    metrics.update(
        {"eval/truncated_prompts": truncated, "eval/no_complete_demo": no_full_demo}
    )
    events = [
        json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()
    ]
    config = {}
    for line in (folder / "run.cfg").read_text().splitlines():
        key, val = line.lstrip("#").split("=", 1)
        try:
            config[key] = json.loads(val)
        except ValueError:
            config[key] = val
    assert config["arch"] == folder.name and events[-1]["step"] == config["steps"]
    assert events[-1]["train/input_tokens"] == 98304000
    with (folder / "model.safetensors").open("rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    params = sum(math.prod(t["shape"]) for t in header.values())
    inactive = {
        "transformer.embedding.weight",
        "transformer.lm_head.weight",
        "encoder_sequence_model.lm_head.weight",
        "decoder_sequence_model.embedding.weight",
    }
    active = sum(math.prod(t["shape"]) for k, t in header.items() if k not in inactive)
    if folder.name == "transformer":
        config["ratio_weight"] = 0
        config.pop("ratio", None)
    for split in ("training", "evaluation"):
        sizes = []
        for _, task in tasks(root, split):
            demos = 1 + sum(len(pair(p, 0)) for p in task["train"])
            sizes.extend(demos + len(pair(test, 0)) for test in task["test"])
        config[split + "_median_problem_bytes"] = float(np.median(sizes))
        config[split + "_mean_problem_bytes"] = float(np.mean(sizes))
        for ctx in (512, 1024, 2048, 4096):
            config[f"{split}_fraction_fit_{ctx}"] = float(
                np.mean(np.array(sizes) <= ctx)
            )
    config.update(
        dataset="fchollet/ARC-AGI",
        revision=REVISION,
        train_split="training",
        eval_split="evaluation",
        train_tasks=400,
        context=512,
        window=256,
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
    events[-1].update(metrics)
    events[-1].update({"model/parameters": params, "model/active_parameters": active})
    trackio.init(
        project=PROJECT,
        name=f"{folder.name}-{job[-8:]}",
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
    args = parser.parse_args()
    report(args.folder, args.data, args.job)
