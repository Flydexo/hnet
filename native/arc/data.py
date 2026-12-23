"""ARC-AGI-1 byte serialization, augmentation and strict task scoring."""

import argparse
import json
import random
from pathlib import Path
import numpy as np


def grid(x, transform, raw=False):
    a = np.rot90(x, transform % 4)
    if transform >= 4:
        a = a[:, ::-1]
    h, w = a.shape
    z = a.ravel()
    if raw:
        return bytes([109 + h, 109 + w]) + z.astype("uint8").tobytes()
    pairs = z[: z.size // 2 * 2].reshape(-1, 2)
    return (
        bytes([109 + h, 109 + w])
        + (pairs[:, 0] * 10 + pairs[:, 1]).astype("uint8").tobytes()
        + (bytes([100 + int(z[-1])]) if z.size % 2 else b"")
    )


def decode(z, rotation, raw=False):
    h, w = z[0] - 109, z[1] - 109
    if raw:
        return np.rot90(np.array(list(z[2:])).reshape(h, w), -rotation).tolist()
    flat = []
    for b in z[2:]:
        flat.extend(divmod(b, 10) if b < 100 else [b - 100])
    return np.rot90(np.array(flat).reshape(h, w), -rotation).tolist()


def pair(p, t, raw=False):
    return b"\x8c" + grid(p["input"], t, raw) + b"\x8d" + grid(p["output"], t, raw)


def tasks(root, split):
    files = sorted((root / split).glob("*.json"))
    assert len(files) == 400
    return [(f.stem, json.loads(f.read_text())) for f in files]


def train(root, dest, size, raw=False):
    rng = random.Random(42)
    variants = [
        [[pair(p, t, raw) for p in task["train"] + task["test"]] for t in range(8)]
        for _, task in tasks(root, "training")
    ]
    with dest.open("wb") as f:
        while f.tell() < size:
            rng.shuffle(variants)
            for task in variants:
                examples = rng.choice(task)
                rng.shuffle(examples)
                colors = list(range(1, 10))
                rng.shuffle(colors)
                c = [0] + colors
                mapping = bytes(
                    [10 * i + j for i in c for j in c]
                    + [100 + i for i in c]
                    + list(range(110, 256))
                )
                if raw:
                    mapping = bytes(c + list(range(10, 256)))
                f.write(b"\x8e" + b"".join(examples).translate(mapping))
        f.truncate(size)


def prompts(root, dest, context=4096, raw=False):
    with dest.open("w") as f:
        for _, task in tasks(root, "evaluation"):
            for test in task["test"]:
                for t in range(3):
                    prompt = b"\x8e" + b"".join(pair(p, t, raw) for p in task["train"])
                    prompt += b"\x8c" + grid(test["input"], t, raw) + b"\x8d"
                    print(*prompt[-context:], file=f)


def score(root, dest, raw=False):
    rows = iter(dest.read_text().splitlines())
    solved = [[], []]
    grids = [0, 0]
    count = shapes = 0
    predictions = {}
    for name, task in tasks(root, "evaluation"):
        ok = [True, True]
        predictions[name] = []
        for test in task["test"]:
            guesses = [
                decode(list(map(int, next(rows).split())), t, raw) for t in range(3)
            ]
            predictions[name].append(guesses)
            target = test["output"]
            count += 1
            shapes += np.shape(target) == np.shape(guesses[0])
            for i, k in enumerate([1, 3]):
                hit = target in guesses[:k]
                grids[i] += hit
                ok[i] &= hit
        for i in range(2):
            if ok[i]:
                solved[i].append(name)
    assert next(rows, None) is None
    dest.with_suffix(".json").write_text(json.dumps(predictions))
    metrics = {
        "eval/accuracy": len(solved[0]) / 400,
        "eval/accuracy_at_3": len(solved[1]) / 400,
        "eval/solved": len(solved[0]),
        "eval/solved_at_3": len(solved[1]),
        "eval/tasks": 400,
        "eval/grids": count,
        "eval/grid_accuracy": grids[0] / count,
        "eval/grid_accuracy_at_3": grids[1] / count,
        "eval/shape_accuracy": shapes / count,
    }
    print(solved, flush=True)
    print(json.dumps(metrics), flush=True)
    dest.with_suffix(".metrics").write_text(json.dumps(metrics))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "prompts", "score"])
    p.add_argument("data", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--raw", action="store_true")
    args = p.parse_args()
    if args.mode == "train":
        train(args.data, args.path, 6000 * 32 * 512 + 1, args.raw)
    elif args.mode == "prompts":
        prompts(args.data, args.path, args.context, args.raw)
    else:
        score(args.data, args.path, args.raw)
