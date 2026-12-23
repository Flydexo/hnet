"""End-to-end tests for data, checkpoints, exports, scoring and generation."""

import json
from pathlib import Path
import subprocess
import tempfile
import shutil
import os

from safetensors.torch import load_file
import torch

BINARY = os.getenv("HNET_BINARY", "native/build/hnet")


def run(mode, *, fail=False, **kwargs):
    proc = subprocess.run(
        [
            BINARY,
            mode,
            "device=cpu",
            "threads=1",
            "context_len=512",
            "window_size=256",
            *(f"{k}={v}" for k, v in kwargs.items()),
        ],
        text=True,
        capture_output=True,
    )
    if fail:
        assert proc.returncode == 1, proc
        return proc.stderr
    assert proc.returncode == 0, proc.stderr
    return [json.loads(line) for line in proc.stdout.splitlines()]


def test(root):
    raw = root / "train"
    raw.write_bytes(bytes(range(256)) * 6 + b"\x00\xffz")
    val = root / "val"
    val.write_bytes(b"\x00" * 514)
    manifest = root / "files"
    manifest.write_text(f"{raw}\n{val}\n")
    full, split = root / "full", root / "split"
    opts = dict(
        train=raw,
        val=val,
        batch=3,
        micro=2,
        lr=0.001,
        steps=5,
        warmup=0.4,
        decay=0.4,
        log_every=1,
        verify=1,
    )
    events = run("train", out=full, **opts)
    assert [r["train/lr"] for r in events[:-1]] == [
        0.0005,
        0.001,
        0.001,
        0.001,
        0.000292893218813,
    ]
    assert events[-1]["eval/targets"] == 513
    expected = (full / "model.safetensors").read_bytes()
    shutil.rmtree(full)
    run("train", out=split, until=2, **opts)
    (split / "model.safetensors").unlink()
    resume = split / "last.pt"
    assert "matching" in run(
        "train", fail=True, out=split, resume=resume, **{**opts, "weight_decay": 0.1}
    )
    run("train", out=split, resume=resume, **opts)
    assert expected == (split / "model.safetensors").read_bytes()
    model = root / "model.safetensors"
    model.write_bytes(expected)
    run("export", init=resume, output=root / "saved.safetensors")
    assert model.read_bytes() == (root / "saved.safetensors").read_bytes()
    shutil.rmtree(split)
    (root / "saved.safetensors").unlink()
    (metrics,) = run(
        "eval", init=model, val="@" + str(manifest), out=root / "eval", batch=4
    )
    assert metrics["eval/targets"] == len(raw.read_bytes()) + len(val.read_bytes()) - 2
    run(
        "generate",
        init=model,
        prompt="hi",
        new=6,
        temperature=0,
        output=root / "sample",
    )
    assert (root / "sample").read_bytes().startswith(b"hi") and (
        root / "sample"
    ).stat().st_size == 8
    prompt = root / "prompt"
    prompt.write_bytes(b"\x00" * 7)
    run("predict", init=model, input=prompt, output=root / "logits.safetensors")
    prediction = load_file(root / "logits.safetensors")
    assert prediction["logits"].shape == (1, 7, 256)
    assert prediction["boundaries"].sum() == 1
    run("generate", init=model, input=prompt, output=root / "raw", temperature=0, new=3)
    output = (root / "raw").read_bytes()
    assert output[:7] == prompt.read_bytes()
    assert output[7] == prediction["logits"][0, -1].argmax().item()
    assert "Not enough rows" in run(
        "train", fail=True, out=root / "bad", repeat=0, **opts
    )
    records = root / "records"
    subprocess.run(
        [BINARY, "prepare", "context_len=512", f"input={raw}", f"output={records}"],
        check=True,
    )
    (packed,) = run(
        "eval", init=model, val=records, out=root / "packed", prepared=1, verify=1
    )
    (direct,) = run("eval", init=model, val=raw, out=root / "direct")
    assert packed["eval/cross_entropy"] == direct["eval/cross_entropy"]
    assert packed["eval/targets"] == len(raw.read_bytes()) - 1
    # Compare one update with and without microbatching, including padded rows.
    for micro in [1, 4]:
        run("train", train=raw, batch=4, micro=micro, steps=1, out=root / f"m{micro}")
        (root / f"m{micro}" / "last.pt").unlink()

    def flat(micro):
        return torch.cat(
            [
                x.flatten()
                for x in load_file(root / f"m{micro}/model.safetensors").values()
            ]
        )

    assert (flat(1) - flat(4)).norm() < 0.01
    broken = root / "broken.safetensors"
    broken.write_bytes(model.read_bytes()[:-1])
    run("eval", init=broken, val=val, out=root / "invalid", fail=True)
    print("workflow OK")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        test(Path(folder))
