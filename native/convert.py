"""Convert HNet PyTorch state dictionaries and native safetensors offline."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def convert(source: Path, dest: Path):
    if dest.exists():
        raise FileExistsError(dest)
    if source.suffix == ".safetensors" and dest.suffix == ".pt":
        torch.save(load_file(source), dest)
    elif source.suffix == ".pt" and dest.suffix == ".safetensors":
        data = torch.load(source, map_location="cpu", weights_only=True)
        weights = data.get("model", data)
        state = {
            k.removeprefix("_orig_mod."): v.detach().contiguous()
            for k, v in weights.items()
        }
        if len(state) != len(weights):
            raise ValueError("Duplicate names after removing torch.compile prefix")
        save_file(state, dest)
    else:
        raise ValueError("Expected .pt to .safetensors or .safetensors to .pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    options = parser.parse_args()
    convert(options.source, options.dest)
