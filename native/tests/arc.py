"""Validate the byte codec and the standalone native Transformer against PyTorch."""

from pathlib import Path
import tempfile
import subprocess
import sys
import torch
from mup import set_base_shapes
from safetensors.torch import load_file
from parity import install_adapter
from hnet.transformer import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arc"))
from data import grid, decode  # noqa: E402


def test():
    for h, w in ((1, 1), (3, 7), (30, 30), (1, 30)):
        cells = [[i * j % 10 for i in range(w)] for j in range(h)]
        for t in range(3):
            assert decode(list(grid(cells, t)), t) == cells
    install_adapter()
    torch.set_num_threads(2)
    ref = Transformer(256, 128, 10, 8, 4096, window_size=4096, use_mup=True)
    set_base_shapes(ref, None, rescale_params=False)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        prompt = bytes(range(256)) * 16
        (path / "input").write_bytes(prompt)
        cmd = [
            "native/build/hnet",
            "export",
            "arch=transformer",
            "device=cpu",
            f"output={path}/weights.safetensors",
        ]
        subprocess.run(cmd, check=True)
        subprocess.run(
            [
                cmd[0],
                "predict",
                *cmd[2:4],
                f"init={path}/weights.safetensors",
                f"input={path}/input",
                f"output={path}/pred.safetensors",
            ],
            check=True,
        )
        ref.load_state_dict(load_file(path / "weights.safetensors"))
        with torch.no_grad():
            y = ref(torch.tensor([list(prompt)]))
        pred = load_file(path / "pred.safetensors")["logits"]
        torch.testing.assert_close(y, pred, atol=2e-5, rtol=1e-5)
        print("Transformer max logit error", float((y - pred).abs().max()))


def test_scoring(tmp_path):
    from unittest.mock import patch
    import data

    sample = {"test": [{"output": [[1]]}, {"output": [[2]]}]}
    rows = []
    for i in range(400):
        for value in (1, 2):
            for attempt in range(3):
                correct = value == 1 or i == 0 or (i == 1 and attempt == 2)
                rows.append("110 110 " + str(100 + value if correct else 100))
    predictions = tmp_path / "predictions.txt"
    predictions.write_text("\n".join(rows))
    with patch.object(
        data, "tasks", return_value=[(str(i), sample) for i in range(400)]
    ):
        data.score(tmp_path, predictions)
    metrics = data.json.loads((tmp_path / "predictions.metrics").read_text())
    assert metrics["eval/accuracy"] == 1 / 400
    assert metrics["eval/accuracy_at_3"] == 2 / 400
    assert metrics["eval/grid_accuracy"] == 401 / 800


if __name__ == "__main__":
    test()
    with tempfile.TemporaryDirectory() as tmp:
        test_scoring(Path(tmp))
