#!/usr/bin/env bash
# Run from repository root in pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel.
set -euo pipefail
export PYTHONPATH="$PWD/src"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_capability())'
apt-get update -qq
apt-get install -y --no-install-recommends libjson-c-dev pkg-config g++ >/dev/null
python -m pip install -q "cmake>=3.28,<4" ninja safetensors mup
cmake -S native -B native/build -GNinja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(python -c 'import torch;print(torch.utils.cmake_prefix_path)')" \
  -DCMAKE_CUDA_ARCHITECTURES="$(python -c 'import torch;print("%d%d" % torch.cuda.get_device_capability())')" \
  -DTORCH_CUDA_ARCH_LIST="$(python -c 'import torch;print("%d.%d" % torch.cuda.get_device_capability())')"
cmake --build native/build -j2
bin=native/build/hnet
work=$(mktemp -d)
python - "$work" <<'PYDATA'
from pathlib import Path
import random, sys
rng = random.Random(42)
for name, n in (("train", 4194305), ("val", 1048577)):
    (Path(sys.argv[1]) / name).write_bytes(rng.randbytes(n))
PYDATA
"$bin" train context_len=512 window_size=256 train="$work/train" val="$work/val" out="$work/run" steps=30 batch=32 log_every=10 eval_batches=3 lr=0.0003
"$bin" eval context_len=512 window_size=256 init="$work/run/model.safetensors" val="$work/val" out="$work/test" batch=32
"$bin" bench context_len=512 window_size=256 init="$work/run/model.safetensors" out="$work/bench" batch=32
"$bin" bench context_len=512 window_size=256 init="$work/run/model.safetensors" out="$work/large" batch=128
"$bin" train context_len=512 window_size=256 train="$work/train" out="$work/train128" steps=30 batch=128 log_every=10 lr=0.0003
failed=0
python native/tests/parity.py --device cuda --length 257 --cache || failed=1
python native/tests/parity.py --device cuda --bf16 --length 512 || failed=1
for ratio in 0 0.625 0.01; do
    echo "graph=$ratio"
    "$bin" train context_len=512 window_size=256 train="$work/train" out="$work/g$ratio" batch=32 steps=15 graph="$ratio" lr=0.0003 log_every=5
done
python - "$work" <<'PYGRAPH'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
def read(r):
    return [json.loads(line) for line in (p/f"g{r}/metrics.jsonl").read_text().splitlines()]
eager=read(0)
for cap in (0.625,0.01):
    replay=read(cap)
    assert replay[-1]["train/graph_fallbacks"] == (15 if cap==0.01 else 0)
    for i, (a,b) in enumerate(zip(eager,replay)):
        print("graph",cap,"comparison",a["step"],a["train/loss"],b["train/loss"])
        assert abs(a["train/loss"]-b["train/loss"]) < (1e-4 if not i else 0.005)
PYGRAPH
for ratio in 0 0.625; do
    echo "batch=8 graph=$ratio"
    "$bin" train context_len=512 window_size=256 train="$work/train" out="$work/small$ratio" batch=8 steps=30 graph="$ratio" lr=0.0003 log_every=10
done
python native/tests/workflow.py
exit "$failed"
