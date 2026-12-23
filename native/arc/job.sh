#!/usr/bin/env bash
# Run from repository root in pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel.
set -euo pipefail
export PYTHONPATH="$PWD/src"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_capability())'
apt-get update -qq
apt-get install -y --no-install-recommends libjson-c-dev pkg-config g++ curl >/dev/null
python -m pip install -q "cmake>=3.28,<4" ninja numpy
cmake -S native -B native/build -GNinja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(python -c 'import torch;print(torch.utils.cmake_prefix_path)')" \
  -DCMAKE_CUDA_ARCHITECTURES="$(python -c 'import torch;print("%d%d" % torch.cuda.get_device_capability())')" \
  -DTORCH_CUDA_ARCH_LIST="$(python -c 'import torch;print("%d.%d" % torch.cuda.get_device_capability())')"
cmake --build native/build -j2
bin=native/build/hnet
if [[ -f /bucket/arc1/train.bin && -f /bucket/arc1/prompts ]]; then
    cp /bucket/arc1/{train.bin,prompts} .
else
    revision=399030444e0ab0cc8b4e199870fb20b863846f34
    curl -fsSL --retry 3 "https://codeload.github.com/fchollet/ARC-AGI/tar.gz/$revision" |
        tar xz --strip-components=1 "ARC-AGI-$revision/data"
    python native/arc/data.py train data train.bin
    python native/arc/data.py prompts data prompts
fi
sha256sum -c <<'HASH'
b1805d258bb032489e29eead1dba358ee49f54d1ef15d6ca8f7e47e890cfdc50  train.bin
310f68762e7c5a66f37cf5df8cb37cbe9eecd3cfafeb4da4ff9023bf869d33a3  prompts
HASH
for arch in hnet transformer; do
    echo "Training $arch"
    "$bin" train arch="$arch" train=train.bin out="$arch" batch=32 steps=6000 lr=0.0015 \
        warmup=0.05 decay=0.2 repeat=0 verify=1 log_every=250 save_every=1000
    mkdir -p "/bucket/$RUN/$arch"
    cp "$arch"/* "/bucket/$RUN/$arch/"
done
for arch in hnet transformer; do
    echo "Predicting $arch"
    "$bin" arc arch="$arch" init="$arch/model.safetensors" input=prompts output=predictions.txt
    wc -l predictions.txt
    cp predictions.txt "/bucket/$RUN/$arch/"
done
