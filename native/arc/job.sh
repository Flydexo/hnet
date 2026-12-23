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
revision=399030444e0ab0cc8b4e199870fb20b863846f34
curl -fsSL --retry 3 "https://codeload.github.com/fchollet/ARC-AGI/tar.gz/$revision" |
    tar xz --strip-components=1 "ARC-AGI-$revision/data"
python native/arc/data.py train data train.bin
python native/arc/data.py prompts data prompts
sha256sum -c <<'HASH'
b1805d258bb032489e29eead1dba358ee49f54d1ef15d6ca8f7e47e890cfdc50  train.bin
78a18f2e42b0e524eb726949ab9d91aaf37a29fde782192f5e850912ae7e4c1f  prompts
HASH
# Bucket by prompt length for decoding, then restore the original task order.
awk '{print NF,NR,$0}' prompts | sort -n -k1,1 -k2,2 > indexed
cut -d' ' -f3- indexed > sorted
for arch in hnet transformer; do
    echo "Training $arch"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > "$arch.vram" &
    monitor=$!
    for micro in 32 16 8; do
        if "$bin" train arch="$arch" train=train.bin out="$arch-$micro" batch=32 micro="$micro" steps=750 lr=0.0015 \
            warmup=0.05 decay=0.2 repeat=0 verify=1 log_every=25 save_every=250 2>error; then
            mv "$arch-$micro" "$arch"
            break
        fi
        cat error
        grep -qi 'out of memory' error || exit 1
    done
    kill "$monitor" || true
    test -s "$arch/model.safetensors"
    awk '($1+0)>m{m=$1}END{print m}' "$arch.vram" | tee "$arch/peak_mib"
    mkdir -p "/bucket/$RUN/$arch"
    cp "$arch"/* "/bucket/$RUN/$arch/"
done
for arch in hnet transformer; do
    echo "Predicting $arch"
    "$bin" arc arch="$arch" init="$arch/model.safetensors" input=sorted output=raw batch=32
    paste <(cut -d' ' -f2 indexed) raw | sort -n -k1,1 | cut -f2 > predictions.txt
    wc -l predictions.txt
    cp predictions.txt "/bucket/$RUN/$arch/"
    python native/arc/data.py score data predictions.txt
done
