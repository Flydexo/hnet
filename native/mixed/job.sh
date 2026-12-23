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
gzip -dc /bucket/mix-raw-v1/train.gz >train.bin
echo '2212d933e1eb8751ebce8d7d88f3af8242a38374b2297327aac8b106c019f2e6  train.bin' | sha256sum -c -
dest="/bucket/$RUN/hnet"
mkdir -p "$dest"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 >vram &
monitor=$!
"$bin" train arch=hnet train=train.bin out=hnet context_len=4096 window_size=4096 batch=32 micro=32 steps=4000 lr=0.0015 \
  warmup=0.05 decay=0.2 repeat=0 shuffle=0 ratio_weight=0 verify=1 log_every=25 save_every=500
kill "$monitor" || true
awk '($1+0)>m{m=$1}END{print m}' vram | tee hnet/peak_mib
cp hnet/* "$dest/"
echo 'Final ARC evaluation'
revision=399030444e0ab0cc8b4e199870fb20b863846f34
curl -fsSL --retry 3 "https://codeload.github.com/fchollet/ARC-AGI/tar.gz/$revision" |
    tar xz --strip-components=1 "ARC-AGI-$revision/data/evaluation"
python native/arc/data.py prompts data prompts --raw
awk '{print NF,NR,$0}' prompts | sort -n -k1,1 -k2,2 > indexed
cut -d' ' -f3- indexed > sorted
"$bin" arc arch=hnet init=hnet/model.safetensors input=sorted output=raw batch=32 raw=1
paste <(cut -d' ' -f2 indexed) raw | sort -n -k1,1 | cut -f2 > predictions.txt
test "$(wc -l < predictions.txt)" = 1257
cp predictions.txt "$dest/"
python native/arc/data.py score data predictions.txt --raw
