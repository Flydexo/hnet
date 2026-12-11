#!/usr/bin/env bash
set -euo pipefail

if [[ $(uname -s) != Linux ]] || ! command -v nvcc >/dev/null; then
    printf 'FlashSigmoid requires Linux and an NVIDIA CUDA toolkit with nvcc on PATH.\n' >&2
    exit 1
fi

build_dir=$(mktemp -d)
trap 'rm -rf -- "$build_dir"' EXIT
revision=76a8d3ad9ac8c074de92cbe3791768924e7ebd86
git -C "$build_dir" init --quiet
git -C "$build_dir" fetch --quiet --depth 1 \
    https://github.com/apple-aiml-research/ml-sigmoid-attention.git "$revision"
git -C "$build_dir" checkout --quiet --detach FETCH_HEAD
git -C "$build_dir" submodule update --init --depth 1 flash_sigmoid/csrc/cutlass

uv pip install wheel ninja einops psutil
# PyTorch 2.15 requires C++20. Use setuptools' normal wheel builder to compile locally.
sed -i -e 's/-std=c++17/-std=c++20/g' \
    -e 's/"bdist_wheel": CachedWheelsCommand, //g' \
    -e '/^[[:space:]]*"bdist_wheel": CachedWheelsCommand,$/d' \
    "$build_dir/flash_sigmoid/setup.py"
uv pip install --no-build-isolation --no-deps "$build_dir/flash_sigmoid"
