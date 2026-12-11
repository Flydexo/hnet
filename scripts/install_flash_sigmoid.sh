#!/usr/bin/env bash
set -euo pipefail

if [[ $(uname -s) != Linux ]] || ! command -v nvcc >/dev/null; then
    printf 'FlashSigmoid requires Linux and an NVIDIA CUDA toolkit with nvcc on PATH.\n' >&2
    exit 1
fi

cache_root=${1:-}
python=$(uv run --no-sync python -c 'import sys; print(sys.executable)')
cache_dir=
staged_wheel=
build_dir=$(mktemp -d)
cleanup() {
    if [[ -n "$staged_wheel" ]]; then
        rm -f -- "$staged_wheel" || true
    fi
    rm -rf -- "$build_dir"
}
trap cleanup EXIT

install_wheel() {
    uv pip install --python "$python" --no-deps --reinstall "$1" &&
        "$python" -c 'from flash_sigmoid import flash_attn_func'
}

if [[ -n "$cache_root" ]]; then
    # Include the upstream revision and build settings via this script's hash.
    python_abi=$("$python" -c '
import os
import platform
import sysconfig
import torch

print(platform.machine(), os.confstr("CS_GNU_LIBC_VERSION"), sysconfig.get_config_var("SOABI"))
print(torch.__version__, torch.version.cuda, torch.compiled_with_cxx11_abi())
')
    nvcc_version=$(nvcc --version)
    cache_key=$({
        sha256sum < "${BASH_SOURCE[0]}"
        printf '%s\n' "$python_abi" "$nvcc_version" "${CXX:-c++}"
        "${CXX:-c++}" --version
    } | sha256sum)
    cache_dir="$cache_root/${cache_key%% *}"
    for wheel in "$cache_dir"/flash_sigmoid-*.whl; do
        [[ -f "$wheel" ]] || continue
        if install_wheel "$wheel"; then
            printf 'FlashSigmoid wheel cache hit: %s\n' "$wheel"
            exit 0
        fi
        printf 'Could not use cached FlashSigmoid wheel: %s\n' "$wheel" >&2
    done
fi

printf 'Building FlashSigmoid from source.\n'
revision=76a8d3ad9ac8c074de92cbe3791768924e7ebd86
git -C "$build_dir" init --quiet
git -C "$build_dir" fetch --quiet --depth 1 \
    https://github.com/apple-aiml-research/ml-sigmoid-attention.git "$revision"
git -C "$build_dir" checkout --quiet --detach FETCH_HEAD
git -C "$build_dir" submodule update --init --depth 1 flash_sigmoid/csrc/cutlass

uv pip install --python "$python" wheel ninja einops psutil
# PyTorch 2.15 requires C++20. Use setuptools' normal wheel builder to compile locally.
sed -i -e 's/-std=c++17/-std=c++20/g' \
    -e 's/"bdist_wheel": CachedWheelsCommand, //g' \
    -e '/^[[:space:]]*"bdist_wheel": CachedWheelsCommand,$/d' \
    "$build_dir/flash_sigmoid/setup.py"
FLASH_ATTENTION_SKIP_CUDA_BUILD=FALSE FLASH_ATTENTION_FORCE_CXX11_ABI=FALSE \
    TORCH_CUDA_ARCH_LIST="8.0;9.0" uv build --wheel --python "$python" --no-build-isolation \
    --out-dir "$build_dir/wheels" "$build_dir/flash_sigmoid"
wheel=("$build_dir"/wheels/flash_sigmoid-*.whl)
install_wheel "${wheel[0]}"

if [[ -n "$cache_dir" ]]; then
    cached_wheel="$cache_dir/${wheel[0]##*/}"
    # Publish only after the staging file is fully written. Concurrent jobs may build
    # the same wheel on a cold cache, but neither reads the other's work in progress.
    if mkdir -p -- "$cache_dir" &&
        staged_wheel=$(mktemp "$cache_dir/.upload.XXXXXXXX") &&
        cp -- "${wheel[0]}" "$staged_wheel" &&
        sync "$staged_wheel" &&
        mv -fT -- "$staged_wheel" "$cached_wheel"; then
        printf 'Cached FlashSigmoid wheel: %s\n' "$cached_wheel"
    else
        printf 'Could not publish the FlashSigmoid wheel to %s.\n' "$cache_dir" >&2
        if [[ "${HNET_REQUIRE_WHEEL_CACHE:-0}" == 1 ]]; then
            exit 1
        fi
    fi
fi
