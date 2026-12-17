#!/usr/bin/env bash
set -euo pipefail

if [[ $(uname -s) != Linux ]] || ! command -v nvcc >/dev/null; then
    printf 'FlashAttention-2 requires Linux and an NVIDIA CUDA toolkit with nvcc on PATH.\n' >&2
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
        "$python" -c 'from flash_attn import flash_attn_qkvpacked_func, flash_attn_varlen_qkvpacked_func'
}

# FlashAttention needs einops even when importing a prebuilt wheel.
uv pip install --python "$python" einops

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
    for wheel in "$cache_dir"/flash_attn-*.whl; do
        [[ -f "$wheel" ]] || continue
        if install_wheel "$wheel"; then
            printf 'FlashAttention-2 wheel cache hit: %s\n' "$wheel"
            exit 0
        fi
        printf 'Could not use cached FlashAttention-2 wheel: %s\n' "$wheel" >&2
    done
fi

printf 'Building FlashAttention-2 from source.\n'
# The pinned PyPI source bundle includes CUTLASS and needs no GPU for compilation.
archive="$build_dir/flash_attn.tar.gz"
curl -fsSL --retry 3 'https://files.pythonhosted.org/packages/3b/b2/8d76c41ad7974ee264754709c22963447f7f8134613fd9ce80984ed0dab7/flash_attn-2.8.3.tar.gz' -o "$archive"
echo "1e71dd64a9e0280e0447b8a0c2541bad4bf6ac65bdeaa2f90e51a9e57de0370d  $archive" | sha256sum -c -
mkdir "$build_dir/src"
tar -xzf "$archive" --strip-components=1 -C "$build_dir/src"
uv pip install --python "$python" setuptools wheel ninja packaging psutil
# PyTorch 2.15 requires C++20. Build against the locked torch, including its ABI.
sed -i 's/-std=c++17/-std=c++20/g' "$build_dir/src/setup.py"
FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS="80;90" NVCC_THREADS=1 \
    uv build --wheel --python "$python" --no-build-isolation \
    --out-dir "$build_dir/wheels" "$build_dir/src"
wheel=("$build_dir"/wheels/flash_attn-*.whl)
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
        printf 'Cached FlashAttention-2 wheel: %s\n' "$cached_wheel"
    else
        printf 'Could not publish the FlashAttention-2 wheel to %s.\n' "$cache_dir" >&2
        if [[ "${HNET_REQUIRE_WHEEL_CACHE:-0}" == 1 ]]; then
            exit 1
        fi
    fi
fi
