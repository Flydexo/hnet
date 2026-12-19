#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: scripts/train_hf_job.sh [--dry-run] <namespace>/<bucket> [--] [Hydra overrides ...]
       scripts/train_hf_job.sh [--dry-run] --build-wheel <namespace>/<bucket>

Launch H-Net training on Hugging Face Jobs from the current Git commit.
Pass --build-wheel to populate the bucket's FlashAttention-2 cache on a CPU-only job.
The bucket must exist and be writable. The script uploads the source snapshot
and sets the output paths for the run's checkpoint, profiler trace, and local
Trackio logs under hnet-runs/.
Example: scripts/train_hf_job.sh org/bucket -- optimizer.lr=0.0003 model.n_layers=4

HNET_JOB_FLAVOR        GPU flavor (default: a10g-small)
HNET_JOB_TIMEOUT       Maximum job duration (default: 60m training, 2h wheel build)
HNET_BUILD_JOB_FLAVOR  CPU flavor for --build-wheel (default: cpu-xl)
HNET_BUILD_MAX_JOBS    Parallel compiler processes for --build-wheel (default: 8)
HNET_JOB_NAMESPACE     Optional Hugging Face organization billed for the job
HNET_JOB_SECRETS_FILE  Dotenv file forwarded as encrypted Job secrets (default: .env)
HELP
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
esac
dry_run=false
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=true
    shift
fi
mode=train
if [[ "${1:-}" == --build-wheel ]]; then
    mode=build-wheel
    shift
fi
if [[ ! "${1:-}" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
    usage >&2
    exit 2
fi
bucket=$1
shift
# Keep compatibility with the sweep launcher: bucket NAME -- overrides.
if [[ "$mode" == train && $# -ge 2 && "$1" != *=* && "$2" == -- ]]; then
    shift
fi
if [[ "${1:-}" == -- ]]; then
    shift
fi

cd "$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
revision=$(git rev-parse HEAD)
if ! git diff --quiet "$revision" -- src/hnet/conf src/hnet/*.py scripts pyproject.toml uv.lock; then
    printf 'Warning: local changes are excluded. This job uses committed revision %s.\n' "$revision" >&2
fi
if [[ "$mode" == build-wheel ]]; then
    if [[ $# -ne 0 ]]; then
        usage >&2
        exit 2
    fi
    flavor=${HNET_BUILD_JOB_FLAVOR:-cpu-xl}
    timeout=${HNET_JOB_TIMEOUT:-2h}
else
    flavor=${HNET_JOB_FLAVOR:-a10g-small}
    timeout=${HNET_JOB_TIMEOUT:-60m}
fi
bundle_dir=$(mktemp -d "${TMPDIR:-/tmp}/hnet-job.XXXXXXXX")
trap 'rm -rf -- "$bundle_dir"' EXIT
run_id="$(date -u +%Y%m%dT%H%M%SZ)-${revision:0:8}-${bundle_dir##*.}"
run_path="hnet-runs/$run_id"
bucket_uri="hf://buckets/$bucket"

name=$run_id
if [[ "$mode" == train ]]; then
    for override in "$@"; do
        case "$override" in
            trackio.run_name=*|++trackio.run_name=*)
                name=${override#*=}
                case "$name" in
                    \"*\") name=${name:1:${#name}-2} ;;
                    \'*\') name=${name:1:${#name}-2} ;;
                esac
                ;;
        esac
    done
fi

job_options=(
    --flavor "$flavor" --timeout "$timeout" --detach
    --label "revision=$revision" --label "mode=$mode"
    --volume "$bucket_uri:/hnet-bucket"
)
# Older HF clients expose --namespace but no --name.
if hf jobs run --help | grep -Eq -- '(^|[[:space:]])--name[[:space:]]'; then
    job_options+=(--name "$name")
else
    job_options+=(--label "name=$name")
fi
if [[ -n "${HNET_JOB_NAMESPACE:-}" ]]; then
    job_options+=(--namespace "$HNET_JOB_NAMESPACE")
fi
if [[ "$mode" == build-wheel ]]; then
    job_options+=(--env "MAX_JOBS=${HNET_BUILD_MAX_JOBS:-8}")
else
    secrets_file=${HNET_JOB_SECRETS_FILE:-.env}
    if [[ -r "$secrets_file" ]]; then
        # Publishing runs on this machine. Keep its credentials off the GPU.
        grep -Ev '^[[:space:]]*(export[[:space:]]+)?TRACKIO_(SERVER_URL|WRITE_TOKEN)[[:space:]]*=' \
            "$secrets_file" > "$bundle_dir/job.env" || [[ $? == 1 ]]
        if grep -q '=' "$bundle_dir/job.env"; then
            job_options+=(--secrets-file "$bundle_dir/job.env")
        fi
    elif [[ -n "${HNET_JOB_SECRETS_FILE:-}" || -e "$secrets_file" ]]; then
        printf 'Cannot read secrets file %s\n' "$secrets_file" >&2
        exit 2
    fi
    if [[ -n "${HF_TOKEN:-}" ]] && ! grep -Eq '^[[:space:]]*(export[[:space:]]+)?HF_TOKEN[[:space:]]*=' "$bundle_dir/job.env" 2>/dev/null; then
        job_options+=(--secrets HF_TOKEN)
    fi
fi

run_command=$(cat <<'REMOTE'
set -euo pipefail
artifact_dir="/hnet-bucket/$1"
run_id=$2
mode=$3
shift 3

cd "$(mktemp -d)"
tar -xzf "$artifact_dir/source.tar.gz"
export PYTHONUNBUFFERED=1
if [[ "$mode" == train ]]; then
    nvidia-smi
fi
apt-get update -qq
apt-get install -y --no-install-recommends build-essential ca-certificates curl git
curl --fail --silent --show-error --location \
    "https://github.com/astral-sh/uv/releases/download/0.13.13/uv-$(uname -m)-unknown-linux-gnu.tar.gz" | \
    tar -xz --strip-components=1 -C /usr/local/bin --wildcards "*/uv"
uv sync --locked --no-dev
cache_root=/hnet-bucket/hnet-cache/flash-attn
if [[ "$mode" == build-wheel ]]; then
    HNET_REQUIRE_WHEEL_CACHE=1 bash scripts/install_flash_attn.sh "$cache_root"
    exit 0
fi
# Trackio writes atomic JSONL fragments locally. Copy only closed files to
# the bucket, which need not support atomic rename or SQLite locks.
unset TRACKIO_SERVER_URL TRACKIO_WRITE_TOKEN TRACKIO_SPACE_ID
export TRACKIO_DIR="$PWD/trackio" TRACKIO_STORAGE_MODE=jsonl
export HNET_TRACKIO_BUCKET="$artifact_dir/trackio"
bash scripts/install_flash_attn.sh "$cache_root"
uv run --no-sync python -c '
import torch
from hnet.ema_kernels import decoder_ema, ema_backend
from hnet.hnet import HNet

device = torch.device("cuda")
if not torch.cuda.is_available():
    raise SystemExit(f"Locked PyTorch requires a working CUDA {torch.version.cuda} driver.")
if not torch.cuda.is_bf16_supported(including_emulation=False) or ema_backend(device) != "triton":
    raise SystemExit("H-Net training requires native BF16 and Triton on this GPU.")
z = torch.ones((130, 33), device=device, dtype=torch.bfloat16)
z[0] = -2
z.requires_grad_()
p = torch.full((130,), 0.5, device=device, requires_grad=True)
cu = torch.tensor([0, 1, 130], device=device, dtype=torch.int32)
h = decoder_ema(z, p, cu)
h.sum().backward()
torch.testing.assert_close(h, z.float())
torch.testing.assert_close(z.grad[0], torch.ones_like(z[0]))
torch.testing.assert_close(p.grad, torch.zeros_like(p))
model = HNet(dict_size=6, context_len=32, ed_hidden=64, en_layers=1, en_heads=4,
             d_hidden=128, n_layers=1, n_heads=8, window_size=16).to(device)
tokens = torch.randint(0, 6, (2, 32), device=device)
with torch.autocast("cuda", dtype=torch.bfloat16):
    logits, _, _ = model(tokens)
loss = logits.float().square().mean()
loss.backward()
if not torch.isfinite(loss) or not torch.isfinite(model.encoder_sequence_model.layers[0].layers[0].mla.qkv.weight.grad).all():
    raise SystemExit("H-Net CUDA smoke test produced nonfinite values.")
print(f"{torch.cuda.get_device_name()} | PyTorch {torch.__version__} | CUDA {torch.version.cuda} | Triton EMA | FlashAttention-2")
'
uv run --no-sync python scripts/train_with_bucket.py "trackio.run_name=$run_id" \
    device=cuda "checkpoint_path=$artifact_dir/model.pt" \
    "++trace_path=$artifact_dir/trace.json" "$@"
REMOTE
)

git archive --format=tar.gz "$revision" -- \
    .python-version README.md pyproject.toml uv.lock scripts/install_flash_attn.sh scripts/train_with_bucket.py \
    src/hnet/__init__.py src/hnet/train_hnet.py src/hnet/mfu.py src/hnet/hnet.py src/hnet/ema_kernels.py \
    src/hnet/transformer.py src/hnet/conf/hnet.yaml src/hnet/conf/training.yaml src/hnet/conf/model \
    > "$bundle_dir/source.tar.gz"

image=docker.io/nvidia/cuda:13.2.0-devel-ubuntu24.04
if "$dry_run"; then
    printf 'Source commit %s\nArtifacts %s/%s\n' "$revision" "$bucket_uri" "$run_path"
    printf ' %q' hf jobs run "${job_options[@]}" -- "$image" bash -c "$run_command" hnet "$run_path" "$run_id" "$mode" "$@"
    printf '\n'
    exit 0
fi

hf buckets cp "$bundle_dir/source.tar.gz" "$bucket_uri/$run_path/source.tar.gz"
if [[ "$mode" == build-wheel ]]; then
    printf 'Wheel cache: %s/hnet-cache/flash-attn\n' "$bucket_uri"
else
    printf 'Artifacts will be available at %s/%s\n' "$bucket_uri" "$run_path"
    printf 'Download command: hf buckets sync %q %q\n' "$bucket_uri/$run_path" "./outputs/$run_id"
fi
hf jobs run "${job_options[@]}" -- "$image" bash -c "$run_command" hnet "$run_path" "$run_id" "$mode" "$@"
if [[ "$mode" == train ]]; then
    publisher=(uv run --locked python -u scripts/publish_trackio.py "$bucket_uri/$run_path/trackio")
    mkdir -p "outputs/$run_id"
    log="outputs/$run_id/publisher.log"
    nohup "${publisher[@]}" --follow > "$log" 2>&1 < /dev/null &
    printf 'Trackio publisher log: %s\nReplay command:' "$log"
    printf ' %q' "${publisher[@]}"
    printf '\n'
fi
