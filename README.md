# H-Net training

From the repository root, install the dependencies with `uv sync` and copy
`.env.example` to `.env`. Set `HF_TOKEN` for Hugging Face authentication and
`TRACKIO_SERVER_URL` to your Trackio write-access URL. If your server uses a
separate write token, set `TRACKIO_WRITE_TOKEN` in the same file. Leave the URL
unset to log locally.

Run H-Net with Hydra overrides as needed.

```sh
uv run python -m hnet.train_hnet model.n_layers=8 trackio.project=hnet trackio.run_name=hnet-baseline
```

Pass `--cfg job` to print the full configuration. Use MPS on Apple Silicon.
For NVIDIA GPUs, install FlashAttention-2 as described below and run
`uv run --no-sync python -m hnet.train_hnet device=cuda`. Sequences must have
equal length divisible by `model.context_len`.

The trainer saves `model.pt` before evaluation in the Hydra run directory.
Set `checkpoint_path` to override it. The file includes model, optimizer and
scheduler states, completed steps and resolved configuration. Enable
`profiling.enabled=true` to write `trace.json` there or set `trace_path`.
Trackio records the attention backend, loss components and routing statistics.

## Hugging Face Jobs

Authenticate with `hf auth login` and use a writable [Hugging Face Storage
Bucket](https://huggingface.co/docs/hub/storage-buckets). Create one with
`hf buckets create YOUR_NAMESPACE/hnet-runs --private` if needed.

```sh
./scripts/train_hf_job.sh --dry-run YOUR_NAMESPACE/hnet-runs
./scripts/train_hf_job.sh YOUR_NAMESPACE/hnet-runs -- \
  optimizer.lr=0.0003 model.n_layers=4 data.batch_size=1 \
  'data.train_split="train[:100]"' trackio.run_name=hnet-a10g-test
```

The launcher packages the current Git commit, installs dependencies from
`uv.lock`, and checks H-Net's CUDA forward and backward passes before training.
It reuses a compatible FlashAttention-2 wheel under `hnet-cache/flash-attn/`
in the same bucket. On a cache miss, it builds the wheel with CUDA 13.2 and
saves it for later jobs. It defaults to `a10g-small` (one NVIDIA
A10G) with a 60-minute timeout to cover the source build and training. Override
these with `HNET_JOB_FLAVOR` and `HNET_JOB_TIMEOUT`. Pass
Hydra overrides after the bucket name or the optional `--` separator.
They take precedence over the launcher's training defaults. The job starts
detached and prints the job ID and the command for downloading its outputs. The bucket stores `model.pt` and any local
Trackio logs. Follow live output with `hf jobs logs --follow JOB_ID`. Set
`HNET_JOB_NAMESPACE` to run under a Hugging Face organization.

Populate the wheel cache before launching a GPU job with
`./scripts/train_hf_job.sh --build-wheel YOUR_NAMESPACE/hnet-runs`. This uses a
CPU-only `cpu-xl` job with eight parallel compiler processes and a two-hour
timeout. Override these with `HNET_BUILD_JOB_FLAVOR`, `HNET_BUILD_MAX_JOBS`,
and `HNET_JOB_TIMEOUT`. Use the same bucket for the GPU run.

On a Linux machine with a matching NVIDIA CUDA toolkit and C++ compiler, run
`uv sync --locked` followed by `scripts/install_flash_attn.sh` to install the
same extension into the local project environment.

The launcher sends the repository's `.env` as encrypted job secrets and uses its
`TRACKIO_SERVER_URL` to send metrics to Trackio. Set `TRACKIO_WRITE_TOKEN` there
if your server requires it. Exported values for `HF_TOKEN`, `TRACKIO_SERVER_URL`,
and `TRACKIO_WRITE_TOKEN` are used when the file leaves those keys unset.
Set `HNET_JOB_SECRETS_FILE` to use a different file. For a Trackio HTTP 403,
check the job log for the Cloudflare Ray ID and match it against the
server's security events to identify where the request was blocked.
See the [Hugging Face Jobs training guide](https://huggingface.co/docs/hub/jobs-training).

## TODO
- [x] profiling/optimizations
    - [x] log flops
    - [x] flashattention2
    - [x] EMA
    - [x] mixed precision
    - [ ] torch.compile max-autotune
    - [ ] fused kernels/graphs
- [x] to fix
  - [x] fix VLA (RoPE, EMA)
- [x] sliding-window attention
- [ ] ablations + scaling laws
- [ ] use scratch for dataset
- [ ] full DNA run
- [ ] arc agi 1 & 2
- [ ] pixel art 
- [ ] svg
- [ ] Muon & other optimizers


# Optimization

Baseline: 
```
Tok/s: 125,145
Peak VRAM: 365.0 MB
```

VLA kernel:
```
Tok/s: 388,585
Peak VRAM: 805 MB
```
