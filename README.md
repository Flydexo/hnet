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
With `profiling.enabled=true`, each throughput interval includes
`performance/model_tflops` and `performance/mfu` (a fraction, so 0.25 means 25%).
The estimate counts forward and backward linear layers and causal attention
using the actual routed lengths and sliding window. It excludes elementwise
operations and EMA. Compilation and trace export can depress measured throughput.
Set `profiling.peak_tflops=125` to specify dense peak throughput for the training
precision. A10G and several other CUDA models are detected automatically. Unknown
devices log TFLOP/s alone until you set a peak.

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
detached and prints the job ID and the command for downloading its outputs. The bucket stores `model.pt` and the run’s
Trackio training and system metrics. Follow live output with `hf jobs logs --follow JOB_ID`. Set
`HNET_JOB_NAMESPACE` to run under a Hugging Face organization.

Populate the wheel cache before launching a GPU job with
`./scripts/train_hf_job.sh --build-wheel YOUR_NAMESPACE/hnet-runs`. This uses a
CPU-only `cpu-xl` job with eight parallel compiler processes and a two-hour
timeout. Override these with `HNET_BUILD_JOB_FLAVOR`, `HNET_BUILD_MAX_JOBS`,
and `HNET_JOB_TIMEOUT`. Use the same bucket for the GPU run.

On a Linux machine with a matching NVIDIA CUDA toolkit and C++ compiler, run
`uv sync --locked` followed by `scripts/install_flash_attn.sh` to install the
same extension into the local project environment.

The launcher reads `.env` or `HNET_JOB_SECRETS_FILE`. File values take precedence
over exported variables. It keeps `TRACKIO_SERVER_URL` and `TRACKIO_WRITE_TOKEN`
on the launch machine and forwards other job secrets, including `HF_TOKEN`.
The GPU writes native Trackio JSONL fragments to
`hnet-runs/RUN/trackio/inbox/` every 15 seconds and flushes on training exit.
An abrupt container kill can lose the last unsynced interval.

To avoid Cloudflare challenges from HF Jobs, a detached publisher runs on the
launch machine when a server URL is configured. It needs `uv`, authenticated
`hf` bucket access, and connectivity to Trackio. It polls every 30 seconds for
up to 24 hours. Check `outputs/RUN/publisher.log`. If the machine went offline,
replay the completed run with the printed command. Replay preserves Trackio log
IDs for deduplication.

```bash
uv run --locked python scripts/publish_trackio.py hf://buckets/ORG/BUCKET/hnet-runs/RUN/trackio
```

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
