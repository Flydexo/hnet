# H-Net for DNA

[![Paper](https://img.shields.io/badge/arXiv-2507.07955-b31b1b)](https://arxiv.org/abs/2507.07955)
[![Checkpoint](https://img.shields.io/badge/Hugging%20Face-Wide--7-ffd21e)](https://huggingface.co/flydexo/hnet-wide7-hg38-1024)
[![PyTorch](https://img.shields.io/badge/PyTorch-H--Net-ee4c2c)](https://pytorch.org/)

An independent, Transformer-based reproduction of H-Net on hg38. A learned router compresses the sequence before the inner transformer, and the decoder returns the representation to base resolution for next-base prediction.

For **raw-byte experiments on one A10G or A100**, see the [native C++/CUDA trainer and inference engine](native/README.md). It targets the base 4/8/4 model with a 4,096-byte context and full causal attention and provides resumable training, Trackio, held-out scoring and PyTorch-compatible weights. The Wide-7 release below has different dimensions.

## Released checkpoint

| Model | Parameters | Context / window | hg38 test CE | Bits per base |
|---|---:|---:|---:|---:|
| [Wide-7](https://huggingface.co/flydexo/hnet-wide7-hg38-1024) | 66.87M | 1,024 / 1,024 | **0.98254** | **1.41750** |

One full pass over **2.779B input bases**, evaluated on all **37,696 eligible hg38 test sequences**. The model card includes the downloadable weights and a loading example. [Training job](https://huggingface.co/jobs/flydexo/6b28360b1ba84414f287f1ae)

## Quick start

Install dependencies with `uv sync` and copy `.env.example` to `.env` if you need Hugging Face authentication or remote Trackio logging. On Apple Silicon, use `device=mps`. On NVIDIA, install FlashAttention-2 with `bash scripts/install_flash_attn.sh` on Linux with a compatible CUDA toolkit, then use `uv run --no-sync` to preserve the installed extension.

```bash
uv run python -m hnet.train_hnet model=base trackio.project=hnet
```

Pass `--cfg job` to inspect the resolved Hydra config. The release was trained with `model=wide_7` on the [scaling-laws revision](https://github.com/Flydexo/hnet/tree/45b1cb6437069ba0f26ca270387c66548850e818), which includes the preset and activation checkpointing.

## Hugging Face Jobs

Authenticate with `hf auth login`, then use a writable [HF Storage Bucket](https://huggingface.co/docs/hub/storage-buckets). The launcher packages the current Git commit and runs a CUDA smoke test before training.

```bash
bash scripts/train_hf_job.sh --dry-run YOUR_NAMESPACE/hnet-runs
bash scripts/train_hf_job.sh YOUR_NAMESPACE/hnet-runs -- \
    model=base data.batch_size=16 trackio.project=hnet
```

| Setting | Purpose |
|---|---|
| `HNET_JOB_FLAVOR`, `HNET_JOB_TIMEOUT` | Select the GPU and time cap |
| `HNET_JOB_NAMESPACE` | Select the namespace billed for the job |
| `checkpoint_path`, `trace_path` | Set model and profiler output paths |
| `profiling.enabled=true` | Save a PyTorch profiler trace and log throughput |

The bucket stores the final checkpoint and Trackio fragments. Replay them with `uv run --locked python scripts/publish_trackio.py hf://buckets/ORG/BUCKET/hnet-runs/RUN/trackio`. The launcher caches FlashAttention-2 wheels. Use `--build-wheel` to populate the cache on a CPU build job.

## Paper

> “segmentation strategies learned jointly with the rest of the model”

Sukjun Hwang, Brandon Wang, and Albert Gu. *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling* (2025). [arXiv:2507.07955](https://arxiv.org/abs/2507.07955)
