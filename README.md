# H-Net training

From the repository root, install the dependencies with `uv sync` and copy
`.env.example` to `.env`. Set `HF_TOKEN` for Hugging Face authentication and
`TRACKIO_SERVER_URL` to your Trackio write-access URL. If your server uses a
separate write token, set `TRACKIO_WRITE_TOKEN` in the same file. Leave the URL
unset to log locally.

Run either training script with Hydra overrides as needed.

```sh
uv run python -m hnet.train_transformer optimizer.lr=0.001 trackio.run_name=transformer-baseline
uv run python -m hnet.train_hnet model.n_layers=8 trackio.project=hnet trackio.run_name=hnet-baseline
```

Pass `--cfg job` to print the full configuration. The defaults use Apple MPS
and one pass over the training split. Set `device=cpu` or `device=cuda` to use
another device. The notebook's batching expects fixed-length sequences whose
length is divisible by `model.context_len`.

Trackio records the resolved configuration, parameter counts, and per-step
training loss. H-Net also records cross-entropy and ratio loss separately.


## Hugging Face Jobs

Authenticate with `hf auth login` and use a writable [Hugging Face Storage
Bucket](https://huggingface.co/docs/hub/storage-buckets). Create one with
`hf buckets create YOUR_NAMESPACE/hnet-runs --private` if needed.

```sh
./scripts/train_hf_job.sh --dry-run YOUR_NAMESPACE/hnet-runs
./scripts/train_hf_job.sh YOUR_NAMESPACE/hnet-runs data.batch_size=1
```

The launcher uses the current Git commit and installs the dependencies from
`uv.lock`. It defaults to one NVIDIA L4 with a two-hour timeout. Override these
with `HNET_JOB_FLAVOR` and `HNET_JOB_TIMEOUT`, and pass model or data overrides
after the bucket name. The job starts detached and prints the job ID and the
command for downloading its outputs. The bucket stores `model.pt` and local
Trackio logs. Follow live output with `hf jobs logs --follow JOB_ID`. Set
`HNET_JOB_NAMESPACE` to run under a Hugging Face organization.

Export `TRACKIO_SERVER_URL` and, if needed, `TRACKIO_WRITE_TOKEN` to send
metrics to your Trackio server. The launcher passes them and any exported
`HF_TOKEN` as encrypted secrets. To use the credentials in the repository's
dotenv file, set `HNET_JOB_SECRETS_FILE=.env` when invoking the launcher.
See the [Hugging Face Jobs training guide](https://huggingface.co/docs/hub/jobs-training).

## TODO
- [ ] profiling/optimizations
    - [ ] log flops
    - [ ] flashattention2
    - [ ] EMA
    - [ ] mixed precision
    - [ ] other?
- [ ] use scratch for dataset
- [ ] full DNA run
- [ ] arc agi 1 & 2