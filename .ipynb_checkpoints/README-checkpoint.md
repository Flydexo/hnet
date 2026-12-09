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