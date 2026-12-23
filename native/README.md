# Base H-Net for byte modeling

The C++20 executable owns data loading, optimization, evaluation, checkpointing and generation. It links to LibTorch for tensors, autograd, FlashAttention and fused AdamW. The CUDA source implements rotary embeddings, SwiGLU, packing for graph replay, and a warp scan that combines segmented EMA, expansion and the straight-through routing gradient. Python is used for the Trackio observer, optional file conversion and reference tests.

The fixed model has 4 encoder, 8 inner and 4 decoder layers, widths 64/128/64, 4/8/4 heads, a 4,096-token context and full causal attention. Inner attention is causal over each example's packed chunks. The SwiGLU projections have 170 and 341 active channels. Unused lanes stay zero to align the GEMMs. The default attention scale is 1/16, matching the base μP recipe. There is no multi-GPU code.

See the [ARC-AGI-1 comparison](arc/README.md) for dataset preparation, evaluation and results against a similarly sized Transformer.

## Build once

Run commands from the repository root. The GPU tests use `pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel` on Linux. Use the same Torch version for the internal ATen FlashAttention API. No separate FlashAttention wheel is needed.

```bash
apt-get update && apt-get install -y g++ libjson-c-dev pkg-config
python -m pip install 'cmake>=3.28,<4' ninja trackio safetensors
cmake -S native -B native/build -GNinja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')" \
  -DTORCH_CUDA_ARCH_LIST='8.0;8.6'
cmake --build native/build -j2
```

The default CUDA targets are SM80 and SM86. A standalone LibTorch installation also works by pointing `CMAKE_PREFIX_PATH` at its prefix. For CPU tests use a separate build directory with `-DHNET_CUDA=OFF` and omit the CUDA architecture argument. On macOS install CMake, pkg-config and json-c with Homebrew. Choose the executable with `HNET_BINARY` and the observer interpreter with `PYTHON`. The examples assume the executable is at `native/build/hnet`.

## Compare datasets

Supply raw binary files directly. UTF-8 text works as-is. Every byte from 0 to 255 is a distinct token. The loader memory maps each file, shuffles 4,096-byte windows and prefetches the next batch in pinned memory on CUDA. One lookahead byte connects adjacent windows. Each within-file transition appears exactly once per pass, including the tail. Padding uses a separate target sentinel. For independent documents, use `train=@files.txt` with one file path per line, relative to the working directory. Each file needs at least two bytes. There are no targets between files.

```bash
for corpus in books code; do
  native/run train @native/base.cfg train="data/$corpus.bin" val=data/dev.bin \
    out="outputs/bytes-$corpus" batch=32 lr=0.0003 weight_decay=0.05 \
    steps=1000 eval_every=100 eval_batches=20
done
native/run eval init=outputs/bytes-books/best.safetensors val=data/test.bin \
  out=outputs/books-test batch=32
```

Use the same held-out split, seed, batch and step budget for comparisons. Keep test separate from the dev split used for checkpoint selection. Evaluation scans the entire split by default and divides total negative log-likelihood by the number of real targets. `eval/bits_per_token` is bits per byte for raw data. Lower is better. The reported cross-entropy excludes the routing penalty. Accuracy, perplexity, compression and throughput are also logged. The supplied benchmark is next-byte prediction on your held-out files.

Arguments override earlier entries, including entries from `@file.cfg`. See [base.cfg](base.cfg) for defaults.

| Option | Meaning |
|---|---|
| `context_len`, `window_size` | Both default to 4,096. Use `context_len=512 window_size=256` for the original runs. Match the context when preparing data. |
| `arch` | `hnet` or `transformer`. The latter selects a 10-layer 128-wide model with 8 heads. |
| `batch`, `micro` | Windows per optimizer update and per forward pass. Micro defaults to batch. Gradients are weighted by true target and row counts. |
| `lr`, `beta1`, `beta2`, `weight_decay`, `clip` | AdamW, matrix-only decay and global gradient clipping. |
| `steps`, `warmup`, `decay` | Total updates, linear warmup fraction and square-root decay fraction with a plateau between them. |
| `ratio`, `ratio_weight` | Target compression and auxiliary loss coefficient. |
| `repeat=0` | Disallow wrapping the split. Set steps to ceil(rows/batch) for one pass, including a partial final batch. |
| `seed`, `shuffle_seed`, `shuffle` | Model and sampling seeds, and whether to permute windows each epoch. |
| `verify=1` | Hash all raw bytes or verify every prepared row. Default raw fingerprints sample large files for quick startup. |
| `save_every`, `eval_every`, `log_every` | Update intervals. Zero disables intermediate saves or evals. Final save and configured final evaluation still run. |
| `eval_batches` | Evaluate a fixed prefix of batches. Zero means the full split. |
| `bf16=0` | FP32 diagnostic path with dense attention. CUDA defaults to BF16 projections with FP32 residuals, router math, optimizer state and loss. |
| `graph=0.625` | Optional CUDA Graph replay with capacity for 62.5% of input positions. Requires BF16 and micro=batch. Full unpadded batches only. Overflow discards that replay and recomputes dynamically before updating. Zero uses dynamic packing throughout. |

For integer sequences, run `native/build/hnet prepare format=ids vocab=4096 input=ids.txt output=ids.hn` with one whitespace-separated sequence per line. Then set `prepared=1 vocab=4096` for both train and validation. The same utility supports `format=dna` for one sequence per line and `format=fasta` for multiline records. Both default to vocabulary 6 with A/T/C/G/N mapped to 1/2/3/4/5. Prepared files are little-endian. Raw byte runs need no preparation.

## Checkpoints and tracking

```bash
native/run train @native/base.cfg train=data/books.bin val=data/dev.bin \
  out=outputs/resumable steps=1000 until=200
native/run train @outputs/resumable/run.cfg out=outputs/resumable \
  resume=outputs/resumable/last.pt until=1000
```

`until` stops after an update without changing the schedule horizon. SIGINT and SIGTERM request a save at an update boundary. `last.pt` is a native LibTorch archive with model, moments, completed steps, data cursor, token count, best score and a configuration signature. The schedule and shuffle order derive from the step and cursor. Resume with the same settings and immutable files. CUDA reductions can vary across runs. For a new corpus or schedule, use `init=...` in a fresh output directory to load weights only.

The trainer replaces checkpoints via a temporary file in the same directory. Allow space for both copies while saving. The final weights go to `model.safetensors` and the best validation weights to `best.safetensors`. The run also contains resolved settings and `metrics.jsonl`. Use a fresh directory per experiment. The wrapper sends metrics to Trackio, default project `hnet-native`. Set `HNET_PROJECT` and `HNET_RUN_NAME` to override. Set Trackio environment variables in the shell for remote logging. For an offline C++ run use the executable directly and replay later.

```bash
python native/track.py --name books-offline --config outputs/bytes-books/run.cfg \
  < outputs/bytes-books/metrics.jsonl
```

## Inference and PyTorch exchange

```bash
weights=outputs/bytes-books/model.safetensors
native/build/hnet predict init="$weights" input=prompt.bin output=logits.safetensors
native/build/hnet generate init="$weights" prompt=Hello new=80 temperature=0 output=sample.bin
native/run bench init="$weights" batch=32 warmups=5 iterations=50 decode=64 out=outputs/bench
native/build/hnet export init=outputs/bytes-books/last.pt output=exported.safetensors
```

`predict` writes logits [1,T,256], boundary probabilities and hard decisions [1,T] as FP32. Both commands take a literal `prompt` or a binary `input` of 1–4,096 bytes. Generation writes the prompt followed by sampled bytes. Zero temperature is greedy. Prompt length plus new bytes must be at most context_len + 1. Prompt prefill initializes all three KV caches, the previous routing key and the EMA state. The inner cache advances only on a boundary. The benchmark reports warmed batched forward throughput separately from sequential cached decoding.

Safetensors use the original Python names, shapes and split projections, including parameters unused by the forward path. Import with `init=model.safetensors` or load a native export in Python.

```python
from hnet.hnet import HNet
from mup import set_base_shapes
from safetensors.torch import load_file, save_file

model = HNet(256, 4096, 64, 4, 4, 128, 8, 8, 4096, use_mup=True)
set_base_shapes(model, None, rescale_params=False)
model.load_state_dict(load_file("exported.safetensors"), strict=True)
save_file(model.state_dict(), "from_python.safetensors")
```

Use `python native/convert.py state.pt weights.safetensors` for a Python state dict or the original trainer's `model` entry. Reverse the extensions to write a Python state dict. Use native `export` for a native resume archive. Optimizer archives are specific to their trainer. A 6-token base checkpoint requires `vocab=6` and matching attention scale. Wide-7 weights have incompatible shapes.

## Validation

```bash
python -m pip install mup safetensors
PYTHONPATH=src python native/tests/parity.py --cache
PYTHONPATH=src python native/tests/parity.py --device cuda --bf16
python native/tests/workflow.py
```

The parity test compares the repository's Python HNet with the binary using identical weights and inputs. It checks every routing decision, probabilities, logits, loss, all active gradients, one clipped AdamW update and strict weight round trips. The default adapter provides masked SDPA for FP32, bundled ATen FlashAttention for BF16 and interleaved rotary math for CUDA. Use `--external-flash` with the original FlashAttention package installed to exercise that dependency directly. See [measurements](RESULTS.md) and [the GPU test script](tests/ampere.sh).
