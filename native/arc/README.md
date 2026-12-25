# ARC-AGI-1 comparison

The experiment uses [ARC-AGI-1 at 3990304](https://github.com/fchollet/ARC-AGI/tree/399030444e0ab0cc8b4e199870fb20b863846f34). Only the 400 files under `data/training` supply optimizer inputs. Each training file contributes its demonstrations and labeled test pairs. The data generator permutes examples and nonzero colors and applies one common rotation or reflection to each task. Byte 142 starts a task, 140 starts an input and 141 starts an output. Heights and widths occupy 110–139, adjacent row-major color pairs occupy 0–99 and a final unpaired cell occupies 100–109.

Both models learn next-byte prediction over the same byte stream, shuffled in windows that can cut across examples. Each run uses AdamW with batch 32, peak LR 0.0015, 5% warmup and 20% decay on an A10G-small.

| Context | Window | Bytes per update | Updates | Total bytes |
|---:|---:|---:|---:|---:|
| 512 | 256 | 16,384 | 6,000 | 98,304,000 |
| 4,096 | 4,096 | 131,072 | 750 | 98,304,000 |

The 4,096-token configuration is the new default. The longer runs also change batch size in bytes and update count, so results do not isolate the effect of increasing context. To reproduce the first job use commit `2d4f4b1`. This is one pass over the augmented stream, with repeated transformations of the original tasks. H-Net uses the fixed base architecture. The Transformer uses ten of the same blocks with width 128, eight heads, the same attention window as the outer stack and no router. The same attention scale 1/16 applies to both. The training command never receives a validation file. The two final checkpoints are frozen before decoding.

## Evaluation

Each evaluation prompt contains the task demonstrations and one test input. The model receives up to the configured context length. The 4,096-byte setting fits all test prompts and 99% of complete problems. It generates height, width and cells greedily, restricted to valid byte ranges. Each new prediction uses a sliding context. The answer key supplies neither dimensions nor prefix tokens. The first guess is the original orientation. The additional guesses rotate the entire task by 90 and 180 degrees and restore predictions to the original orientation. These rules were fixed before scoring.

Trackio project `arc-agi-hnet` stores strict all-test-grids-correct task accuracy as `eval/accuracy` for one guess and `eval/accuracy_at_3` for up to three guesses per test input. Scores are fractions. Grid and shape metrics are secondary diagnostics. No evaluation feedback goes back into training.

## Reproduction

Run from the root with a matching ARC checkout. The job script uses a private Hugging Face bucket and requires an authorized account. Review the paths and budget before launching. The job prepares the files from the pinned revision on every run. It checks both SHA-256 digests before training.

```bash
bash native/arc/launch.sh UNIQUE_RUN
# Once the job finishes
hf buckets sync hf://buckets/flydexo/hnet-arc-runs/UNIQUE_RUN outputs/UNIQUE_RUN
for model in hnet transformer; do
    python native/arc/report.py outputs/UNIQUE_RUN/$model /path/to/ARC-AGI/data JOB_ID
done
```

The report command reads the configured Trackio server from .env. To score locally without publishing, run `python native/arc/data.py score /path/to/ARC-AGI/data outputs/UNIQUE_RUN/hnet/predictions.txt`. To test the codec and Transformer parity, use `PYTHONPATH=src python native/tests/arc.py` after building the native binary.

## Context coverage

Counting all demonstrations plus a single test input and answer before truncation, the 416 training cases have a median size of 415 bytes. The 419 evaluation cases have a median of 647 bytes. The table shows how often a complete problem fits within each budget. Training uses shuffled windows, so fitting does not guarantee that the window boundaries line up with the task.

| Context | Training | Evaluation |
|---:|---:|---:|
| 512 | 63.5% | 38.4% |
| 1,024 | 85.8% | 70.4% |
| 2,048 | 96.9% | 90.5% |
| 4,096 | 99.8% | 99.0% |

With a 512-byte context, at the first generated token, 229 of the 419 evaluation prompts have lost part of the task. In 99 cases, the model has no complete demonstration left. Every test input itself fits. The 512-byte run also limits local attention to 256 tokens.

## Results

The [512 job](https://huggingface.co/jobs/flydexo/6b2bcb881ba84414f28c82b7) and [4,096 job](https://huggingface.co/jobs/flydexo/6b2c2dba1ba84414f28d0057) are logged in [Trackio](https://trackio.flydexo.com/?project=arc-agi-hnet). The first two score columns count solved tasks. Shape counts first guesses with correct height and width.

| Model | Context | First guess | Up to three | Shape | Final train cross-entropy |
|---|---:|---:|---:|---:|---:|
| H-Net | 512 | 0/400 | 1/400 | 222/419 | 0.763 |
| Transformer | 512 | 1/400 | 1/400 | 194/419 | 0.516 |
| H-Net | 4,096 | 0/400 | 0/400 | 125/419 | 1.216 |
| Transformer | 4,096 | 0/400 | 0/400 | 174/419 | 0.948 |

Both 512 runs solved task `50a16a69`. H-Net succeeded on the second guess and the Transformer on all three. Both 4,096 runs used a physical batch of 32. Sampled peak GPU memory was 8,008 MiB for H-Net and 7,240 MiB for the Transformer.
