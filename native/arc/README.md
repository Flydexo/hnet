# ARC-AGI-1 comparison

The experiment uses [ARC-AGI-1 at 3990304](https://github.com/fchollet/ARC-AGI/tree/399030444e0ab0cc8b4e199870fb20b863846f34). Only the 400 files under `data/training` supply optimizer inputs. Each training file contributes its demonstrations and labeled test pairs. The data generator permutes examples and nonzero colors and applies one common rotation or reflection to each task. Byte 142 starts a task, 140 starts an input and 141 starts an output. Heights and widths occupy 110–139, adjacent row-major color pairs occupy 0–99 and a final unpaired cell occupies 100–109.

Both models learn next-byte prediction over exactly the same shuffled 512-byte windows. Windows can cut across examples. Training uses 6,000 AdamW updates, batch 32, LR 0.0015, 5% warmup and 20% decay on an A10G-small. This is one pass over the augmented stream, with repeated transformations of the original tasks. H-Net uses the fixed base architecture. The Transformer uses ten of the same blocks with width 128, eight heads, local attention window 256 and no router. The same attention scale 1/16 applies to both. The training command never receives a validation file. The two final checkpoints are frozen before decoding.

## Evaluation

Each evaluation prompt contains the task demonstrations and one test input. The model receives the last 512 bytes, so longer tasks lose some context. It generates height, width and cells greedily, restricted to valid byte ranges. Each new prediction uses a sliding context. The answer key supplies neither dimensions nor prefix tokens. The first guess is the original orientation. The additional guesses rotate the entire task by 90 and 180 degrees and restore predictions to the original orientation. These rules were fixed before scoring.

Trackio project `arc-agi-hnet` stores strict all-test-grids-correct task accuracy as `eval/accuracy` for one guess and `eval/accuracy_at_3` for up to three guesses per test input. Scores are fractions. Grid and shape metrics are secondary diagnostics. No evaluation feedback goes back into training.

## Reproduction

Run from the root with a matching ARC checkout. The job script uses a private Hugging Face bucket and requires an authorized account. Review the paths and budget before launching. The job prepares the files from the pinned revision if the bucket lacks them. It checks both SHA-256 digests before training.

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

At the first generated token, 229 of the 419 evaluation prompts have lost part of the task. In 99 cases, the model has no complete demonstration left. Every test input itself fits. The local Transformer attention window is 256 tokens.
