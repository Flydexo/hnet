# Mixed raw-byte training

This experiment trains one fresh H-Net using ordinary next-byte cross entropy on all 524,288,000 targets. Each 4,096-byte window ends with a prediction of the following byte, including at source boundaries. The trainer reads sequentially with shuffle disabled because preparation interleaves windows in every update. Each step uses 16 ARC windows and four windows per game. There is no separate fine-tuning phase. The router's ratio statistic is diagnostic only.

| Source | Input bytes | Sampling |
|---|---:|---|
| [ARC-AGI-1](https://github.com/fchollet/ARC-AGI/tree/399030444e0ab0cc8b4e199870fb20b863846f34/data/training) | 262,144,000 | All 400 training files, including their labeled queries. Random D4 transforms, pair shuffles and permutations of nonzero colors |
| [Go](https://huggingface.co/datasets/quintic/go9x9/tree/final-9x9-v1) | 65,536,000 | First 6,305 training games from host-0-00000, with original moves |
| [Boxoban](https://github.com/google-deepmind/boxoban-levels/tree/master/unfiltered/train) | 65,536,000 | 8,034 training levels, random legal walks up to 80 moves with 5× sampling weight on pushes |
| Othello | 65,536,000 | 16,181 random legal games, including forced passes |
| Tetris | 65,536,000 | 16,711 random hard-drop episodes, ending on a blocked spawn |

Counts include the final partial episode. Boards are row-major with one byte per cell. ARC keeps the [original framing](../arc/README.md) with raw colors 0–9 instead of cell pairs. Each game frame begins with a source ID. Byte 255 separates episodes.

* 160 and 161 denote Othello and Go. A side byte (1 or 2) precedes 64 or 81 cells (0 empty, 1 black, 2 white). A zero-based move index follows. The board area denotes pass.
* 162 denotes Sokoban. The 100 cells use 0 floor, 1 wall, 2 player, 3 box, 4 target, 5 box on target and 6 player on target. Actions 0–3 mean up, down, left and right.
* 163 denotes Tetris. A 20×10 binary board precedes the piece index (I O T J L S Z), clockwise quarter-turn count and left column.

## Reproduction

Run at repository root with NumPy and the pinned ARC checkout. The training file digest is checked by the GPU job. Gzip is used only for transport. Launching the last command incurs HF Jobs charges.

```bash
d=outputs/mixed
mkdir -p "$d"
base=https://huggingface.co/datasets/quintic/go9x9/resolve/final-9x9-v1
curl -fsSL "$base/index/host-0.jsonl.gz" -o "$d/index.gz"
curl -fsSL "$base/data/host-0-00000.tar" -o "$d/go.tar"
for i in {0..9}; do
  curl -fsSL "https://raw.githubusercontent.com/google-deepmind/boxoban-levels/master/unfiltered/train/00$i.txt" -o "$d/box$i"
done
PYTHONPATH=. python native/mixed/prepare.py "$d" /path/to/ARC-AGI/data
PYTHONPATH=. python native/mixed/check.py "$d/train.bin"
gzip -1c "$d/train.bin" > "$d/train.gz"
hf buckets cp "$d/train.gz" hf://buckets/flydexo/hnet-arc-runs/mix-raw-v1/train.gz
bash native/mixed/launch.sh UNIQUE_RUN
```

The job saves weights before fetching the evaluation split. One final decode uses the [same three orientations](../arc/README.md#evaluation) as the prior comparison. Only legal dimensions and colors are allowed when decoding. To publish stored predictions and training metrics to Trackio, run the following once.

```bash
hf buckets sync hf://buckets/flydexo/hnet-arc-runs/UNIQUE_RUN outputs/UNIQUE_RUN
python native/arc/report.py outputs/UNIQUE_RUN/hnet /path/to/ARC-AGI/data JOB_ID --mixed
```

## Result

[HF job](https://huggingface.co/jobs/flydexo/6b2c360c1ba84414f28d0c68) completed 4,000 updates on A10G-small. The last logged training interval had cross-entropy 0.22542 and compression 1.372×. The model solved 0/400 ARC tasks on either one or three guesses. First-guess shape accuracy was 225/419 (53.70%). This run changes encoding, training volume, loss and source mixture relative to the prior baseline, so it cannot isolate the effect of game data.

[Trackio](https://trackio.flydexo.com/?project=arc-agi-hnet) run `mixed-raw-hnet-4096-f28d0c68` uses the HF job log and saved run.cfg. Pass `--job-log PATH` to the mixed report command to use this route when artifact downloads are slow. Checkpoints and predictions are under `hf://buckets/flydexo/hnet-arc-runs/arc-mixed-raw-1/hnet/`.
