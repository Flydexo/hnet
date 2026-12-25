"""Generate raw trajectories and interleave contiguous windows for sequential batches."""

import gzip
import hashlib
import io
import json
import random
import sys
from pathlib import Path
import numpy as np
from native.arc import data

STEPS = 4000
CTX = 4096


def go(root):
    with gzip.open(root / "index.gz", "rt") as idx, (root / "go.tar").open("rb") as f:
        for line in idx:
            row = json.loads(line)
            if row["shard"] != "data/host-0-00000.tar" or row["split"] != "train":
                continue
            f.seek(row["offset"])
            buf = f.read(row["bytes"])
            assert hashlib.sha256(buf).hexdigest() == row["sha256"]
            with np.load(io.BytesIO(buf), allow_pickle=False) as g:
                a, b = g["actions"], g["stones"]
                assert (
                    b.shape == (len(a), 9, 9)
                    and b.dtype == np.uint8
                    and b.max() <= 2
                    and 0 <= a.min() <= a.max() <= 81
                )
                yield b"".join(
                    bytes([161, 1 + i % 2]) + s.tobytes() + bytes([int(m)])
                    for i, (s, m) in enumerate(zip(b, a))
                )


def othello(rng):
    # Sentinel border avoids wrapping when scanning diagonals.
    b = bytearray([9] * 100)
    for i in range(1, 9):
        b[i * 10 + 1 : i * 10 + 9] = bytes(8)
    b[44] = b[55] = 2
    b[45] = b[54] = 1
    empty = [i for i, x in enumerate(b) if not x]
    side = 1
    passes = 0
    out = bytearray()
    while empty and passes < 2:
        out.extend([160, side])
        out.extend(bytes(b).replace(b"\x09", b""))
        for p in rng.sample(empty, len(empty)):
            flips = []
            for d in (-11, -10, -9, -1, 1, 9, 10, 11):
                j = p + d
                while b[j] == 3 - side:
                    j += d
                if b[j] == side:
                    flips.extend(range(p + d, j, d))
            if flips:
                out.append((p // 10 - 1) * 8 + p % 10 - 1)
                empty.remove(p)
                b[p] = side
                for j in flips:
                    b[j] = side
                passes = 0
                break
        else:
            passes += 1
            out.append(64)
        side = 3 - side
    return out


def sokoban(root, rng):
    for file in sorted(root.glob("box[0-9]")):
        for level in file.read_text().strip().split(";")[1:]:
            b = bytearray(" #@$.*+".index(c) for c in "".join(level.splitlines()[1:]))
            assert len(b) == 100
            p = b.index(2)
            out = bytearray()
            for _ in range(80):
                moves = []
                for a, d in enumerate((-10, 10, -1, 1)):
                    q = p + d
                    if b[q] in (0, 4):
                        moves.append((a, d))
                    elif b[q] in (3, 5) and b[q + d] in (0, 4):
                        moves.extend([(a, d)] * 5)
                if not moves or 3 not in b:
                    break
                a, d = rng.choice(moves)
                out.append(162)
                out.extend(b)
                out.append(a)
                q = p + d
                if b[q] in (3, 5):
                    b[q + d] = 5 if b[q + d] == 4 else 3
                    b[q] = 4 if b[q] == 5 else 0
                b[p] = 4 if b[p] == 6 else 0
                b[q] = 6 if b[q] == 4 else 2
                p = q
            yield out


def tetris(rng):
    b = bytearray(200)
    out = bytearray()
    pieces = ["1111", "11/11", "111/010", "100/111", "001/111", "011/110", "110/011"]
    while True:
        k = rng.randrange(7)
        r = rng.randrange(4)
        shape = pieces[k].split("/")
        for _ in range(r):
            shape = list(zip(*shape[::-1]))
        x = rng.randrange(11 - len(shape[0]))
        offsets = [
            10 * i + x + j
            for i, row in enumerate(shape)
            for j, c in enumerate(row)
            if c == "1"
        ]
        y = 0
        if any(b[o] for o in offsets):
            return out
        while y + len(shape) < 20 and not any(b[10 * (y + 1) + o] for o in offsets):
            y += 1
        out.append(163)
        out.extend(b)
        out.extend([k, r, x])
        for o in offsets:
            b[10 * y + o] = 1
        rows = [b[i : i + 10] for i in range(0, 200, 10) if 0 in b[i : i + 10]]
        b = bytearray(200 - 10 * len(rows)) + bytearray().join(rows)


def build(root, arc):
    rng = random.Random(42)
    n = STEPS * 4 * CTX
    data.train(arc, root / "arc.bin", 4 * n, raw=True)
    stats = {}
    streams = [(root / "arc.bin").read_bytes()]
    for name, games in [
        ("go", go(root)),
        ("sokoban", sokoban(root, rng)),
        ("othello", iter(lambda: othello(rng), None)),
        ("tetris", iter(lambda: tetris(rng), None)),
    ]:
        buf = bytearray()
        for i, game in enumerate(games, 1):
            buf.extend(game)
            buf.append(255)
            if len(buf) >= n:
                break
        assert len(buf) >= n, name
        stats[name] = i
        print(name, i, flush=True)
        streams.append(buf[:n])
    with (root / "train.bin").open("wb") as f:
        for step in range(STEPS):
            for src in streams:
                width = len(src) // STEPS
                f.write(src[step * width : (step + 1) * width])
        f.write(bytes([255]))
    (root / "sources.json").write_text(json.dumps(stats))
    assert (root / "train.bin").stat().st_size == STEPS * 32 * CTX + 1


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
