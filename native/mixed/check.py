"""Check the exact input windows before launching the mixed job."""

import sys
import numpy as np
from native.arc import data

x = np.memmap(sys.argv[1], dtype="uint8", mode="r")[:-1].reshape(4000, 32, 4096)
for i, j, t in [
    (0, 16, 142),
    (16, 20, 161),
    (20, 24, 162),
    (24, 28, 160),
    (28, 32, 163),
]:
    a = x[:, i:j, :]
    assert (a == t).any(axis=(1, 2)).all()
    assert ((a <= t) | (a == 255)).all()
    print(t, a.size)
for h, w in [(1, 1), (3, 4), (30, 30)]:
    a = (np.arange(h * w).reshape(h, w) % 10).tolist()
    for t in range(3):
        z = data.grid(a, t, True)
        assert (
            len(z) == 2 + h * w
            and data.decode(z, t, True) == a
            and data.decode(list(z), t, True) == a
        )
