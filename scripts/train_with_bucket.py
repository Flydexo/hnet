"""Mirror closed Trackio fragments without requiring SQLite or rename on the mount."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import traceback


def mirror(source, destination, stop):
    copied = set()

    def sync():
        for path in sorted(source.glob("inbox/*/*.jsonl")):
            if path in copied:
                continue
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            copied.add(path)

    while not stop.wait(15):
        try:
            sync()
        except OSError:
            traceback.print_exc()
    sync()
    (destination / "complete").write_text(str(len(copied)))


if __name__ == "__main__":
    source = Path(os.environ["TRACKIO_DIR"])
    destination = Path(os.environ["HNET_TRACKIO_BUCKET"])
    destination.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(mirror, source, destination, stop)
        try:
            result = subprocess.run([sys.executable, "-m", "hnet.train_hnet", *sys.argv[1:]])
            sys.exit(result.returncode)
        finally:
            stop.set()
            worker.result()
