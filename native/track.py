"""Trackio-only sidecar for hnet JSONL. Does not import the model or trainer."""

import argparse
import json
import os
from pathlib import Path
import sys

import trackio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--name", default=os.environ.get("HNET_RUN_NAME"))
    parser.add_argument(
        "--project", default=os.environ.get("HNET_PROJECT", "hnet-native")
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    pending = {}
    step = None
    try:
        for line in sys.stdin:
            print(line, end="", flush=True)
            event = json.loads(line)
            current = event.pop("step")
            if step is None:
                config = {}
                if args.config:
                    for line in args.config.read_text().splitlines():
                        key, val = line.removeprefix("#").split("=", 1)
                        try:
                            config[key] = json.loads(val)
                        except ValueError:
                            config[key] = val
                if "HNET_REVISION" in os.environ:
                    config["revision"] = os.environ["HNET_REVISION"]
                trackio.init(
                    project=args.project,
                    name=args.name,
                    config=config,
                    resume="allow" if args.resume else "never",
                    auto_log_gpu=False,
                    auto_log_cpu=False,
                    capture_console=False,
                )
            elif step != current:
                trackio.log(pending, step=step)
                pending = {}
            pending.update(event)
            step = current
    finally:
        if step is not None:
            trackio.log(pending, step=step)
            trackio.finish()


if __name__ == "__main__":
    main()
