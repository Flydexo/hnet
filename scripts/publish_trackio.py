"""Publish an HF run's immutable Trackio inbox from the launch machine."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.parse import urljoin

from dotenv import dotenv_values
import httpx2
from trackio.utils import parse_trackio_server_url


def publish(directory, client, sent):
    paths = sorted(set(directory.glob("inbox/*/*.jsonl")) - sent)
    for start in range(0, len(paths), 50):
        batch = paths[start:start + 50]
        groups = {"metric": [], "system_metric": []}
        for path in batch:
            for line in path.read_bytes().splitlines():
                record = json.loads(line)
                kind = record.pop("kind")
                record.pop("v")
                groups[kind].append(record)
        for kind, endpoint in (("metric", "bulk_log"), ("system_metric", "bulk_log_system")):
            logs = groups[kind]
            if logs:
                # Send only JSON. Never interpret bucket values as local file paths.
                response = client.post(endpoint, json={
                    "args": [], "kwargs": {"logs": logs, "hf_token": None},
                })
                response.raise_for_status()
                if response.json().get("error") is not None:
                    raise RuntimeError(f"Trackio rejected {endpoint}")
        sent.update(batch)
        print(f"Published {len(sent)} Trackio fragments", flush=True)


def relay(source, directory, client, follow):
    sent = set()
    deadline = time.monotonic() + 86400
    while True:
        try:
            subprocess.run(
                ["hf", "buckets", "sync", source, str(directory), "--ignore-existing",
                 "--format", "quiet"], check=True, timeout=180,
            )
            publish(directory, client, sent)
            marker = directory / "complete"
            if not follow or (marker.exists() and len(sent) >= int(marker.read_text())):
                return
        except (subprocess.SubprocessError, httpx2.HTTPError, RuntimeError) as error:
            if not follow:
                raise
            print(f"Retrying Trackio publication after {type(error).__name__}", flush=True)
        if time.monotonic() >= deadline:
            raise TimeoutError("Publisher stopped after 24 hours. Replay from the bucket.")
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="hf://buckets/namespace/bucket/hnet-runs/RUN/trackio")
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, **dotenv_values(os.getenv("HNET_JOB_SECRETS_FILE") or ".env")}
    url = env.get("TRACKIO_SERVER_URL")
    if not url:
        if args.follow:
            print("No Trackio server configured. Logs remain in the bucket.")
            return
        parser.error("Set TRACKIO_SERVER_URL")
    base, token = parse_trackio_server_url(url)
    token = token or env.get("TRACKIO_WRITE_TOKEN")
    headers = {"X-Trackio-Write-Token": token} if token else {}
    api = urljoin(base.rstrip("/") + "/", "api/")
    with tempfile.TemporaryDirectory() as tmp, httpx2.Client(
        base_url=api, headers=headers, timeout=30
    ) as client:
        relay(args.source, Path(tmp), client, args.follow)


if __name__ == "__main__":
    main()
