import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import httpx2
from trackio.fragments import FragmentWriter

from scripts.publish_trackio import publish
from scripts.train_with_bucket import mirror


class PublisherTest(unittest.TestCase):
    def test_periodic_and_final_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bucket = root / "bucket"
            writer = FragmentWriter()
            first = writer.write_local([{"step": 1}], root / "inbox")
            first.with_suffix(".tmp").write_text("unfinished")

            def tick(seconds):
                self.assertEqual(seconds, 15)
                if not bucket.exists():
                    return False
                self.assertEqual((bucket / first.relative_to(root)).read_bytes(), first.read_bytes())
                writer.write_local([{"step": 2}], root / "inbox")
                return True

            mirror(root, bucket, Mock(wait=tick))
            self.assertEqual((bucket / "complete").read_text(), "2")
            self.assertEqual(len(list(bucket.rglob("*.jsonl"))), 2)
            self.assertFalse(list(bucket.rglob("*.tmp")))

    def test_retry_and_replay_native_fragments(self):
        requests = []

        def respond(request):
            requests.append((request.url.path, json.loads(request.content)["kwargs"]["logs"]))
            return httpx2.Response(403 if len(requests) == 1 else 200, json={"data": None})

        with tempfile.TemporaryDirectory() as tmp, httpx2.Client(
            base_url="https://example.org/api/", transport=httpx2.MockTransport(respond)
        ) as client:
            root = Path(tmp)
            writer = FragmentWriter()
            entry = dict(v=1, project="test", run="run", run_id="id", metrics={"a": 42})
            writer.write_local([
                dict(entry, kind="metric", step=1, log_id="m", config={"x": 1}),
                dict(entry, kind="system_metric", log_id="s"),
            ], root / "inbox")
            sent = set()
            with self.assertRaises(httpx2.HTTPStatusError):
                publish(root, client, sent)
            self.assertFalse(sent)
            publish(root, client, sent)
            publish(root, client, sent)
            self.assertEqual(len(requests), 3)
            self.assertEqual(requests[0], requests[1])
            self.assertEqual(requests[1][0], "/api/bulk_log")
            self.assertEqual(requests[1][1][0]["config"], {"x": 1})
            self.assertEqual(requests[2][0], "/api/bulk_log_system")
            self.assertEqual(requests[2][1][0]["log_id"], "s")
