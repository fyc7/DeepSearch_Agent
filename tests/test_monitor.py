"""Isolated HTTP tests. The child writes fake checkpoints and never imports an LLM."""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from monitor import server
from monitor.jobs import EvaluationQueue

FAKE_EVAL = """
import argparse, json, os, time
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--checkpoint-dir', type=Path)
p.add_argument('--resume', type=Path)
args = p.parse_args()
root = args.checkpoint_dir
assert root == Path(os.environ['DEEPRESEARCH_CHECKPOINT_DIR'])
assert not os.environ['DEEPRESEARCH_RESUME_FROM'] and not os.environ['DEEPRESEARCH_RERUN_FROM']
if args.resume:
    assert args.resume.parent != root
    assert json.loads(args.resume.read_bytes())['question'] == 'Q'
stage = '02_after_review_plan' if args.resume else '01_after_parse_claims'
data = json.dumps({'_meta': {'stage': stage}, 'question':'Q', 'subtasks':[{'id':'ST1'}]})
(root / (stage + '.json')).write_text(data)
(root / 'latest.json').write_text(data)
print('started fake evaluation', flush=True)
time.sleep(float(os.environ.get('MOCK_DELAY', '0.02')))
raise SystemExit(int(os.environ.get('MOCK_EXIT', '0')))
"""


class MonitorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        fake = self.root / "fake_eval.py"
        fake.write_text(FAKE_EVAL, encoding="utf-8")
        self.queue = EvaluationQueue(self.root, [sys.executable, "-u", str(fake)])
        self.enterContext(patch.multiple(server, QUEUE=self.queue, RUNS_DIR=self.root,
                                         load_env_config=lambda: {}))
        self.enterContext(patch.dict(os.environ, DEEPRESEARCH_RESUME_FROM="old.json",
                                    DEEPRESEARCH_RERUN_FROM="ST4"))
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.addCleanup(self.http.server_close)
        threading.Thread(target=self.http.serve_forever, kwargs={"poll_interval": 0.02},
                         daemon=True).start()
        self.addCleanup(self.http.shutdown)

    def tearDown(self):
        active = self.queue.snapshot()
        if active:
            self.queue.stop(active["id"])
            self.wait_for_idle()

    def api(self, path="state", payload=None, expected=200, origin=None):
        http = HTTPConnection("127.0.0.1", self.http.server_port, timeout=5)
        try:
            headers = {"Content-Type": "application/json"}
            if origin:
                headers["Origin"] = origin
            method = "POST" if payload is not None else "GET"
            http.request(method, "/api/" + path, json.dumps(payload) if payload is not None else None, headers)
            response = http.getresponse()
            data = json.loads(response.read())
            self.assertEqual(response.status, expected, data)
            return data
        finally:
            http.close()

    def wait_for_idle(self):
        deadline = time.monotonic() + 12
        while self.queue.snapshot() and time.monotonic() < deadline:
            time.sleep(0.03)
        self.assertIsNone(self.queue.snapshot())

    def test_three_fresh_runs_and_resume_older_one(self):
        first = self.api("rerun", {"count": 3})["run"]
        self.wait_for_idle()
        state = self.api()
        self.assertEqual(len(state["runs"]), 3)
        self.assertEqual(state["batch_index"], 3)
        self.assertEqual(state["status"], "done")
        for name in state["runs"]:
            self.assertTrue((self.root / "checkpoints" / name / "latest.json").is_file())
        original = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        options = self.api(f"state?run={first}")["checkpoints"]
        self.assertEqual(len(options), 1)
        self.api("resume", {"run": first, "checkpoint": options[0]["file"]})
        self.wait_for_idle()
        resumed = self.api()
        self.assertEqual(len(resumed["runs"]), 4)
        self.assertEqual(resumed["source_run"], first)
        self.assertEqual(resumed["status"], "done")
        self.assertEqual(resumed["checkpoints"][0]["file"], "02_after_review_plan.json")
        for path, content in original.items():
            self.assertEqual(path.read_bytes(), content)

    def test_invalid_and_cross_origin(self):
        for n in (-1, 0, 101, True, 1.2, "3", None):
            self.api("rerun", {"count": n}, 400)
        self.api("rerun", {"count": 1}, 403, origin="https://example.org")
        self.api("resume", {"run": "../other", "checkpoint": "latest.json"}, 400)
        self.assertEqual(self.api()["runs"], [])

    def test_previous_run_supports_interrupted_history_and_checkpoint_counts(self):
        (self.root / "prev.log").write_text(
            "💽 断点已存档：03_r1_after_ST5.json（已完成 5 步｜81 篇文档）\n", encoding="utf-8")
        (self.root / "prev.meta.json").write_text('{"status":"running","started_at":1}')
        state = self.api()
        self.assertEqual(state["status"], "interrupted")
        self.assertEqual(state["docs_count"], 81)
        self.assertIsNone(state["job"])
        self.api("stop", {"id": "prev"}, 409)

    def test_stop_batch_and_reject_duplicates(self):
        with patch.dict(os.environ, MOCK_DELAY="30"):
            first = self.api("rerun", {"count": 3})
            deadline = time.monotonic() + 8
            while not self.api()["checkpoints"]:
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.05)
            self.api("rerun", {"count": 2}, 409)
            self.api("stop", {"id": "old"}, 409)
            self.api("stop", {"id": first["id"]})
            self.wait_for_idle()
        state = self.api()
        self.assertEqual(state["runs"], [first["run"]])
        self.assertEqual(state["status"], "stopped")
        self.assertEqual(len(state["checkpoints"]), 1)

    def test_error_and_corrupt_checkpoint(self):
        with patch.dict(os.environ, MOCK_EXIT="2"):
            self.api("rerun", {"count": 3})
            self.wait_for_idle()
        state = self.api()
        self.assertEqual(state["status"], "error")
        self.assertEqual(len(state["runs"]), 1)
        run = state["active_run"]
        folder = self.root / "checkpoints" / run
        (folder / "latest.json").write_text("{")
        self.assertEqual(len(self.api()["checkpoints"]), 1)
        for file in ["latest.json", "../../other.json", "missing.json"]:
            self.api("resume", {"run": run, "checkpoint": file}, 400)
        self.assertEqual(self.api()["runs"], [run])


if __name__ == "__main__":
    unittest.main()
