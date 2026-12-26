"""离线验证断点续跑，不需要搜索服务或模型密钥。"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from deepresearch.checkpoint import load_checkpoint, save_checkpoint
from deepresearch.graph import build_deepresearch_graph
from deepresearch.nodes.execute_subtasks import make_execute_subtasks_node


class CheckpointResumeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        env = patch.dict(os.environ, DEEPRESEARCH_CHECKPOINT_DIR=directory.name)
        env.start()
        self.addCleanup(env.stop)

    def test_interrupted_replace_preserves_both_files(self):
        stage = "03_r1_after_ST1"
        path = save_checkpoint(stage, {"question": "原题"}, quiet=True)
        latest = self.root / "latest.json"
        old = path.read_bytes()
        with patch("deepresearch.checkpoint.os.replace", side_effect=OSError("interrupted")):
            self.assertIsNone(save_checkpoint(stage, {"question": "新题"}, quiet=True))
        self.assertEqual(old, path.read_bytes())
        self.assertEqual(old, latest.read_bytes())
        self.assertFalse(list(self.root.glob("*.tmp")))

    async def test_finished_snapshot_skips_finalization_even_via_latest(self):
        save_checkpoint("04_r1_after_finalize", {
            "question": "题目", "iteration": 1, "needs_followup": False,
            "final_answer": "已完成",
        }, quiet=True)
        graph = build_deepresearch_graph(None, None, None).compile()
        state = load_checkpoint(self.root / "latest.json")
        result = await graph.ainvoke(state)
        self.assertEqual(result["final_answer"], "已完成")
        self.assertEqual(result["iteration"], 1)

    async def test_followup_snapshot_replans_before_the_next_search(self):
        path = save_checkpoint("04_r1_after_finalize", {
            "question": "题目", "iteration": 1, "needs_followup": True,
            "queries": ["核实缺口"], "research_gaps": ["缺口"],
        }, quiet=True)
        graph = build_deepresearch_graph(None, None, None).compile(
            interrupt_before=["execute_subtasks"]
        )
        result = await graph.ainvoke(load_checkpoint(path))
        self.assertEqual(result["iteration"], 1)
        self.assertEqual(result["subtasks"][0]["id"], "gap_1_0")
        self.assertEqual(result["subtasks"][0]["queries"], ["核实缺口"])

    async def test_same_round_resume_does_not_count_as_followup(self):
        path = save_checkpoint("03_r1_after_ST1", {
            "iteration": 0, "subtasks": [{"id": "ST1"}],
            "subtask_findings": {"ST1": {"candidates": ["已核验"]}},
            "execution_memory": {"iteration": 0},
        }, quiet=True)
        execute = make_execute_subtasks_node(None, None, None, None)
        result = await execute(load_checkpoint(path))
        self.assertEqual(result["execution_memory"]["iteration"], 0)
