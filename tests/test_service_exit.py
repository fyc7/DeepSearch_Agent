# -*- coding: utf-8 -*-
"""服务出口答案提取逻辑单元测试（IMP-009）：验证优先读取 final_answer，不被 replan 尾部日志覆盖。"""
import ast
import unittest
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_extract_fn(filename: str):
    """通过 AST 加载纯函数，避免测试环境缺少 agentscope_runtime 时无法导入入口模块。"""
    src = (REPO_ROOT / filename).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=filename)
    fn_node = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_extract_final_message"
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ns = {"AIMessage": AIMessage, "BaseMessage": BaseMessage}
    exec(compile(mod, filename=filename, mode="exec"), ns)
    return ns["_extract_final_message"]


class TestServiceExitMessage(unittest.TestCase):
    def test_prefers_final_answer_over_replan_tail(self):
        state = {
            "final_answer": "最终答案：《魂武者》",
            "messages": [
                AIMessage(content="最终答案：《魂武者》"),
                AIMessage(content="[replan] 无需改计划。"),
            ],
        }
        for name in ("app.py", "agent.py"):
            if not (REPO_ROOT / name).exists():
                continue
            fn = _load_extract_fn(name)
            msg = fn(state)
            self.assertIsInstance(msg, AIMessage, name)
            self.assertEqual(msg.content, "最终答案：《魂武者》", name)

    def test_falls_back_to_last_message_when_final_answer_empty(self):
        state = {
            "final_answer": "   ",
            "messages": [AIMessage(content="兜底消息")],
        }
        for name in ("app.py", "agent.py"):
            if not (REPO_ROOT / name).exists():
                continue
            fn = _load_extract_fn(name)
            self.assertEqual(fn(state).content, "兜底消息", name)

    def test_empty_state_returns_safe_placeholder(self):
        for name in ("app.py", "agent.py"):
            if not (REPO_ROOT / name).exists():
                continue
            fn = _load_extract_fn(name)
            msg = fn({})
            self.assertIsInstance(msg, AIMessage, name)
            self.assertEqual(msg.content, "（未生成最终答案）", name)


if __name__ == "__main__":
    unittest.main()
