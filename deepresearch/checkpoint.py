# deepresearch/checkpoint.py
# -*- coding: utf-8 -*-
"""
步骤级断点存档与恢复（Step-Level Checkpoint & Resume）。

用途：
- 在每个节点（parse_claims / review_plan / finalize）以及第 3 站每一层子任务完成后，
  自动将 DeepResearchState 保存为可读 JSON 快照；
- 测试或调优后续环节（如只改 ST4 / finalize）时，可直接从指定断点恢复，
  跳过前面已通过的节点与子任务（0 Token、0 重复搜索），大幅节省时间与费用。
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage

from .schemas import Document


PERSISTED_KEYS = (
    "question",
    "research_brief",
    "plan_review",
    "subtasks",
    "parallel_groups",
    "subtask_findings",
    "execution_memory",
    "task_packets",
    "worker_artifacts",
    "queries",
    "query_history",
    "research_gaps",
    "needs_followup",
    "final_answer",
    "iteration",
    "max_iterations",
)


def get_checkpoint_dir() -> Optional[Path]:
    raw = os.getenv("DEEPRESEARCH_CHECKPOINT_DIR", "").strip()
    if not raw:
        return None
    p = Path(raw)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _serialize_documents(docs: List[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for d in docs or []:
        if isinstance(d, Document):
            out.append({"url": d.url, "title": d.title, "content": d.content})
        elif isinstance(d, dict):
            out.append({
                "url": d.get("url", ""),
                "title": d.get("title"),
                "content": d.get("content", ""),
            })
    return out


def _deserialize_documents(raw_docs: List[Dict[str, Any]]) -> List[Document]:
    out: List[Document] = []
    for item in raw_docs or []:
        if not isinstance(item, dict):
            continue
        out.append(
            Document(
                url=str(item.get("url", "")),
                title=item.get("title"),
                content=str(item.get("content", "")),
            )
        )
    return out


def _write_atomic(path: Path, content: str) -> None:
    # 同目录写完、关闭后再替换，进程被停止时旧存档仍可读取。
    tmp = tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
        mode="w", encoding="utf-8",
    )
    try:
        with tmp:
            tmp.write(content)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def save_checkpoint(stage_label: str, state: Dict[str, Any], quiet: bool = False) -> Optional[Path]:
    """将当前 DeepResearchState 快照写入 JSON 断点文件。"""
    ckpt_dir = get_checkpoint_dir()
    if ckpt_dir is None:
        return None

    safe_label = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(stage_label or "step")).strip("_")
    payload: Dict[str, Any] = {
        "_meta": {
            "stage": stage_label,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "completed_subtasks": list((state.get("subtask_findings") or {}).keys()),
            "documents_count": len(state.get("documents") or []),
            "iteration": int(state.get("iteration", 0)),
        },
        "documents": _serialize_documents(state.get("documents") or []),
    }
    for k in PERSISTED_KEYS:
        if k in state:
            payload[k] = state[k]

    path = ckpt_dir / f"{safe_label}.json"
    try:
        content = json.dumps(payload, ensure_ascii=False, indent=2)
        _write_atomic(path, content)
        # 同步更新 latest.json，方便随时续跑最新断点
        _write_atomic(ckpt_dir / "latest.json", content)
        if not quiet:
            print(f"  💽 断点已存档：{path.name}（已完成 {len(payload['_meta']['completed_subtasks'])} 步｜{payload['_meta']['documents_count']} 篇文档）")
        return path
    except Exception as e:
        print(f"  ⚠️ 断点保存失败（{type(e).__name__}: {str(e)[:80]}）")
        return None


def _trim_state_from_subtask(state: Dict[str, Any], target_st_id: str) -> List[str]:
    """
    若指定从某个子任务（如 ST4）重新运行，则清除 target_st_id 及其所在层和后续层的
    findings / execution_memory / task_packets / worker_artifacts，保留它之前所有成果。
    """
    groups: List[List[str]] = list(state.get("parallel_groups") or [])
    subtasks: List[Dict[str, Any]] = list(state.get("subtasks") or [])

    target_gi = -1
    for gi, grp in enumerate(groups):
        if target_st_id in grp:
            target_gi = gi
            break

    drop_ids: List[str] = []
    if target_gi >= 0:
        for gi in range(target_gi, len(groups)):
            drop_ids.extend(groups[gi])
    else:
        seen_target = False
        for st in subtasks:
            sid = str(st.get("id", "")).strip()
            if sid == target_st_id:
                seen_target = True
            if seen_target and sid:
                drop_ids.append(sid)
        if not drop_ids:
            drop_ids = [target_st_id]

    drop_set = set(drop_ids)
    findings = dict(state.get("subtask_findings") or {})
    packets = dict(state.get("task_packets") or {})
    artifacts = dict(state.get("worker_artifacts") or {})
    for sid in drop_set:
        findings.pop(sid, None)
        packets.pop(sid, None)
        artifacts.pop(sid, None)
    state["subtask_findings"] = findings
    state["task_packets"] = packets
    state["worker_artifacts"] = artifacts

    raw_mem = dict(state.get("execution_memory") or {})
    if raw_mem:
        steps = dict(raw_mem.get("steps") or {})
        for sid in drop_set:
            steps.pop(sid, None)
        raw_mem["steps"] = steps
        raw_mem["execution_order"] = [
            sid for sid in (raw_mem.get("execution_order") or []) if sid not in drop_set
        ]
        if target_gi >= 0:
            raw_summaries = dict(raw_mem.get("group_summaries") or {})
            raw_mem["group_summaries"] = {
                str(k): v for k, v in raw_summaries.items() if int(k) < target_gi
            }
        state["execution_memory"] = raw_mem

    state["final_answer"] = ""
    state["needs_followup"] = True
    return drop_ids


def load_checkpoint(ckpt_path: str | Path, rerun_from: Optional[str] = None) -> Dict[str, Any]:
    """
    从断点 JSON 恢复完整的 LangGraph 初始 state。

    Args:
        ckpt_path: 断点文件路径（例如 runs/checkpoints/<run>/03_r1_after_ST3.json）
        rerun_from: 可选重跑起点：
            - "" / None：按断点现状接着往后跑（已完成的站与子任务全部 0 Token 跳过）
            - "review_plan"：跳过第 1 站，从第 2 站起重新审查并往下执行
            - "ST3" / "ST4" / ...：跳过它之前所有站与子任务，从该子任务起重新执行
            - "finalize"：跳过第 1~3 站，直接重跑第 4 站终审
    """
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"断点文件不存在：{path}")

    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    state: Dict[str, Any] = {}
    for k in PERSISTED_KEYS:
        if k in raw:
            state[k] = raw[k]
    state["documents"] = _deserialize_documents(raw.get("documents") or [])

    question = str(state.get("question", "")).strip()
    state["messages"] = [HumanMessage(content=question)] if question else []
    state["resumed_from_checkpoint"] = str(path)
    state["resume_stage"] = str((raw.get("_meta") or {}).get("stage", ""))

    rf = (rerun_from or "").strip()
    state["resume_rerun_from"] = rf

    if rf.lower() == "review_plan":
        state["plan_review"] = {}
        state["subtask_findings"] = {}
        state["execution_memory"] = {}
        state["task_packets"] = {}
        state["worker_artifacts"] = {}
        state["documents"] = []
        state["query_history"] = []
        state["final_answer"] = ""
        state["iteration"] = 0
    elif rf.lower() == "finalize":
        state["final_answer"] = ""
        state["needs_followup"] = False
    elif rf and rf.lower() != "parse_claims":
        dropped = _trim_state_from_subtask(state, rf)
        print(f"  ✂️ 断点裁剪：保留 {rf} 之前的成果，清除并重跑：{', '.join(dropped)}")

    return state
