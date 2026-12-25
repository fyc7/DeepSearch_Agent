# -*- coding: utf-8 -*-
"""
Context manager for orchestrator-driven task packets.

目标：
- 为每个 subtask 构造显式的 Task Packet
- 按步切分评判标准：子任务只挂载本步专属 local_constraints，全局 hard_constraints 留给第 4 站 finalize 总验收
- 只传递任务相关的压缩上下文，而不是整个执行历史
- 为 candidate branch 构造干净的“本步专属核验包”，防止拿后序子任务条件提前误杀前序候选
"""

from __future__ import annotations

from typing import Any, Dict, List

from .memory import ExecutionMemory


def _dedup_strings(values: List[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for value in values:
        cleaned = str(value).strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
    return result


def _guidance_for_subtask(plan_review: Dict[str, Any] | None, subtask_id: str) -> Dict[str, Any]:
    if not plan_review:
        return {}
    for item in plan_review.get("subtask_guidance", []) or []:
        if str(item.get("id", "")).strip() == subtask_id:
            return item
    return {}


def _summarize_dependencies(subtask: Dict[str, Any], prev_results: Dict[str, Dict[str, Any]]) -> List[str]:
    lines: List[str] = []
    for dep_id in subtask.get("depends_on", []) or []:
        dep = prev_results.get(dep_id) or {}
        if not isinstance(dep, dict):
            continue
        candidates = [str(c).strip() for c in dep.get("candidates", []) if str(c).strip()]
        evidence = [str(e).strip() for e in dep.get("evidence", []) if str(e).strip()]
        if candidates:
            line = f"[{dep_id}] 候选: {', '.join(candidates[:6])}"
        else:
            line = f"[{dep_id}] 候选: (未确定)"
        if evidence:
            line += f" | 证据: {'; '.join(evidence[:2])}"
        lines.append(line)
    return lines


def build_task_packet(
    question: str,
    brief: Dict[str, Any],
    subtask: Dict[str, Any],
    prev_results: Dict[str, Dict[str, Any]],
    memory: ExecutionMemory | None = None,
    plan_review: Dict[str, Any] | None = None,
    retry_context: str = "",
) -> Dict[str, Any]:
    guidance = _guidance_for_subtask(plan_review, subtask.get("id", ""))
    global_hard_constraints = [str(x).strip() for x in brief.get("hard_constraints", []) if str(x).strip()]
    local_constraints = _dedup_strings([str(x).strip() for x in guidance.get("local_constraints", []) if str(x).strip()])

    # ── 按步分卷：本步只使用专属局部标准；若无局部标准（如 replan 追加的 gap 任务），退回本步自身目标，不灌全题约束 ──
    if local_constraints:
        constraints = local_constraints
        constraints_source = "local_constraints"
    else:
        fallback_goal = str(subtask.get("title", "")).strip()
        constraints = [f"严格核验本子任务目标：{fallback_goal}"] if fallback_goal else []
        constraints_source = "subtask_goal_fallback"

    known_facts = _summarize_dependencies(subtask, prev_results)

    memory_context = ""
    if memory:
        memory_context = memory.to_context_for_subtask(subtask, detail_level="brief")

    curated_context_parts: List[str] = []
    instruction = str(guidance.get("instruction", "")).strip()
    context_focus = str(guidance.get("context_focus", "")).strip()
    if instruction:
        curated_context_parts.append(f"执行指令: {instruction}")
    if context_focus:
        curated_context_parts.append(f"重点线索: {context_focus}")
    if known_facts:
        curated_context_parts.append("依赖事实:\n" + "\n".join(known_facts))
    if constraints:
        curated_context_parts.append("本步专属评判标准:\n" + "\n".join(f"- {c}" for c in constraints))
    if retry_context:
        curated_context_parts.append("重试诊断:\n" + retry_context)
    if memory_context:
        curated_context_parts.append(memory_context)

    budget_hint = str(guidance.get("budget_hint", "standard")).strip().lower()
    if budget_hint == "conservative":
        budget = {"max_queries": 3, "max_docs": 8, "verify_docs": 4}
    else:
        budget = {"max_queries": 5, "max_docs": 8, "verify_docs": 5}

    allowed_tools = guidance.get("allowed_tools") or ["search", "fetch", "compress", "extract", "verify"]

    return {
        "subtask_id": subtask.get("id", ""),
        "goal": subtask.get("title", ""),
        "reason": subtask.get("reason", ""),
        "instruction": instruction or subtask.get("reason", ""),
        "context_focus": context_focus,
        "constraints": constraints,
        "constraints_source": constraints_source,
        "global_constraints_count": len(global_hard_constraints),
        "known_facts": known_facts,
        "curated_context": "\n\n".join([part for part in curated_context_parts if part]),
        "allowed_tools": allowed_tools,
        "budget": budget,
        "model_hint": "flash",
    }


def build_candidate_packet(task_packet: Dict[str, Any], candidate: str) -> Dict[str, Any]:
    """
    为 6.3 核验裁判构造纯净的“本步专属核验包”：
    只给本步目标、本步专属评判标准、以及前序已确认的依赖事实；
    不把全题全局约束塞进来，防止拿后序子任务的条件提前淘汰当前合理候选。
    """
    candidate_constraints = list(task_packet.get("constraints", []) or [])
    known_facts = list(task_packet.get("known_facts", []) or [])
    branch_instruction = (
        f"仅核验候选「{candidate}」是否满足当前子任务本步的专属评判标准。"
        "严禁拿属于后续子任务（下一跳实体或最终目标）的条件来淘汰当前候选！"
    )

    parts: List[str] = [
        branch_instruction,
        f"候选: {candidate}",
        f"当前子任务目标: {task_packet.get('goal', '')}",
    ]
    if known_facts:
        parts.append("前序已确认事实:\n" + "\n".join(known_facts))
    if candidate_constraints:
        parts.append("本步专属评判标准（唯一淘汰标尺）:\n" + "\n".join(f"- {c}" for c in candidate_constraints))

    return {
        "subtask_id": task_packet.get("subtask_id", ""),
        "candidate": candidate,
        "goal": f"{task_packet.get('goal', '')}｜候选核验",
        "instruction": branch_instruction,
        "context_focus": task_packet.get("context_focus", ""),
        "constraints": candidate_constraints,
        "curated_context": "\n\n".join([p for p in parts if p]).strip(),
        "allowed_tools": ["search", "fetch", "compress", "verify"],
        "budget": {
            "max_queries": min(4, int(task_packet.get("budget", {}).get("max_queries", 4))),
            "max_docs": min(5, int(task_packet.get("budget", {}).get("verify_docs", 5))),
        },
        "model_hint": task_packet.get("model_hint", "flash"),
    }
