# -*- coding: utf-8 -*-
"""
Pre-execution plan review.

职责：
- 审查 planner 输出的 subtasks / groups 是否存在明显风险
- 补齐缺失约束
- 为后续 worker 构造更明确的执行指导
"""

from __future__ import annotations

import json
import re
from typing import Callable, Dict, List

from langchain_core.messages import AIMessage

from ..checkpoint import save_checkpoint
from ..prompt_loader import load_prompt
from ..state import DeepResearchState


PLAN_REVIEW_PROMPT = load_prompt("orchestration.yaml", "plan_review_prompt")


def _safe_json_obj(text: str) -> Dict:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*\n?", "", t)
    t = re.sub(r"\n?```\s*$", "", t)
    t = t.strip()
    if t.startswith("{") and t.endswith("}"):
        try:
            return json.loads(t)
        except json.JSONDecodeError:
            pass
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        raise ValueError("no json object found")
    return json.loads(m.group(0))


def _serialize_groups(subtasks: List[Dict[str, str]]) -> List[List[str]]:
    return [[str(st.get("id", "")).strip()] for st in subtasks if str(st.get("id", "")).strip()]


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


def make_review_plan_node(llm) -> Callable[[DeepResearchState], DeepResearchState]:
    async def review_plan(state: DeepResearchState) -> DeepResearchState:
        if (
            state.get("resumed_from_checkpoint")
            and state.get("plan_review")
            and str(state.get("resume_rerun_from", "")).lower() not in ("parse_claims", "review_plan")
        ):
            print("\n================ [第 2 站 · 执行前审查 review_plan] ================")
            print("  ⏭️ 断点恢复：沿用存档审查策略与各步专属评分表（0 Token 跳过）")
            return {}

        print("\n================ [第 2 站 · 执行前审查 review_plan] ================")

        question = str(state.get("question", "")).strip()
        brief = dict(state.get("research_brief", {}) or {})
        subtasks = list(state.get("subtasks", []) or [])
        parallel_groups = list(state.get("parallel_groups", []) or [])

        if not subtasks:
            print("[review_plan] 无子任务，跳过。")
            return {"messages": [AIMessage(content="[review_plan] 无子任务，跳过。")]}

        prompt = PLAN_REVIEW_PROMPT.format(
            question=question,
            brief_json=json.dumps(brief, ensure_ascii=False, indent=2),
            subtasks_json=json.dumps(subtasks, ensure_ascii=False, indent=2),
            parallel_groups_json=json.dumps(parallel_groups, ensure_ascii=False),
        )

        plan_review: Dict[str, object] = {
            "assessment": "",
            "plan_ok": True,
            "group_strategy": "keep",
            "missing_constraints": [],
            "global_risks": [],
            "subtask_guidance": [],
        }

        try:
            resp = await llm.ainvoke(prompt)
            obj = _safe_json_obj(str(resp.content).strip())
            plan_review["assessment"] = str(obj.get("assessment", "")).strip()
            plan_review["plan_ok"] = bool(obj.get("plan_ok", True))
            plan_review["group_strategy"] = str(obj.get("group_strategy", "keep")).strip().lower() or "keep"
            plan_review["missing_constraints"] = _dedup_strings(obj.get("missing_constraints", []) or [])
            plan_review["global_risks"] = _dedup_strings(obj.get("global_risks", []) or [])
            raw_guidance = obj.get("subtask_guidance", []) or []
            if isinstance(raw_guidance, list):
                plan_review["subtask_guidance"] = raw_guidance
        except Exception as e:
            print(f"[review_plan] FAILED: {type(e).__name__}: {e}")
            plan_review["assessment"] = "计划审查失败，保留原始规划并继续执行。"

        covered_ids = {
            str(item.get("id", "")).strip()
            for item in (plan_review.get("subtask_guidance", []) or [])
            if isinstance(item, dict)
        }
        fallback_guidance = list(plan_review.get("subtask_guidance", []) or [])
        for st in subtasks:
            st_id = str(st.get("id", "")).strip()
            if not st_id or st_id in covered_ids:
                continue
            fallback_guidance.append({
                "id": st_id,
                "instruction": str(st.get("reason", "")).strip() or str(st.get("title", "")).strip(),
                "context_focus": str(st.get("title", "")).strip(),
                "local_constraints": [],
                "allowed_tools": ["search", "fetch", "compress", "extract", "verify"],
                "budget_hint": "standard",
            })
        plan_review["subtask_guidance"] = fallback_guidance

        updated_brief = dict(brief)
        updated_brief["hard_constraints"] = _dedup_strings(
            [str(x).strip() for x in brief.get("hard_constraints", []) if str(x).strip()]
            + [str(x).strip() for x in plan_review.get("missing_constraints", []) if str(x).strip()]
        )

        updated_groups = parallel_groups
        if plan_review.get("group_strategy") == "serialize":
            updated_groups = _serialize_groups(subtasks)

        assessment = str(plan_review.get("assessment", "")).strip()
        risks = plan_review.get("global_risks", []) or []
        missing = plan_review.get("missing_constraints", []) or []
        strategy = str(plan_review.get("group_strategy", "keep"))
        strategy_zh = "改为串行执行（防隐性依赖风险）" if strategy == "serialize" else "保持原并行分组"
        print(f"  执行策略：{strategy_zh}｜补充约束：{len(missing)} 条｜识别风险：{len(risks)} 项")
        if assessment:
            print(f"  审查结论：{assessment}")
        if missing:
            print("  补充遗漏约束：")
            for idx, m in enumerate(missing, 1):
                print(f"    {idx}. {m}")
        if risks:
            print("  主要风险提示：")
            for idx, r in enumerate(risks, 1):
                print(f"    {idx}. {r}")
        guidance_items = plan_review.get("subtask_guidance", []) or []
        if guidance_items:
            print("  各子任务专属评判标准（按步分卷，全局约束留给第 4 站总验收）：")
            for item in guidance_items:
                if not isinstance(item, dict):
                    continue
                sid = str(item.get("id", "")).strip()
                lcs = [str(x).strip() for x in (item.get("local_constraints", []) or []) if str(x).strip()]
                lc_str = "；".join(lcs) if lcs else "（无额外局部标准，按子任务目标核验）"
                print(f"    • [{sid}] {lc_str}")

        msg = AIMessage(
            content=(
                f"[review_plan] plan_ok={plan_review.get('plan_ok', True)}，"
                f"group_strategy={plan_review.get('group_strategy', 'keep')}，"
                f"补充约束={len(plan_review.get('missing_constraints', []))}。"
            )
        )

        out = {
            "research_brief": updated_brief,
            "parallel_groups": updated_groups,
            "plan_review": plan_review,
            "messages": [msg],
        }
        save_checkpoint("02_after_review_plan", {**dict(state), **out})
        return out

    return review_plan
