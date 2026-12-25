# -*- coding: utf-8 -*-
"""
Pre-execution plan review (Plus 主模型 + 约束三轮原题溯源内检).

职责：
- 使用 Plus 主模型审查 planner 输出的 subtasks / groups 是否存在明显风险
- 补齐缺失约束并为每个子任务构造执行指导
- 对所有候选硬约束执行 3 轮原题字面溯源内检（Loop）与 4 档置信度打标
  （确信 / 大概率 / 不确定 / 无依据），仅保留“大概率”及以上的约束进入下游
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Dict, List, Tuple

from langchain_core.messages import AIMessage

from ..prompt_loader import load_prompt
from ..state import DeepResearchState


PLAN_REVIEW_PROMPT = load_prompt("orchestration.yaml", "plan_review_prompt")
CONSTRAINT_AUDIT_PROMPT = load_prompt("orchestration.yaml", "constraint_audit_prompt")

ALLOWED_LABELS = ("确信", "大概率", "不确定", "无依据")
KEEP_LABELS = ("确信", "大概率")
LABEL_RANK = {"确信": 3, "大概率": 2, "不确定": 1, "无依据": 0}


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


def _strip_label_prefix(text: str) -> str:
    return re.sub(r"^\[(确信|大概率|不确定|无依据)\]\s*", "", str(text or "").strip()).strip()


def _normalize_label(raw_label: str) -> str:
    s = str(raw_label or "").strip()
    if s in ALLOWED_LABELS:
        return s
    if "确信" in s or "确定" in s or "high" in s.lower():
        return "确信"
    if "大概率" in s or "高概率" in s or "likely" in s.lower():
        return "大概率"
    if "无依据" in s or "编造" in s or "幻觉" in s or "none" in s.lower():
        return "无依据"
    return "不确定"


def _normalize_for_match(text: str) -> str:
    return re.sub(r"[\s\"'“”‘’「」『』《》【】()（）\[\],，。、：:；;！？!?·\-—_]+", "", str(text or "")).lower()


def _quote_matches_question(source_quote: str, question: str) -> bool:
    """程序级字面核验：检查模型摘录的原题证据是否真实出现在原始题干中。"""
    q_raw = str(question or "").strip()
    s_raw = str(source_quote or "").strip()
    if not q_raw or not s_raw:
        return False

    q_norm = _normalize_for_match(q_raw)
    # 支持用省略号、分号或竖线分隔的多段摘录
    parts = [p.strip() for p in re.split(r"(?:\.{2,}|…+|[;；|｜\n]+)", s_raw) if p.strip()]
    if not parts:
        return False

    matched_chars = 0
    for part in parts:
        p_norm = _normalize_for_match(part)
        if len(p_norm) < 2:
            continue
        if p_norm not in q_norm:
            return False
        matched_chars += len(p_norm)
    return matched_chars >= 4


def _get_model_name(llm) -> str:
    return str(
        getattr(llm, "model_name", None)
        or getattr(llm, "model", None)
        or type(llm).__name__
    )


async def _audit_constraints_with_loop(
    llm,
    question: str,
    stage1_constraints: List[str],
    stage2_constraints: List[str],
    audit_rounds: int = 3,
) -> Dict[str, Any]:
    """
    使用 Plus 主模型对候选约束执行 N 轮（默认 3 轮）原题溯源内检：
    - 每轮要求逐条从原始题干逐字取证（source_quote）并打上 4 档置信度标签
    - 叠加程序级字面核验，防止模型伪造原题引文
    - 最终仅保留「大概率」及以上（确信 / 大概率）的约束
    """
    candidates: List[Dict[str, Any]] = []
    seen_texts = set()
    for origin, raw_list in (("第1站", stage1_constraints), ("第2站补充", stage2_constraints)):
        for raw in raw_list:
            cleaned = _strip_label_prefix(raw)
            if not cleaned or cleaned in seen_texts:
                continue
            seen_texts.add(cleaned)
            candidates.append({
                "id": len(candidates) + 1,
                "origin": origin,
                "constraint": cleaned,
                "source_quote": "",
                "confidence_label": "待检",
                "quote_verified": None,
                "audit_note": "",
            })

    if not candidates:
        return {
            "rounds": 0,
            "model": _get_model_name(llm),
            "kept": [],
            "dropped": [],
            "round_history": [],
        }

    total_rounds = max(1, int(audit_rounds))
    current_items = candidates
    round_history: List[Dict[str, Any]] = []

    for round_idx in range(1, total_rounds + 1):
        prompt = CONSTRAINT_AUDIT_PROMPT.format(
            question=question,
            round_idx=round_idx,
            total_rounds=total_rounds,
            constraints_json=json.dumps(current_items, ensure_ascii=False, indent=2),
        )

        prev_by_id = {int(item["id"]): item for item in current_items}
        next_items: List[Dict[str, Any]] = []
        changes: List[str] = []

        try:
            resp = await llm.ainvoke(prompt)
            obj = _safe_json_obj(str(resp.content).strip())
            raw_audited = obj.get("audited_constraints", []) or []
            if not isinstance(raw_audited, list) or not raw_audited:
                raise ValueError("empty audited_constraints")

            audited_by_id: Dict[int, Dict[str, Any]] = {}
            for idx, entry in enumerate(raw_audited, 1):
                if not isinstance(entry, dict):
                    continue
                eid = int(entry.get("id", idx)) if str(entry.get("id", "")).isdigit() else idx
                audited_by_id[eid] = entry

            for item in current_items:
                cid = int(item["id"])
                entry = audited_by_id.get(cid)
                if not entry:
                    next_items.append(item)
                    continue
                new_text = _strip_label_prefix(entry.get("constraint", item["constraint"])) or item["constraint"]
                quote = str(entry.get("source_quote", "")).strip()
                label = _normalize_label(entry.get("confidence_label", "不确定"))
                note = str(entry.get("audit_note", "")).strip()
                verified = _quote_matches_question(quote, question)

                if not verified and label in KEEP_LABELS:
                    note = (note + "；" if note else "") + "⚠️ 程序核验：source_quote 未在原题中逐字命中，下轮须复核"

                prev_label = item.get("confidence_label", "待检")
                if prev_label != "待检" and prev_label != label:
                    changes.append(f"#{cid} {prev_label}→{label}（{new_text[:28]}）")

                next_items.append({
                    "id": cid,
                    "origin": str(entry.get("origin", item["origin"])).strip() or item["origin"],
                    "constraint": new_text,
                    "source_quote": quote,
                    "confidence_label": label,
                    "quote_verified": verified,
                    "audit_note": note,
                })
        except Exception as e:
            print(f"    ⚠️ 第 {round_idx}/{total_rounds} 轮约束内检调用异常（{type(e).__name__}: {str(e)[:80]}），沿用上轮结果")
            next_items = current_items

        current_items = next_items
        counts = {lbl: sum(1 for x in current_items if x.get("confidence_label") == lbl) for lbl in ALLOWED_LABELS}
        verified_cnt = sum(1 for x in current_items if x.get("quote_verified"))
        print(
            f"    🔍 约束原题溯源内检 第 {round_idx}/{total_rounds} 轮："
            f"确信 {counts['确信']}｜大概率 {counts['大概率']}｜不确定 {counts['不确定']}｜无依据 {counts['无依据']}"
            f"（原题逐字命中 {verified_cnt}/{len(current_items)}）"
        )
        if changes:
            print(f"       本轮标签变动：{'；'.join(changes[:5])}")

        round_history.append({
            "round": round_idx,
            "counts": counts,
            "quote_verified_count": verified_cnt,
            "changes": changes,
        })

    # 终轮程序硬兜底：3 轮内检后仍无法在原题逐字命中证据的，自动降级，不允许浑水摸鱼进入下游
    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    seen_kept: Dict[str, int] = {}

    for item in current_items:
        label = item.get("confidence_label", "不确定")
        verified = bool(item.get("quote_verified"))
        note = str(item.get("audit_note", "")).strip()

        if label in KEEP_LABELS and not verified:
            label = "不确定"
            note = (note + "；" if note else "") + "3 轮内检后仍未能在原题逐字找到证据，程序自动降级剔除"
            item = {**item, "confidence_label": label, "audit_note": note}

        if label in KEEP_LABELS:
            norm_key = _normalize_for_match(item["constraint"])
            if norm_key in seen_kept:
                prev_idx = seen_kept[norm_key]
                if LABEL_RANK.get(label, 0) > LABEL_RANK.get(kept[prev_idx]["confidence_label"], 0):
                    kept[prev_idx] = item
                else:
                    dropped.append({**item, "confidence_label": "无依据", "audit_note": "与已保留约束重复，去重合并"})
            else:
                seen_kept[norm_key] = len(kept)
                kept.append(item)
        else:
            dropped.append(item)

    # 若极端情况下全部被误筛，至少保留原第 1 站可逐字关联的兜底约束，防止下游空转
    if not kept and stage1_constraints:
        for raw in stage1_constraints:
            cleaned = _strip_label_prefix(raw)
            if cleaned:
                kept.append({
                    "id": len(kept) + 1,
                    "origin": "第1站兜底",
                    "constraint": cleaned,
                    "source_quote": "",
                    "confidence_label": "大概率",
                    "quote_verified": False,
                    "audit_note": "全部候选均未通过阈值，回退保留第1站原始约束防空转",
                })

    return {
        "rounds": total_rounds,
        "model": _get_model_name(llm),
        "kept": kept,
        "dropped": dropped,
        "round_history": round_history,
    }


def make_review_plan_node(llm) -> Callable[[DeepResearchState], DeepResearchState]:
    async def review_plan(state: DeepResearchState) -> DeepResearchState:
        model_name = _get_model_name(llm)
        print("\n================ [第 2 站 · 执行前审查 review_plan] ================")
        print(f"  审查模型：Plus 主模型（{model_name}）")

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

        plan_review: Dict[str, Any] = {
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
            print(f"  ⚠️ 计划初审调用失败（{type(e).__name__}: {str(e)[:100]}），保留原始规划继续内检")
            plan_review["assessment"] = "计划初审失败，保留原始规划并继续执行。"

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

        assessment = str(plan_review.get("assessment", "")).strip()
        risks = plan_review.get("global_risks", []) or []
        raw_missing = plan_review.get("missing_constraints", []) or []
        strategy = str(plan_review.get("group_strategy", "keep"))
        strategy_zh = "改为串行执行（防隐性依赖风险）" if strategy == "serialize" else "保持原并行分组"
        print(f"  执行策略：{strategy_zh}｜待检约束：{len(brief.get('hard_constraints', []) or [])}（第1站）+ {len(raw_missing)}（第2站补充）｜识别风险：{len(risks)} 项")
        if assessment:
            print(f"  审查结论：{assessment}")
        if risks:
            print("  主要风险提示：")
            for idx, r in enumerate(risks, 1):
                print(f"    {idx}. {r}")

        # ── 约束三轮原题字面溯源内检（Plus 模型 Loop，仅保留「大概率」及以上）──
        audit_rounds = int(os.getenv("REVIEW_CONSTRAINT_AUDIT_ROUNDS", "3"))
        print(f"  ▸ 启动约束原题溯源内检循环（共 {audit_rounds} 轮｜阈值：仅保留「大概率」及以上）...")
        audit_result = await _audit_constraints_with_loop(
            llm=llm,
            question=question,
            stage1_constraints=[str(x).strip() for x in brief.get("hard_constraints", []) if str(x).strip()],
            stage2_constraints=[str(x).strip() for x in raw_missing if str(x).strip()],
            audit_rounds=audit_rounds,
        )
        kept_items = audit_result["kept"]
        dropped_items = audit_result["dropped"]

        labeled_constraints = [
            f"[{item['confidence_label']}] {item['constraint']}"
            for item in kept_items
        ]
        # 同步清理被剔除约束，防止幻觉约束通过 missing_constraints 或 local_constraints 偷渡进下游
        dropped_norms = {_normalize_for_match(d["constraint"]) for d in dropped_items if d.get("constraint")}
        for item in plan_review["subtask_guidance"]:
            if not isinstance(item, dict):
                continue
            locals_raw = item.get("local_constraints", []) or []
            item["local_constraints"] = [
                lc for lc in locals_raw
                if _normalize_for_match(lc) not in dropped_norms
            ]

        plan_review["missing_constraints"] = [
            f"[{item['confidence_label']}] {item['constraint']}"
            for item in kept_items
            if item.get("origin") == "第2站补充"
        ]
        plan_review["constraint_audit"] = audit_result

        updated_brief = dict(brief)
        updated_brief["hard_constraints"] = _dedup_strings(labeled_constraints)
        updated_brief["hard_constraints_labeled"] = kept_items

        updated_groups = parallel_groups
        if plan_review.get("group_strategy") == "serialize":
            updated_groups = _serialize_groups(subtasks)

        print(f"  ✅ 最终保留硬约束（大概率及以上，共 {len(kept_items)} 条）：")
        for idx, item in enumerate(kept_items, 1):
            quote_str = f"｜原题证据：「{item['source_quote']}」" if item.get("source_quote") else ""
            print(f"    {idx}. [{item['confidence_label']}] {item['constraint']} {quote_str}")
        if dropped_items:
            print(f"  🗑️ 内检剔除约束（低于大概率，共 {len(dropped_items)} 条）：")
            for idx, item in enumerate(dropped_items, 1):
                note_str = f"｜原因：{item['audit_note']}" if item.get("audit_note") else ""
                print(f"    {idx}. [{item['confidence_label']}] {item['constraint']} {note_str}")

        msg = AIMessage(
            content=(
                f"[review_plan] model={model_name}，group_strategy={strategy}，"
                f"内检 {audit_rounds} 轮后保留约束 {len(kept_items)} 条、剔除 {len(dropped_items)} 条。"
            )
        )

        return {
            "research_brief": updated_brief,
            "parallel_groups": updated_groups,
            "plan_review": plan_review,
            "messages": [msg],
        }

    return review_plan
