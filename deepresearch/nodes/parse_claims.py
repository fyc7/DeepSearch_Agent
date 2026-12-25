"""deepresearch/nodes/parse_claims.py

OAgents 风格子任务拆解：
1) 提炼研究简报（research_brief）
2) 将问题拆解为多个子任务（subtasks），标注依赖关系
3) 计算并行执行组（parallel_groups）
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Callable, Dict, List, Set

from langchain_core.messages import AIMessage, BaseMessage

from ..checkpoint import save_checkpoint
from ..state import DeepResearchState
from ..plan_tips import get_plan_tips, format_tips_for_prompt
from ..prompt_loader import load_prompt


def _is_verbose() -> bool:
    return os.getenv("DEEPRESEARCH_VERBOSE", "0").strip().lower() in ("1", "true", "yes")


async def _ainvoke_with_stream_debug(llm, prompt: str, tag: str = "parse_claims") -> str:
    """
    优先走 astream 流式接收（便于拆分首包等待与生成耗时）；
    默认只输出简洁中文进度，开启 DEEPRESEARCH_VERBOSE=1 时打印原始流文本。
    """
    verbose = _is_verbose()
    t0 = time.perf_counter()
    if verbose:
        print(f"[{tag}] request_sent, prompt_len={len(prompt)}")
    else:
        print("  ▸ 正在调用主模型拆解问题与规划子任务...")

    # 优先尝试流式
    if hasattr(llm, "astream"):
        chunks: List[str] = []
        first_token_at = None
        chunk_count = 0
        try:
            async for chunk in llm.astream(prompt):
                text = str(getattr(chunk, "content", "") or "")
                if not text:
                    continue
                chunk_count += 1
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                    if verbose:
                        print(f"[{tag}] first_token_latency={first_token_at - t0:.2f}s")
                        print(f"[{tag}] stream_start >>>")
                if verbose:
                    print(text, end="", flush=True)
                chunks.append(text)

            if verbose and first_token_at is not None:
                print(f"\n[{tag}] <<< stream_end")
            t1 = time.perf_counter()
            total = t1 - t0
            out_text = "".join(chunks)
            if first_token_at is None:
                print(f"  ⚠️ 未收到流式输出（耗时 {total:.2f}s）")
            else:
                first = first_token_at - t0
                gen = t1 - first_token_at
                print(f"  ✓ 规划模型响应完成（总耗时 {total:.1f}s｜首字 {first:.2f}s｜生成 {gen:.1f}s）")
            return out_text
        except Exception as e:
            print(f"  ⚠️ 流式接收失败，自动切换为普通调用（{type(e).__name__}）")

    # 回退：非流式
    resp = await llm.ainvoke(prompt)
    t1 = time.perf_counter()
    total = t1 - t0
    out = str(getattr(resp, "content", "") or "")
    print(f"  ✓ 规划模型响应完成（非流式，耗时 {total:.1f}s）")
    return out


def _extract_last_user_question(messages: List[BaseMessage]) -> str:
    for m in reversed(messages):
        if getattr(m, "type", "") == "human":
            return str(m.content).strip()
    return str(messages[-1].content).strip() if messages else ""


def _safe_json_obj(text: str) -> Dict:
    t = text.strip()
    # 去掉 markdown code fence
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


def _fallback_queries(question: str) -> List[str]:
    q = question.strip()
    if not q:
        return ["deep research answer"]
    return [q, f"{q} 官方 资料", f"{q} wikipedia"]


def _compute_parallel_groups(subtasks: List[Dict]) -> List[List[str]]:
    """
    根据 depends_on 拓扑排序，产出并行执行组。
    同一组内的子任务互不依赖，可并行。
    """
    if not subtasks:
        return []

    remaining = {
        st["id"]: set(st.get("depends_on", []))
        for st in subtasks
    }
    groups: List[List[str]] = []

    while remaining:
        # 找出所有依赖已满足（空集）的任务
        ready = [sid for sid, deps in remaining.items() if not deps]
        if not ready:
            # 有环或残留，全部放一组兜底
            ready = list(remaining.keys())
        groups.append(sorted(ready))
        for sid in ready:
            del remaining[sid]
        # 从剩余任务的依赖中移除已完成的
        for deps in remaining.values():
            deps -= set(ready)

    return groups


SUBTASK_PLAN_PROMPT = load_prompt("parse_claims.yaml", "subtask_plan_prompt")


def make_parse_claims_node(llm) -> Callable[[DeepResearchState], DeepResearchState]:
    async def parse_claims(state: DeepResearchState) -> DeepResearchState:
        if (
            state.get("resumed_from_checkpoint")
            and state.get("subtasks")
            and str(state.get("resume_rerun_from", "")).lower() != "parse_claims"
        ):
            print("\n================ [第 1 站 · 问题拆解 parse_claims] ================")
            print(f"  ⏭️ 断点恢复：沿用存档拆解结果（{len(state.get('subtasks', []))} 个子任务，0 Token 跳过）")
            return {}

        print("\n================ [第 1 站 · 问题拆解 parse_claims] ================")
        question = state.get("question") or _extract_last_user_question(state.get("messages", []))

        # OAgents Plan Tips：根据问题特征注入经验规则
        tips = get_plan_tips(question)
        tips_block = format_tips_for_prompt(tips)
        if tips_block:
            tips_block = "\n\n" + tips_block + "\n"
        else:
            tips_block = ""
        print(f"  问题长度：{len(question)} 字｜命中规划经验：{len(tips)} 条")

        prompt = SUBTASK_PLAN_PROMPT.format(
            question=question,
            tips_block=tips_block,
        )

        try:
            raw = await _ainvoke_with_stream_debug(llm, prompt, tag="parse_claims")
            obj = _safe_json_obj(raw)
        except Exception as e:
            print(f"  ⚠️ 规划 JSON 解析失败，将退化为单子任务（{type(e).__name__}: {e}）")
            obj = {}

        # ── 解析子任务（不含 queries，查询在执行阶段生成） ──
        raw_subtasks = obj.get("subtasks", [])
        subtasks: List[Dict] = []

        for st in raw_subtasks:
            if not isinstance(st, dict):
                continue
            st_id = str(st.get("id", f"ST{len(subtasks)+1}")).strip()
            title = str(st.get("title", "")).strip()
            reason = str(st.get("reason", "")).strip()
            depends_on = [str(d).strip() for d in st.get("depends_on", []) if str(d).strip()]

            subtasks.append({
                "id": st_id,
                "title": title,
                "reason": reason,
                "queries": [],  # 查询延迟到执行阶段生成
                "depends_on": depends_on,
                "guess_answer": str(st.get("guess_answer", "")).strip(),
            })

        # 兜底：如果没解析出子任务，创建单一子任务
        if not subtasks:
            subtasks = [{
                "id": "ST1",
                "title": question[:80],
                "reason": "直接搜索回答",
                "queries": [],
                "depends_on": [],
            }]

        # 计算并行组
        parallel_groups = _compute_parallel_groups(subtasks)

        # 研究简报
        brief = {
            "objective": str(obj.get("objective", "根据证据回答用户问题")).strip(),
            "answer_format": str(obj.get("answer_format", "简洁文本答案")).strip(),
            "problem_type": str(obj.get("problem_type", "entity_chain")).strip(),
            "hard_constraints": [str(x).strip() for x in obj.get("hard_constraints", []) if str(x).strip()],
            "key_entities": [str(x).strip() for x in obj.get("key_entities", []) if str(x).strip()],
            "done_criteria": [str(x).strip() for x in obj.get("done_criteria", []) if str(x).strip()],
        }

        # 打印人类友好的规划摘要
        layers_str = " → ".join(f"[{' + '.join(g)}]" for g in parallel_groups)
        print(f"  题型判断：{brief.get('problem_type', 'unknown')}｜期望答案：{brief.get('answer_format', '')}")
        print(f"  拆解结果：共 {len(subtasks)} 个子任务，分 {len(parallel_groups)} 层执行：{layers_str}")
        if brief.get("hard_constraints"):
            print(f"  硬约束清单（{len(brief['hard_constraints'])} 条）：")
            for idx, c in enumerate(brief["hard_constraints"], 1):
                print(f"    {idx}. {c}")
        print("  子任务明细：")
        for st in subtasks:
            deps = st["depends_on"]
            dep_label = "、".join(deps) if deps else "无"
            guess = st.get("guess_answer", "")
            print(f"    • [{st['id']}] {st['title']}（依赖：{dep_label}）")
            if guess:
                print(f"      初步猜测：{guess}")

        progress_msg = AIMessage(
            content=f"[plan] 拆解为 {len(subtasks)} 个子任务，"
                    f"并行组 {len(parallel_groups)} 层。"
                    f"查询将在执行阶段根据上下文动态生成。"
        )

        out = {
            "question": question,
            "research_brief": brief,
            "plan_review": {},
            "subtasks": subtasks,
            "parallel_groups": parallel_groups,
            "subtask_findings": {},
            "documents": [],
            "execution_memory": {},
            "task_packets": {},
            "worker_artifacts": {},
            "queries": [],
            "query_history": [],
            "research_gaps": [],
            "final_answer": "",
            "needs_followup": True,
            "iteration": 0,
            "max_iterations": int(state.get("max_iterations", 4)),
            "messages": [progress_msg],
        }
        save_checkpoint("01_after_parse_claims", out)
        return out

    return parse_claims
