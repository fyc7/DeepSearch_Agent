"""deepresearch/nodes/execute_subtasks.py

OAgents 风格子任务执行器：
按 parallel_groups 分层并行执行子任务，每个子任务内部走：
  rewriter (用前序 candidates 锚点重写查询)
  → query_optimize (一次 LLM 调用同时 reflect + expand)
  → search
  → fetch
  → extract_structured (提取结构化输出: sub_q, evidence, candidates)
  → self_check (自查反思，不达标则重试)

核心改进：
1. 结构化输出：每个 subtask 输出 (sub_q, evidence, candidates)
2. Rewriter：用前序 candidates 作为锚点替换泛化描述
3. Self-check：每步完成后自查，不达标则用 refined_queries 重试，同时剔除不合格候选
4. 并行执行：同组无依赖 subtask 通过 asyncio.gather 并发执行
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Callable, Dict, List, Set, Tuple

from langchain_core.messages import AIMessage

from ..schemas import Document, SearchResult
from ..prompt_loader import load_prompt
from ..state import DeepResearchState
from .query_optimize import _reflect_and_expand
from ..tools.compress import compress_doc
from ..memory import ExecutionMemory, StepRecord, generate_group_summary
from ..checkpoint import save_checkpoint
from ..context_manager import build_task_packet, build_candidate_packet


# ───────── Prompts ─────────

STRUCTURED_EXTRACTION_PROMPT = load_prompt("execute_subtasks.yaml", "structured_extraction_prompt")
VERIFICATION_QUERY_GEN_PROMPT = load_prompt("execute_subtasks.yaml", "verification_query_gen_prompt")
VERIFY_AND_FILTER_PROMPT = load_prompt("execute_subtasks.yaml", "verify_and_filter_prompt")
FAILURE_REFLECT_PROMPT = load_prompt("execute_subtasks.yaml", "failure_reflect_prompt")
INITIAL_QUERY_GEN_PROMPT = load_prompt("execute_subtasks.yaml", "initial_query_gen_prompt")



# ───────── 题型专属 Query 模板 ─────────

PROBLEM_TYPE_TEMPLATES: Dict[str, str] = {
    "entity_chain": (
        "### entity_chain（多跳实体链）\n"
        "- A（Anchor）：单独用【已知最独特的实体全名】搜索\n"
        "- E（Evidence）：【确切个体名】+【空格】+【目标属性/职位/直接关系名词】\n"
        "- V（Verify）：【待验证候选】+【空格】+【约束条件(如年份/身份)】\n"
        "\n"
        "示例：\n"
        "  A: {具体的机构全名或人名} 创始人\n"
        "  E: {前序查出的孤立实体} {属性名词}\n"
        "  V: {候选孤立实体} {附加约束条件}"
    ),
    "document_lookup": (
        "### document_lookup（文档/论文/定位）\n"
        "- A（Anchor）：【核心论文/文档名】+ pdf/archive/site\n"
        "- E（Evidence）：【文档名】+【空格】+【目标属性如:作者/出处/致谢】\n"
        "- V（Verify）：【文档名】+【约束年份/机构名】\n"
        "\n"
        "示例：\n"
        "  A: \"{具体的论文全称/简称}\" arxiv\n"
        "  E: {前序查出的确切文档名} 章节名词\n"
        "  V: {候选文档名} {核验关键词}"
    ),
    "year_resolution": (
        "### year_resolution（年份查找）\n"
        "- A（Anchor）：【已知核心短句/特定实体】+ 年份\n"
        "- E（Evidence）：【前序推导出的确切年份】+【相关事件核心词】\n"
        "- V（Verify）：【年份候选数字】+【前后置附加约束】\n"
        "\n"
        "示例：\n"
        "  A: {专有事件名} 时间\n"
        "  E: {确认前序的年份数字名} {其他事件关联词}\n"
        "  V: {候选年份} {核验词}"
    ),
    "work_identification": (
        "### work_identification（作品/角色识别）\n"
        "- A（Anchor）：【独特的角色名或单句台词】+ 电影/游戏等载体分类\n"
        "- E（Evidence）：【前序定死的作品名】+ 导演/制作/改编词\n"
        "- V（Verify）：【候选单一作品名】+【附加的时间或平台词】\n"
        "\n"
        "示例：\n"
        "  A: {独一无二角色名} 电视剧\n"
        "  E: {前序找到的确切作品名} 导演\n"
        "  V: {候选独立作品名} {年份等核验}"
    ),
    "science_chain": (
        "### science_chain（科学机制）\n"
        "- A（Anchor）：【核心名词:疾病/药物/分子】+ mechanism/pathway\n"
        "- E（Evidence）：【前序特定生化词】+ 表达/直接下游\n"
        "- V（Verify）：【候选单独蛋白名】+ inhibitor/副作用\n"
        "\n"
        "示例：\n"
        "  A: {孤立蛋白名} pathway\n"
        "  E: {前序具体学名} downstream\n"
        "  V: {候选学名} {临床约束}"
    ),
    "rule_check": (
        "### rule_check（规则/条款）\n"
        "- A（Anchor）：【精确法案名/规定名缩写】+ 条文\n"
        "- E（Evidence）：【特定法案名】+【对象属性/条件名词】\n"
        "- V（Verify）：【具体条款编号】+ 例外\n"
        "\n"
        "示例：\n"
        "  A: {具体精确法案缩写} 法规\n"
        "  E: {特定法案词} 适用范围\n"
        "  V: {条款编号} 豁免条件"
    ),
    "field_extraction": (
        "### field_extraction（字段/数据）\n"
        "- A（Anchor）：【具体统计机构/表单名】+ 年报/数据库\n"
        "- E（Evidence）：【前序定位的确切实体/文档名】+【统计字段名】\n"
        "- V（Verify）：【单独数据候选】+【特定单位】\n"
        "\n"
        "示例：\n"
        "  A: {来源孤立实体名} 年表\n"
        "  E: {确切统计表名} {目标数值指标名}\n"
        "  V: {候选数字} {单位要求}"
    ),
}

# 通用兜底模板（当 problem_type 不在字典中时使用）
_DEFAULT_TYPE_TEMPLATE = (
    "### 通用模板\n"
    "- A（Anchor）：【最核心的具体孤立实体】+【空格】+【指代特征】\n"
    "- E（Evidence）：【已知确切的一跳实体名】+【空格】+【目标关系名词】\n"
    "- V（Verify）：【待验证且单独的答案词】+【核验约束词】\n"
    "\n"
    "示例：\n"
    "  A: {最独一无二实体名词} {特征形容词汇}\n"
    "  E: {前序拿到确切回答名词} {所需关系名词}\n"
    "  V: {提取的一个备选答案词} {核验证交词汇}"
)


def _get_type_template(problem_type: str) -> str:
    """根据 problem_type 获取对应的 query 设计模板。
    
    支持 primary + secondary 格式（如 "entity_chain + year_resolution"）：
    会拼接两个模板。
    """
    if not problem_type:
        return _DEFAULT_TYPE_TEMPLATE

    # 解析可能的 primary + secondary 格式
    parts = [p.strip().lower() for p in re.split(r'[+,;/]', problem_type) if p.strip()]
    
    templates = []
    for part in parts:
        # 尝试精确匹配
        if part in PROBLEM_TYPE_TEMPLATES:
            templates.append(PROBLEM_TYPE_TEMPLATES[part])
        else:
            # 尝试模糊匹配（包含关系）
            matched = False
            for key, tmpl in PROBLEM_TYPE_TEMPLATES.items():
                if part in key or key in part:
                    templates.append(tmpl)
                    matched = True
                    break
            if not matched:
                templates.append(f"### {part}（未知题型，参考通用策略）\n" + _DEFAULT_TYPE_TEMPLATE)

    if not templates:
        return _DEFAULT_TYPE_TEMPLATE

    return "\n\n".join(templates)


# ───────── 工具函数 ─────────
 
def _short_url(url: str, max_len: int = 72) -> str:
    u = (url or "").strip()
    if len(u) <= max_len:
        return u
    return u[:max_len] + "..."


def _short_err(exc: Exception) -> str:
    name = type(exc).__name__
    msg = str(exc).splitlines()[0].strip() if str(exc) else ""
    m_code = re.search(r"'\d{3} [^']+'", msg)
    if m_code:
        return f"{name} ({m_code.group(0).strip(chr(39))})"
    return f"{name}: {msg[:80]}" if msg else name


def _dedup_queries(queries: List[str], history: Set[str]) -> List[str]:
    """去重 + 排除已搜索过的。"""
    seen: Set[str] = set()
    result: List[str] = []
    for q in queries:
        q_clean = q.strip()
        q_norm = q_clean.lower()
        if not q_clean or q_norm in seen or q_norm in history:
            continue
        seen.add(q_norm)
        result.append(q_clean)
    return result


def _dedup_strings(values: List[str]) -> List[str]:
    """保持顺序去重，常用于 candidates / sources / reasons。"""
    seen: Set[str] = set()
    result: List[str] = []
    for value in values:
        cleaned = str(value).strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
    return result


def _extend_unique_docs(target: List[Document], new_docs: List[Document], seen_urls: Set[str]) -> None:
    """按 URL 去重合并文档，避免候选分支回灌时出现重复文档。"""
    for doc in new_docs:
        url = getattr(doc, "url", None)
        if url:
            if url in seen_urls:
                continue
            seen_urls.add(url)
        target.append(doc)


def _safe_json_obj(text: str) -> Dict:
    """从 LLM 输出中提取 JSON 对象。"""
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


def _build_deps_context(subtask: Dict, prev_results: Dict[str, Dict]) -> str:
    """构建依赖上下文字符串（用于传给提取函数），包含候选答案。"""
    deps = subtask.get("depends_on", [])
    if not deps or not prev_results:
        return ""
    parts = []
    for dep_id in deps:
        if dep_id in prev_results:
            r = prev_results[dep_id]
            if isinstance(r, dict):
                candidates = r.get('candidates', [])
                answer_str = candidates[0] if candidates else '(未知)'
                if len(candidates) > 1:
                    answer_str += f" （其他候选: {', '.join(candidates[1:])}）"
                parts.append(f"[{dep_id}] {r.get('sub_query', '')}: {answer_str}")
            else:
                parts.append(f"[{dep_id}] {str(r)[:200]}")
    if parts:
        return "\n前序子任务结果：\n" + "\n".join(parts)
    return ""


# ───────── 子任务内部流程 ─────────


async def _optimize_queries_for_subtask(
    flash_llm,
    question: str,
    subtask: Dict,
    key_entities: List[str],
    query_history: List[str],
) -> List[str]:
    """
    为单个子任务优化查询（一次 LLM 调用同时完成反思 + 扩展）。
    依赖上下文注入由上层 Rewriter 负责，此函数仅做查询质量优化。
    """
    raw_queries = subtask.get("queries", [])
    if not raw_queries:
        return []

    # 构建子任务聚焦上下文
    st_title = subtask.get("title", "")
    st_reason = subtask.get("reason", "")
    subtask_context = f"{st_title}。{st_reason}" if st_reason else st_title

    # 一次 LLM 调用：反思 + 扩展
    expanded = await _reflect_and_expand(
        flash_llm, subtask_context, raw_queries, key_entities, query_history
    )

    # 不再强行混入 raw_queries，避免重试时受限，完全依赖 optimize 泛化出的新查询
    all_queries = expanded

    # 去重
    deduped = _dedup_queries(all_queries, {q.lower() for q in query_history})
    return deduped[:5]

async def _search_fetch_compress(
    queries: List[str],
    searcher,
    fetcher,
    flash_llm,
    question: str,
    subtask: Dict,
    existing_urls: Set[str],
    max_docs: int = 8,
    per_query_results: int = 3,
) -> Tuple[List[Document], List[str], List[str]]:
    """
    搜索 → 抓取 → 压缩 流水线。
    asyncio.as_completed 实现原子级并发：谁先抓完谁先压缩。
    网络 I/O 和 LLM I/O 完美交叠，互不阻塞。
    Returns: (raw_docs, used_queries, compressed_snippets)
    """
    seen_urls = set(existing_urls)
    candidate_items: List[Tuple[SearchResult, str]] = []  # (search_result, query)

    # Search
    search_errors = 0
    total_search_results = 0
    for query in queries:
        if len(candidate_items) >= max_docs:
            break
        try:
            results: List[SearchResult] = await searcher.search(query)
        except Exception as e:
            search_errors += 1
            print(f"    ⚠️ 搜索出错「{query[:50]}」：{_short_err(e)}")
            continue
        total_search_results += len(results)
        if not results:
            print(f"    · 查询「{query[:50]}」命中 0 条")
        for r in results[:per_query_results]:
            if len(candidate_items) >= max_docs:
                break
            if not r.url or r.url in seen_urls:
                continue
            seen_urls.add(r.url)
            candidate_items.append((r, query))

    print(
        f"    🔎 多源搜索汇总：{len(queries)} 条查询 → 原始命中 {total_search_results} 条"
        f" → 去重截断后入选 {len(candidate_items)}/{max_docs} 页"
        + (f"（出错 {search_errors} 次）" if search_errors else "")
    )
    for idx, (result, query) in enumerate(candidate_items[:6], 1):
        title = (result.title or "无标题").strip().replace("\n", " ")
        print(
            f"      [{idx}] {title[:55]}  |  {_short_url(result.url or '', 60)}"
            f"  （词：{query[:30]}）"
        )

    if not candidate_items:
        return [], queries, []


    # ── Fetch → Compress 流水线（含空壳补强与搜索引擎摘要兜底）──
    fetch_timeout_s = 45.0

    def _clean_search_snippet(raw_snippet: str) -> str:
        return re.sub(r"^\[[a-zA-Z0-9_-]+\]\s*", "", (raw_snippet or "").strip()).strip()

    async def _fetch_then_compress(result: SearchResult, query: str):
        """原子级流水线：fetch → (空壳补全 / 失败摘要兜底) → compress"""
        url = (result.url or "").strip()
        sr_title = (result.title or "").strip().replace("\n", " ")
        sr_snippet = _clean_search_snippet(result.snippet or "")
        doc: Document | None = None
        used_snippet_fallback = False
        err_label = ""

        try:
            async def _call_fetch():
                try:
                    return await fetcher.fetch(url, query=query)
                except TypeError:
                    return await fetcher.fetch(url)
            doc = await asyncio.wait_for(_call_fetch(), timeout=fetch_timeout_s)
        except asyncio.TimeoutError:
            err_label = f"超时 >{fetch_timeout_s:.0f}s"
            print(f"    ⚠️ 抓取超时（>{fetch_timeout_s:.0f}s）：{_short_url(url, 64)}")
        except Exception as e:
            err_label = _short_err(e)
            print(f"    ⚠️ 抓取失败：{_short_url(url, 64)} → {err_label}")

        # 1) 抓取失败/超时：若搜索引擎自带实质摘要，用标题+摘要兜底，不白扔高价值线索
        if doc is None:
            if len(sr_snippet) >= 25:
                used_snippet_fallback = True
                doc = Document(
                    url=url,
                    title=sr_title or url,
                    content=f"【搜索摘要兜底（原页抓取失败：{err_label}）】\n标题：{sr_title}\n摘要：{sr_snippet}",
                )
                print(f"      ↪ 启用搜索摘要兜底（{len(sr_snippet)} 字）：{sr_title[:45]}")
            else:
                return None, None, False
        else:
            # 2) JS 空壳/超短页补强：正文过短时拼入搜索引擎索引的标题与摘要
            body = (doc.content or "").strip()
            if len(body) < 180 and (sr_title or len(sr_snippet) >= 20):
                used_snippet_fallback = True
                enriched = (
                    f"【搜索索引标题与摘要补全（原页正文仅 {len(body)} 字，疑为 JS 动态页）】\n"
                    f"标题：{sr_title}\n摘要：{sr_snippet}\n\n【网页抓取正文】\n{body}"
                ).strip()
                doc = Document(url=doc.url, title=sr_title or doc.title, content=enriched)
                print(f"      ↪ 检测到短空壳页（{len(body)} 字），已拼入搜索标题与摘要补全：{sr_title[:45]}")

        # 紧跟 fetch，立刻压缩
        snippet = await compress_doc(flash_llm, question, subtask, doc)
        return doc, snippet, used_snippet_fallback

    raw_docs: List[Document] = []
    snippets: List[str] = []
    failures = 0
    fallback_hits = 0
    tasks = [asyncio.create_task(_fetch_then_compress(result, q)) for result, q in candidate_items]
    for fut in asyncio.as_completed(tasks):
        doc, snippet, used_fb = await fut
        if doc is not None:
            raw_docs.append(doc)
            if used_fb:
                fallback_hits += 1
            if snippet:
                snippets.append(snippet)
        else:
            failures += 1
        if len(raw_docs) >= max_docs:
            break

    # 取消剩余未完成任务
    for t in tasks:
        if not t.done():
            t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)

    print(
        f"    📄 抓取与压缩流水线：成功取得 {len(raw_docs)}/{len(candidate_items)} 页"
        + (f"（含摘要补全/兜底 {fallback_hits} 页）" if fallback_hits else "")
        + (f"（失败 {failures} 页）" if failures else "")
        + f" → Flash 压缩保留 {len(snippets)} 条有效片段"
    )

    return raw_docs, queries, snippets


async def _generate_queries(
    flash_llm,
    question: str,
    subtask: Dict,
    prev_results: Dict[str, Dict],
    brief: Dict | None = None,
    task_packet: Dict[str, Any] | None = None,
    retry_context: str = "",
) -> List[str]:
    """
    统一 query 生成入口（始终使用 INITIAL_QUERY_GEN_PROMPT）。

    无论是否有前序依赖，都走同一套 prompt：
    - dependency_context 由 _build_deps_context 构建（有依赖时带 candidates）
    - retry_context 由 self_check 失败后注入（上轮诊断 + 失败经验）
    - 题型模板由 _get_type_template 按 problem_type 选取
    """
    brief = brief or {}
    problem_type = brief.get("problem_type", "entity_chain")
    packet_constraints = list((task_packet or {}).get("constraints", []) or [])
    hard_constraints = _dedup_strings(list(brief.get("hard_constraints", []) or []) + packet_constraints)
    answer_format = brief.get("answer_format", "简洁文本答案")

    # ── 构建依赖上下文 ──
    dependency_context = (
        (task_packet or {}).get("curated_context", "")
        or _build_deps_context(subtask, prev_results)
        or "（无前序结果）"
    )

    # ── 构建 prompt ──
    type_template = _get_type_template(problem_type)

    # 包装 retry_context：有内容时加标题，无内容时留空
    formatted_retry = ""
    if retry_context:
        formatted_retry = (
            "## ⚠️ 上轮经验反馈（请务必参考，换策略重新检索）\n"
            f"{retry_context}"
        )

    prompt = INITIAL_QUERY_GEN_PROMPT.format(
        question=question,
        subtask_id=subtask["id"],
        subtask_title=subtask.get("title", ""),
        subtask_reason=subtask.get("reason", ""),
        dependency_context=dependency_context,
        hard_constraints="、".join(hard_constraints) if hard_constraints else "（无）",
        answer_format=answer_format,
        problem_type=problem_type,
        type_specific_templates=type_template,
        retry_context=formatted_retry,
    )

    try:
        resp = await flash_llm.ainvoke(prompt)
        lines = [ln.strip().lstrip("- ·•0123456789.)") for ln in str(resp.content).split("\n") if ln.strip()]
        # 剥掉 A/E/V 标签
        cleaned = []
        for q in lines:
            q_clean = re.sub(r'^[AEV][：:]\s*', '', q).strip()
            if q_clean and len(q_clean) > 3:
                cleaned.append(q_clean)
        queries = cleaned if cleaned else [q for q in lines if len(q) > 3]
        max_queries = int((task_packet or {}).get("budget", {}).get("max_queries", 5))
        queries = queries[:max_queries]
        if queries:
            return queries
    except Exception as e:
        print(f"  [{subtask['id']}] ⚠️ 查询生成失败，使用标题兜底：{_short_err(e)}")

    # 兜底
    return [subtask.get("title", question[:60])]


async def _extract_structured_findings(
    flash_llm,
    question: str,
    subtask: Dict,
    snippets: List[str],
    chain_memory: str = "",
) -> Dict:
    """
    用 LLM 从压缩片段中提取结构化发现：{sub_query, evidence, candidates, confidence, sources, reasoning_trace}。
    """
    if not snippets:
        return {
            "sub_query": subtask.get("title", ""),
            "evidence": [],
            "candidates": [],
            "confidence": 0.0,
            "sources": [],
            "reasoning_trace": "",
        }

    docs_text = "\n\n".join(f"[D{i}] {s}" for i, s in enumerate(snippets, 1))
    prompt = STRUCTURED_EXTRACTION_PROMPT.format(
        question=question,
        subtask_id=subtask["id"],
        subtask_title=subtask.get("title", ""),
        subtask_reason=subtask.get("reason", ""),
        chain_memory=chain_memory,
        docs_text=docs_text,
    )

    try:
        resp = await flash_llm.ainvoke(prompt)
        raw = str(resp.content).strip()
        obj = _safe_json_obj(raw)
        candidates = [str(c).strip() for c in obj.get("candidates", []) if str(c).strip()]
        # 兼容：如果 LLM 还是输出了 sub_answer，将其插入 candidates 开头
        legacy_answer = str(obj.get("sub_answer", "")).strip()
        if legacy_answer and legacy_answer not in candidates:
            candidates.insert(0, legacy_answer)
        reasoning_trace = str(obj.get("reasoning_trace", "")).strip()
        return {
            "sub_query": str(obj.get("sub_query", subtask.get("title", ""))).strip(),
            "evidence": [str(e).strip() for e in obj.get("evidence", []) if str(e).strip()],
            "candidates": candidates,
            "confidence": min(1.0, max(0.0, float(obj.get("confidence", 0.0)))),
            "sources": [str(s).strip() for s in obj.get("sources", []) if str(s).strip()],
            "reasoning_trace": reasoning_trace,
        }
    except Exception as e:
        print(f"  [{subtask['id']}] extract_structured failed: {e}")
        return {
            "sub_query": subtask.get("title", ""),
            "evidence": [],
            "candidates": [],
            "confidence": 0.0,
            "sources": [],
            "reasoning_trace": "",
        }


async def _generate_verification_queries(flash_llm, question: str, subtask: Dict, candidates: List[str]) -> List[str]:
    cands_str = ", ".join(candidates)
    prompt = VERIFICATION_QUERY_GEN_PROMPT.format(
        question=question,
        subtask_title=subtask.get("title", ""),
        candidates=cands_str
    )
    try:
        resp = await flash_llm.ainvoke(prompt)
        obj = _safe_json_obj(str(resp.content).strip())
        raw_qs = obj.get("verify_queries", [])
        # flatten: LLM 有时会返回嵌套数组或把列表序列化成字符串
        flat_qs: List[str] = []
        for q in raw_qs:
            if isinstance(q, list):
                flat_qs.extend([str(x).strip() for x in q if str(x).strip()])
            else:
                s = str(q).strip()
                # 检测是否是 "['a', 'b']" 这种字符串化的列表
                if s.startswith("[") and s.endswith("]"):
                    try:
                        inner = json.loads(s.replace("'", '"'))
                        if isinstance(inner, list):
                            flat_qs.extend([str(x).strip() for x in inner if str(x).strip()])
                            continue
                    except (json.JSONDecodeError, ValueError):
                        pass
                if s:
                    flat_qs.append(s)
        return _dedup_strings(flat_qs)
    except Exception as e:
        print(f"  [{subtask['id']}] verification_query_gen error: {e}")
        fallback_queries: List[str] = []
        for candidate in candidates:
            fallback_queries.extend([
                f"{candidate} 百度百科",
                f"{candidate} wikipedia",
            ])
        return _dedup_strings(fallback_queries)

async def _verify_and_filter_candidates(
    flash_llm,
    question: str,
    subtask: Dict,
    candidates: List[str],
    verify_snippets: List[str],
) -> Tuple[List[str], List[str], str, str]:
    evidence_text = "\n\n".join(f"[V{i}] {s}" for i, s in enumerate(verify_snippets, 1))
    if not evidence_text:
        evidence_text = "（二次检索未获取到有效文档内容）"
    prompt = VERIFY_AND_FILTER_PROMPT.format(
        subtask_title=subtask.get("title", ""),
        subtask_reason=subtask.get("reason", ""),
        candidates=", ".join(candidates),
        verify_evidence=evidence_text,
    )
    try:
        resp = await flash_llm.ainvoke(prompt)
        obj = _safe_json_obj(str(resp.content).strip())
        analysis = str(obj.get("analysis", "")).strip()
        passed = [str(x).strip() for x in obj.get("passed_candidates", [])]
        rejected = [str(x).strip() for x in obj.get("rejected_candidates", [])]
        reason = str(obj.get("discard_reason", ""))
        
        # 兜底：只允许留下与原候选对应（含附加 [别名：...] 扩展）的结果，以免发散产生臆想实体
        def _matches_orig(cand_out: str, orig: str) -> bool:
            if cand_out in orig or orig in cand_out:
                return True
            core_orig = re.split(r"[（(\[【：:]", orig)[0].strip()
            return bool(core_orig and len(core_orig) >= 2 and core_orig in cand_out)

        final_passed = [c for c in passed if any(_matches_orig(c, orig) for orig in candidates)]
        if passed and not final_passed:
            final_passed = passed  # 若严格匹配挂了，宽松保留
            
        return final_passed, rejected, reason, analysis
    except Exception as e:
        print(f"  [{subtask['id']}] verify_and_filter error: {e}")
        return candidates, [], f"过滤报错跳过:{e}", ""


def _build_candidate_branch_subtask(
    subtask: Dict,
    candidate: str,
    branch_index: int,
    candidate_packet: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """为候选分支构造独立子任务上下文，避免压缩与裁决阶段串线。"""
    branch_subtask = dict(subtask)
    branch_subtask["id"] = f"{subtask.get('id', 'ST')}.C{branch_index}"
    title = subtask.get("title", "").strip()
    reason = subtask.get("reason", "").strip()
    branch_subtask["title"] = f"{title}｜候选核验：{candidate}" if title else f"候选核验：{candidate}"
    branch_hint = f"当前分支只验证候选「{candidate}」是否满足该子任务要求。"
    packet_context = str((candidate_packet or {}).get("curated_context", "")).strip()
    if packet_context:
        branch_hint = f"{branch_hint}\n{packet_context}"
    branch_subtask["reason"] = f"{reason}\n{branch_hint}".strip() if reason else branch_hint
    return branch_subtask


async def _verify_candidate_branch(
    flash_llm,
    question: str,
    subtask: Dict,
    candidate: str,
    branch_index: int,
    task_packet: Dict[str, Any] | None,
    searcher,
    fetcher,
    max_docs: int = 5,
    per_query_results: int = 2,
) -> Dict[str, Any]:
    """
    单候选独立验证分支：
    query 生成、search/fetch/compress、裁决全部在本分支内闭环完成。
    """
    candidate_packet = build_candidate_packet(task_packet or {}, candidate)
    branch_subtask = _build_candidate_branch_subtask(subtask, candidate, branch_index, candidate_packet)

    generated_queries = await _generate_verification_queries(
        flash_llm, question, branch_subtask, [candidate]
    )
    branch_queries = _dedup_strings(generated_queries)[: int(candidate_packet.get("budget", {}).get("max_queries", 4))]
    print(f"    🔍 独立核验分支 [{branch_subtask['id']}] 候选「{candidate}」")
    print(f"       验证词（{len(branch_queries)} 条，不共享已见 URL）：{' ｜ '.join(branch_queries)}")

    # 候选分支不与其他候选共享 existing_urls，避免 URL 被先到先得地“抢走”。
    branch_docs, branch_used_qs, branch_snippets = await _search_fetch_compress(
        branch_queries,
        searcher,
        fetcher,
        flash_llm,
        question,
        branch_subtask,
        set(),
        max_docs=int(candidate_packet.get("budget", {}).get("max_docs", max_docs)),
        per_query_results=per_query_results,
    )
    passed, rejected, discard_reason, analysis = await _verify_and_filter_candidates(
        flash_llm, question, branch_subtask, [candidate], branch_snippets
    )
    passed = _dedup_strings(passed)
    rejected = _dedup_strings(rejected)
    branch_sources = _dedup_strings([getattr(doc, "url", "") for doc in branch_docs if getattr(doc, "url", "")])

    verdict_icon = "✅ 保留" if passed else "❌ 剔除"
    print(
        f"       裁决 [{branch_subtask['id']}]：{verdict_icon}（核验抓回 {len(branch_docs)} 页）"
    )
    if analysis:
        print(f"       依据：{analysis}")
    if discard_reason and not passed:
        print(f"       剔除原因：{discard_reason}")

    return {
        "candidate": candidate,
        "queries": branch_queries,
        "used_queries": branch_used_qs,
        "docs": branch_docs,
        "snippets": branch_snippets,
        "passed_candidates": passed,
        "rejected_candidates": rejected,
        "discard_reason": discard_reason,
        "analysis": analysis,
        "sources": branch_sources,
        "task_packet": candidate_packet,
    }


async def _verify_candidates_in_isolation(
    flash_llm,
    question: str,
    subtask: Dict,
    task_packet: Dict[str, Any] | None,
    candidates: List[str],
    searcher,
    fetcher,
) -> Dict[str, Any]:
    """对每个 candidate 启动独立验证分支，最后再融合幸存者与分支推理。"""
    unique_candidates = _dedup_strings(candidates)
    if not unique_candidates:
        return {
            "passed_candidates": [],
            "rejected_candidates": [],
            "discard_reason": "无候选可供分支核验。",
            "branch_details": [],
            "docs": [],
            "used_queries": [],
            "sources": [],
            "reasoning_lines": [],
            "evidence_lines": [],
        }

    branch_tasks = [
        _verify_candidate_branch(
            flash_llm=flash_llm,
            question=question,
            subtask=subtask,
            candidate=candidate,
            branch_index=idx,
            task_packet=task_packet,
            searcher=searcher,
            fetcher=fetcher,
        )
        for idx, candidate in enumerate(unique_candidates, 1)
    ]
    branch_results = await asyncio.gather(*branch_tasks)

    passed_candidates: List[str] = []
    rejected_candidates: List[str] = []
    discard_reasons: List[str] = []
    reasoning_lines: List[str] = []
    evidence_lines: List[str] = []
    merged_docs: List[Document] = []
    merged_doc_urls: Set[str] = set()
    used_queries: List[str] = []
    sources: List[str] = []
    branch_details: List[Dict[str, Any]] = []

    for branch in branch_results:
        _extend_unique_docs(merged_docs, branch.get("docs", []), merged_doc_urls)
        used_queries.extend(branch.get("used_queries", []))

        branch_passed = _dedup_strings(branch.get("passed_candidates", []))
        branch_rejected = _dedup_strings(branch.get("rejected_candidates", []))
        candidate = branch.get("candidate", "")
        analysis = str(branch.get("analysis", "")).strip()
        discard_reason = str(branch.get("discard_reason", "")).strip()
        branch_sources = _dedup_strings(branch.get("sources", []))
        sources.extend(branch_sources)

        if branch_passed:
            passed_candidates.extend(branch_passed)
            outcome = f"保留 {', '.join(branch_passed)}"
            why = analysis or "分支证据与子任务约束一致。"
            reasoning_lines.append(f"[{candidate}] {outcome}。{why}")
            evidence_lines.append(f"分支核验[{candidate}]：{why}")
        else:
            if branch_rejected:
                rejected_candidates.extend(branch_rejected)
            else:
                rejected_candidates.append(candidate)
            why = analysis or discard_reason or "独立分支中未找到足以支持该候选的交叉证据。"
            reasoning_lines.append(f"[{candidate}] 剔除。{why}")

        if discard_reason:
            discard_reasons.append(f"{candidate}: {discard_reason}")

        branch_details.append({
            "candidate": candidate,
            "queries": branch.get("queries", []),
            "passed_candidates": branch_passed,
            "rejected_candidates": branch_rejected,
            "discard_reason": discard_reason,
            "analysis": analysis,
            "sources": branch_sources,
        })

    return {
        "passed_candidates": _dedup_strings(passed_candidates),
        "rejected_candidates": _dedup_strings(rejected_candidates),
        "discard_reason": "；".join(_dedup_strings(discard_reasons)),
        "branch_details": branch_details,
        "docs": merged_docs,
        "used_queries": _dedup_strings(used_queries),
        "sources": _dedup_strings(sources),
        "reasoning_lines": reasoning_lines,
        "evidence_lines": _dedup_strings(evidence_lines),
    }

async def _failure_reflect_subtask(
    flash_llm, question: str, subtask: Dict,
    used_queries: List[str], evidence: List[str],
    candidates: List[str], discard_reason: str,
    known_facts_context: str = "",
) -> Tuple[str, str, List[str]]:
    ev_str = "\n".join(f"- {e}" for e in evidence[:10]) or "（无实质证据抽回）"
    facts_str = (known_facts_context or "").strip()[:1500] or "（无前序已确认事实）"
    prompt = FAILURE_REFLECT_PROMPT.format(
        subtask_title=subtask.get("title", ""),
        known_facts=facts_str,
        used_queries=", ".join(used_queries) if used_queries else "（无）",
        evidence=ev_str,
        candidates=", ".join(candidates) if candidates else "（在抽取环节就空手而归）",
        discard_reason=discard_reason or "一无所获导致断索",
    )
    try:
        resp = await flash_llm.ainvoke(prompt)
        obj = _safe_json_obj(str(resp.content).strip())
        reflection = str(obj.get("reflection", ""))
        tactic_advice = str(obj.get("tactic_advice", ""))
        suggested_queries = [str(q).strip() for q in obj.get("suggested_queries", []) if str(q).strip()]
        return reflection, tactic_advice, suggested_queries
    except Exception as e:
        print(f"  [{subtask['id']}] failure_reflect error: {e}")
        return "", "", []


async def _process_one_subtask(
    subtask: Dict,
    question: str,
    key_entities: List[str],
    query_history: List[str],
    prev_results: Dict[str, Dict],
    flash_llm,
    searcher,
    fetcher,
    existing_urls: Set[str],
    max_retries: int = 1,
    brief: Dict | None = None,
    plan_review: Dict | None = None,
    memory: ExecutionMemory | None = None,
    group_index: int = 0,
) -> Tuple[str, List[Document], List[str], Dict, Dict[str, Any], Dict[str, Any]]:
    """
    处理单个子任务完整流程（含 Rewriter + 自查重试）。
    返回 (subtask_id, new_docs, used_queries, structured_result, task_packet, worker_artifact)。
    """
    import time as _time
    _step_start = _time.time()
    
    st_id = subtask["id"]
    
    # ── 预处理 title/reason：扫描全部已完成的前序步骤（不仅限 depends_on），用全部幸存候选替换 [STx] 占位符 ──
    # 防止规划漏标依赖（如 ST4 标题写了 ST2 却只标 depends_on=['ST3']）导致 ST2 原样残留在标题与搜索词中
    resolved_subtask = dict(subtask)
    st_title = resolved_subtask.get("title", "")
    st_reason = resolved_subtask.get("reason", "")
    _invalid = {"未找到相关文档。", "提取失败。", "未执行。", "未生成有效查询。"}
    if prev_results:
        # 按 ID 长度降序，避免 ST10 被 ST1 误匹配
        for dep_id in sorted(prev_results.keys(), key=len, reverse=True):
            if dep_id == st_id:
                continue
            r = prev_results.get(dep_id)
            if not isinstance(r, dict):
                continue
            valid_cands = _dedup_strings([
                str(c).strip() for c in (r.get("candidates") or [])
                if str(c).strip() and str(c).strip() not in _invalid
            ])[:6]
            if valid_cands:
                if len(valid_cands) == 1:
                    rep = valid_cands[0]
                else:
                    rep = "「" + " / ".join(valid_cands) + "」"
                escaped = re.escape(dep_id)
                pattern = rf"(?<![A-Za-z0-9_])(?:\[{escaped}\]|[（(]{escaped}[）)]|{escaped})(?![A-Za-z0-9_])"
                st_title = re.sub(pattern, lambda _m, _r=rep: _r, st_title, flags=re.IGNORECASE)
                st_reason = re.sub(pattern, lambda _m, _r=rep: _r, st_reason, flags=re.IGNORECASE)
    resolved_subtask["title"] = st_title
    resolved_subtask["reason"] = st_reason
    
    print(f"\n  ── 执行子任务 [{st_id}] {resolved_subtask.get('title', '')} ──")

    # ── 注入规划阶段的猜测答案（仅当前子任务的猜测，不泄漏最终答案） ──
    guess_answer = resolved_subtask.get("guess_answer", "")

    all_new_docs: List[Document] = []
    all_new_doc_urls: Set[str] = set()
    all_used_queries: List[str] = []
    all_snippets: List[str] = []
    retry_context: str = ""  # 上轮 self_check 的诊断经验
    last_suggested_queries: List[str] = []  # 上轮 failure_reflect 提出的精准突破查询（如反向别名查询）
    latest_task_packet: Dict[str, Any] = {}
    result: Dict = {
        "sub_query": resolved_subtask.get("title", ""),
        "evidence": [],
        "candidates": [],
        "confidence": 0.0,
        "sources": [],
        "reasoning_trace": "",
    }

    for attempt in range(max_retries + 1):

        latest_task_packet = build_task_packet(
            question=question,
            brief=brief or {},
            subtask=resolved_subtask,
            prev_results=prev_results,
            memory=memory,
            plan_review=plan_review or {},
            retry_context=retry_context,
        )
        memory_context = latest_task_packet.get("curated_context", "")
        if guess_answer:
            plan_guess_block = f"【规划阶段对本子任务的初步猜测（仅供参考，需搜索验证）】\n  {guess_answer}"
            memory_context = (plan_guess_block + "\n\n" + memory_context) if memory_context else plan_guess_block
        if attempt == 0:
            local_cs = latest_task_packet.get("constraints", []) or []
            global_cnt = int(latest_task_packet.get("global_constraints_count", 0))
            m_len = len(memory_context or "")
            print(
                f"  🧰 工作台 TaskPacket：本步专属评判标准 {len(local_cs)} 条"
                f"（全局 {global_cnt} 条留给第 4 站总验收）｜前序记忆上下文 {m_len} 字"
            )
            if latest_task_packet.get("instruction"):
                print(f"     执行指令：{latest_task_packet.get('instruction', '')}")
            if local_cs:
                print("     本步专属评分表：")
                for idx, lc in enumerate(local_cs, 1):
                    print(f"       {idx}. {lc}")

        if attempt == 0:
            # ── Step 1: 首次尝试，生成极简零散实体的纯 Anchor 查询 ──
            raw_queries = await _generate_queries(
                flash_llm, question, resolved_subtask, prev_results,
                brief=brief, task_packet=latest_task_packet, retry_context="",
            )
            raw_queries = _dedup_queries(raw_queries, {q.lower() for q in query_history})
            final_queries = raw_queries
            print(f"  📝 首轮查询（按 A/E/V 模板直搜，跳过 optimize｜共 {len(final_queries)} 条）：")
            for i, q in enumerate(final_queries, 1):
                print(f"     {i}. {q}")
        else:
            # ── Step 2: 重试时，强逼大模型阅读诊断记录并执行 reflect + expand ──
            print(f"  🔁 触发局部重试（第 {attempt} 次）：读取失败诊断 → 执行 reflect_and_expand 泛化查询")
            
            st_title_temp = resolved_subtask.get("title", "")
            st_reason_temp = resolved_subtask.get("reason", "")
            enriched_reason = f"{st_reason_temp}\n\n【⚠️本次为重试，必须吸取上轮失败教训】：\n{retry_context}"
            temp_subtask = {**resolved_subtask, "reason": enriched_reason, "queries": raw_queries}
            
            expanded_queries = await _optimize_queries_for_subtask(
                flash_llm, question, temp_subtask, key_entities, query_history
            )
            # 优先保留 failure_reflect 生成的精准突破词（例如反向别名查询），再补足泛化查询，并剔除任何残余 STx 占位词
            merged_retry_qs = _dedup_queries(last_suggested_queries + expanded_queries, {q.lower() for q in query_history})
            final_queries = [q for q in merged_retry_qs if not re.search(r"\bST\d+\b", q)][:5] or merged_retry_qs[:5]
            print(f"  📝 重试泛化查询（共 {len(final_queries)} 条）：")
            for i, q in enumerate(final_queries, 1):
                print(f"     {i}. {q}")

        # ── Step 3: Search → Fetch → Compress ──
        retrieval_budget = int(latest_task_packet.get("budget", {}).get("max_docs", 6))
        if final_queries:
            new_docs, used_qs, new_snippets = await _search_fetch_compress(
                final_queries, searcher, fetcher, flash_llm, question, resolved_subtask,
                existing_urls, max_docs=retrieval_budget,
            )
        else:
            new_docs, used_qs, new_snippets = [], [], []

        _extend_unique_docs(all_new_docs, new_docs, all_new_doc_urls)
        for d in new_docs:
            if getattr(d, "url", None):
                existing_urls.add(d.url)
        all_used_queries.extend(used_qs)
        all_snippets.extend(new_snippets)
        # ── Step 4: 提取结构化发现 ──
        result = await _extract_structured_findings(
            flash_llm, question, resolved_subtask, all_snippets, memory_context
        )
        candidates = result.get('candidates', [])
        cands_str = "；".join(candidates) if candidates else "（空）"
        print(f"  📌 初筛抽取候选：{cands_str}（置信度 {result.get('confidence', 0)}）")
        
        # ── Step 4.5: 融合规划猜测的 candidates ──
        if guess_answer and guess_answer not in candidates:
            candidates.append(guess_answer)
            result['candidates'] = candidates
            print(f"  🔮 追加第 1 站规划猜测进候选池：{guess_answer}")

        # ── Step 5: 后置验证 Queries 路径 (双规核查) ──
        discard_reason = ""
        if candidates:
            # 5.1 候选分支独立核验：每个 candidate 单独 search/fetch/compress，再统一融合
            branch_verification = await _verify_candidates_in_isolation(
                flash_llm=flash_llm,
                question=question,
                subtask=resolved_subtask,
                task_packet=latest_task_packet,
                candidates=candidates,
                searcher=searcher,
                fetcher=fetcher,
            )
            passed_cands = branch_verification.get("passed_candidates", [])
            rejected_cands = branch_verification.get("rejected_candidates", [])
            discard_reason = branch_verification.get("discard_reason", "")
            branch_details = branch_verification.get("branch_details", [])
            branch_reasoning_lines = branch_verification.get("reasoning_lines", [])
            branch_evidence_lines = branch_verification.get("evidence_lines", [])
            branch_sources = branch_verification.get("sources", [])
            branch_docs = branch_verification.get("docs", [])
            branch_used_qs = branch_verification.get("used_queries", [])

            _extend_unique_docs(all_new_docs, branch_docs, all_new_doc_urls)
            for d in branch_docs:
                if getattr(d, "url", None):
                    existing_urls.add(d.url)
            all_used_queries.extend(branch_used_qs)

            print(
                f"  🛡️ 候选独立核验汇总（共 {len(branch_details)} 个分支）："
                f"保留 {len(passed_cands)} 个"
                + (f"｜剔除 {len(rejected_cands)} 个" if rejected_cands else "")
            )
            if passed_cands:
                print(f"     ✅ 幸存候选：{'；'.join(passed_cands)}")
            if rejected_cands:
                print(f"     ❌ 剔除候选：{'；'.join(rejected_cands)}")
            
            # 回写清洗过的名单
            result["candidates"] = passed_cands
            result["branch_details"] = branch_details
            if branch_sources:
                result["sources"] = _dedup_strings(result.get("sources", []) + branch_sources)
            if branch_evidence_lines:
                result["evidence"] = _dedup_strings(result.get("evidence", []) + branch_evidence_lines)
            if branch_reasoning_lines:
                branch_reasoning = "【候选分支独立核验】\n" + "\n".join(branch_reasoning_lines)
                existing_trace = result.get("reasoning_trace", "").strip()
                result["reasoning_trace"] = (
                    f"{existing_trace}\n\n{branch_reasoning}".strip()
                    if existing_trace else branch_reasoning
                )
        else:
            discard_reason = "初代提取环节彻底崩盘，连个候选实体的影子都没抓到。"

        # ── Step 6: 结果裁定与反思路径 (Reflect 准备下一次重试) ──
        if result.get("candidates"):
            print(f"  ✓ [{st_id}] 已通过核验并锁定候选，退出局部重试。")
            break # 退出重试循环！此子任务盖棺定论！
        else:
            if attempt < max_retries:
                print(f"  ⚠️ [{st_id}] 候选为空，启动局部失败反思（failure_reflect）...")
                # 传入全部已确认前序事实，彻底根治反思失忆把“腾讯”瞎改成“Garena”
                known_summary_lines = []
                for prev_id, prev_r in prev_results.items():
                    if prev_id == st_id or not isinstance(prev_r, dict):
                        continue
                    prev_cands = [str(c).strip() for c in (prev_r.get("candidates") or []) if str(c).strip()][:6]
                    if prev_cands:
                        known_summary_lines.append(f"[{prev_id}] {' / '.join(prev_cands)}")
                known_ctx = "\n".join(known_summary_lines)
                if memory_context:
                    known_ctx = (known_ctx + "\n\n" + memory_context[:1000]).strip()

                reflection, tactic, suggested = await _failure_reflect_subtask(
                    flash_llm, question, resolved_subtask, raw_queries, result.get("evidence", []),
                    candidates, discard_reason, known_facts_context=known_ctx
                )
                last_suggested_queries = [q for q in (suggested or []) if not re.search(r"\bST\d+\b", q)]
                
                # 为下一次 Optimize 重试阶段装配教训和锦囊
                retry_parts = []
                if reflection:
                    retry_parts.append(f"【战术反思诊断】: {reflection}")
                    print(f"     反思诊断：{reflection}")
                if tactic:
                    retry_parts.append(f"【执行层指导令】: {tactic}")
                    print(f"     战术调整：{tactic}")
                if suggested:
                    retry_parts.append(f"【建议突破查询】: {', '.join(suggested)}")
                    print(f"     建议突破词：{' ｜ '.join(suggested)}")
                retry_context = "\n".join(retry_parts)
        # 最后一次尝试若仍全军覆没 → 默认接受当前空弹匣结果

    # ── 记录到执行记忆 ──
    if memory:
        candidates_final = result.get('candidates', [])
        record = StepRecord(
            step_id=st_id,
            title=resolved_subtask.get("title", ""),
            group_index=group_index,
            candidates=candidates_final,
            best_answer=candidates_final[0] if candidates_final else "",
            evidence=result.get('evidence', []),
            reasoning_trace=result.get('reasoning_trace', ''),
            confidence=result.get('confidence', 0.0),
            queries_used=all_used_queries,
            attempt_count=attempt + 1,
            success=bool(candidates_final),
            failure_reason=discard_reason if not candidates_final else "",
            start_time=_step_start,
            end_time=_time.time(),
        )
        memory.record_step(record)
        print(f"  💾 [{st_id}] 已写入执行记忆（成功={'是' if record.success else '否'}｜尝试 {record.attempt_count} 次｜耗时 {record.duration_s:.1f}s）")

    worker_artifact = {
        "status": "success" if result.get("candidates") else "failed",
        "task_packet": latest_task_packet,
        "queries_used": _dedup_strings(all_used_queries),
        "doc_count": len(all_new_docs),
        "snippet_count": len(all_snippets),
        "branch_details": result.get("branch_details", []),
        "failure_reason": discard_reason if not result.get("candidates") else "",
        "best_candidate": (result.get("candidates") or [""])[0] if result.get("candidates") else "",
        "confidence": result.get("confidence", 0.0),
    }

    return st_id, all_new_docs, all_used_queries, result, latest_task_packet, worker_artifact


# ───────── Graph Node ─────────

def make_execute_subtasks_node(
    llm,
    flash_llm,
    searcher,
    fetcher,
) -> Callable[[DeepResearchState], DeepResearchState]:
    """
    OAgents 风格子任务执行器。

    按 parallel_groups 分层执行：
    - 同层内 asyncio.gather 并行
    - 后序层可使用前序层的 findings
    """

    async def execute_subtasks(state: DeepResearchState) -> DeepResearchState:
        if (
            state.get("resumed_from_checkpoint")
            and str(state.get("resume_rerun_from", "")).lower() == "finalize"
        ):
            print("\n================ [第 3 站 · 分层执行与核验 execute_subtasks] ================")
            print("  ⏭️ 断点恢复：目标为重跑第 4 站终审，跳过第 3 站全部子任务（0 Token）")
            return {}

        print("\n================ [第 3 站 · 分层执行与核验 execute_subtasks] ================")

        _flash = flash_llm or llm
        question: str = state.get("question", "")
        brief = state.get("research_brief", {}) or {}
        key_entities: List[str] = brief.get("key_entities", [])
        query_history: List[str] = list(state.get("query_history", []) or [])
        existing_docs: List[Document] = list(state.get("documents", []) or [])
        existing_urls: Set[str] = {d.url for d in existing_docs if getattr(d, "url", None)}
        subtask_findings: Dict[str, Any] = dict(state.get("subtask_findings", {}) or {})
        plan_review: Dict[str, Any] = dict(state.get("plan_review", {}) or {})
        task_packets: Dict[str, Any] = dict(state.get("task_packets", {}) or {})
        worker_artifacts: Dict[str, Any] = dict(state.get("worker_artifacts", {}) or {})

        # ── 恢复或创建执行记忆 ──
        raw_mem = state.get("execution_memory") or {}
        if raw_mem:
            memory = ExecutionMemory.from_dict(raw_mem)
            # 仅终审推进轮次，同一轮内恢复分层断点不应额外计一次补查。
            memory.iteration = int(state.get("iteration", 0))
            print(f"  恢复执行记忆：已有 {len(memory.steps)} 步记录（第 {memory.iteration + 1} 轮）")
        else:
            memory = ExecutionMemory()
            print("  初始化全新执行记忆（第 1 轮）")

        # ── 获取子任务列表 ──
        subtasks: List[Dict] = state.get("subtasks", []) or []
        parallel_groups: List[List[str]] = state.get("parallel_groups", []) or []

        # 兜底：如果没有子任务但有 queries（followup 场景），构造单一子任务
        if not subtasks and state.get("queries"):
            subtasks = [{
                "id": "followup",
                "title": "Follow-up 补充检索",
                "queries": state["queries"],
                "depends_on": [],
            }]
            parallel_groups = [["followup"]]

        if not subtasks:
            print("[execute_subtasks] 无子任务，跳过。")
            return {
                "messages": [AIMessage(content="[execute] 无子任务。")],
            }

        subtask_map = {st["id"]: st for st in subtasks}

        # 如果没有 parallel_groups，所有子任务放一组并行
        if not parallel_groups:
            parallel_groups = [[st["id"] for st in subtasks]]

        layers_str = " → ".join(f"[{' + '.join(g)}]" for g in parallel_groups)
        print(f"  执行计划：共 {len(subtasks)} 个子任务，分 {len(parallel_groups)} 层：{layers_str}")

        all_new_docs: List[Document] = []
        all_used_queries: List[str] = []

        # ── 按层执行 ──
        for gi, group in enumerate(parallel_groups):
            mode_tag = "同层并行" if len(group) > 1 else "单任务"
            print(f"\n  ══ 第 {gi + 1}/{len(parallel_groups)} 层（{mode_tag}）：{', '.join(group)} ══")

            # 构建子任务执行闭包
            ran_in_group: List[str] = []

            async def _run_subtask(st_id: str, _gi: int = gi):
                st = subtask_map.get(st_id)
                if not st:
                    empty_result = {
                        "sub_query": "", "evidence": [],
                        "candidates": [], 
                        "confidence": 0.0, "sources": [],
                    }
                    return st_id, [], [], empty_result, {}, {}

                # 如果已有结果，跳过
                if subtask_findings.get(st_id):
                    print(f"  ⏭️ [{st_id}] 成果本已有记录，增量跳过不重跑。")
                    return st_id, [], [], subtask_findings[st_id], task_packets.get(st_id, {}), worker_artifacts.get(st_id, {})

                ran_in_group.append(st_id)
                return await _process_one_subtask(
                    subtask=st,
                    question=question,
                    key_entities=key_entities,
                    query_history=query_history,
                    prev_results=subtask_findings,
                    flash_llm=_flash,
                    searcher=searcher,
                    fetcher=fetcher,
                    existing_urls=existing_urls,
                    brief=brief,
                    plan_review=plan_review,
                    memory=memory,
                    group_index=_gi,
                )

            # 组内并行
            results = await asyncio.gather(*[_run_subtask(st_id) for st_id in group])

            for st_id, new_docs, used_qs, result, task_packet, worker_artifact in results:
                subtask_findings[st_id] = result
                if task_packet:
                    task_packets[st_id] = task_packet
                if worker_artifact:
                    worker_artifacts[st_id] = worker_artifact
                all_new_docs.extend(new_docs)
                all_used_queries.extend(used_qs)
                # 更新 existing_urls 供后续组使用
                for d in new_docs:
                    if getattr(d, "url", None):
                        existing_urls.add(d.url)

            # ── 组间推理链摘要（LLM 压缩；若本层全跳过且已有存档摘要则不再重复花 Token）──
            group_records = [memory.steps[sid] for sid in group if sid in memory.steps]
            if group_records and (ran_in_group or gi not in memory.group_summaries):
                group_summary = await generate_group_summary(
                    flash_llm=_flash,
                    question=question,
                    group_records=group_records,
                )
                memory.set_group_summary(gi, group_summary)
                print(f"\n  📝 第 {gi + 1} 层压缩摘要（group_summary）：")
                print(f"     {group_summary[:260]}")

            # ── 步骤级断点存档：每跑完新的一层立即存盘，支持随时从下一步 0 Token 续跑 ──
            if ran_in_group:
                cur_iter = int(state.get("iteration", 0)) + 1
                step_tag = "_".join(ran_in_group)
                dedup_hist_now = list(dict.fromkeys(q for q in (query_history + all_used_queries) if q))
                save_checkpoint(
                    f"03_r{cur_iter}_after_{step_tag}",
                    {
                        **dict(state),
                        "documents": existing_docs + all_new_docs,
                        "subtask_findings": subtask_findings,
                        "query_history": dedup_hist_now,
                        "execution_memory": memory.to_dict(),
                        "task_packets": task_packets,
                        "worker_artifacts": worker_artifacts,
                    },
                )

        # ── 更新 query_history ──
        query_history.extend(all_used_queries)
        dedup_history = list(dict.fromkeys(q for q in query_history if q))

        merged_docs = existing_docs + all_new_docs

        print(f"\n  ✓ 第 3 站本轮执行完成：本轮新抓 {len(all_new_docs)} 篇，累计 {len(merged_docs)} 篇去重文档。")
        # ── 打印执行记忆状态 ──
        memory.print_summary()

        msg = AIMessage(
            content=(
                f"[execute] 执行 {len(subtasks)} 个子任务，"
                f"新增文档 {len(all_new_docs)}，累计 {len(merged_docs)}。"
            )
        )

        return {
            "documents": merged_docs,
            "subtask_findings": subtask_findings,
            "query_history": dedup_history,
            "execution_memory": memory.to_dict(),
            "task_packets": task_packets,
            "worker_artifacts": worker_artifacts,
            "messages": [msg],
        }

    return execute_subtasks
