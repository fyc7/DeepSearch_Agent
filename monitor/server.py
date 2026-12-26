# -*- coding: utf-8 -*-
"""Single-screen (100vh locked) live dashboard + Natural Language Log Q&A for DeepSearch_Agent.

Features:
- Strictly locked single-screen layout (no outer vertical scrolling)
- Live 5-node pipeline status + collapsible Subtask & Verification cards + numbered colorized terminal
- Natural Language Log Q&A panel (/api/ask) powered by repo/.env DeepSeek API, citing exact stage & line numbers
- Clickable Lxxx line citations in Q&A replies that smoothly jump & highlight the exact evidence lines in the terminal
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .jobs import BusyError, EvaluationQueue, REPO, RUNS as RUNS_DIR, checkpoints

QUEUE = EvaluationQueue(RUNS_DIR)
REPO_ENV_PATH = REPO / ".env"
PORT = int(os.environ.get("MONITOR_PORT", "18765"))

STAGE_MARKERS = [
    ("parse_claims", ("============ parse_claims", "[第 1 站")),
    ("review_plan", ("============ review_plan", "[第 2 站")),
    ("execute_subtasks", ("============ execute_subtasks", "[第 3 站")),
    ("finalize", ("============ finalize", "[第 4 站")),
    ("replan", ("============ replan", "[第 5 站")),
    ("done", ("====== [finalize 输出] final_answer ======", "🎯 最终运行报告")),
]

QA_SYSTEM_PROMPT = """你是 DeepSearch_Agent 运行日志的“证据溯源问答助手”。
用户会基于当前 Agent 的真实运行日志向你提问（例如：“为什么排除了雄鹿？在哪个环节和哪个证据排除的？”、“ST3 为什么会锁定某个候选？”、“哪些网页抓失败了？”、“第 4 站三道护栏怎么判的？”）。

回答必须严格遵守以下规则：
1. **只依据提供的带行号日志回答，绝对不编造不存在的证据或环节**。如果用户问的实体/候选在日志里根本没出现过，必须直接指出“当前日志中未出现对「xxx」的检索或排除记录”，再说明该环节实际发生了什么。
2. **结论先行 + 精确溯源**：
   - 先用 1~2 句话给出直接结论；
   - 再按结构列明：**发生环节**（第几站 / 子任务 ID / 独立核验分支 ID）、**关键证据或剔除原因**（尽量引用日志原话）、**对应行号**（统一写成 `L行号` 或 `L起-L止`，如 `L198`、`L210-L216`，方便界面生成一键跳转按钮）。
3. **简洁、人类友好、无废话**：使用清晰的中文条目，必要时结合系统机制（如初筛抽取、guess_answer 追加、独立核验不共享 URL、failure_reflect 局部重试、三道护栏判定等）顺带点透原因。
"""

def load_env_config() -> dict[str, str]:
    cfg: dict[str, str] = {}
    if REPO_ENV_PATH.exists():
        for raw in REPO_ENV_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = raw.strip()
            if not ln or ln.startswith("#") or "=" not in ln:
                continue
            k, v = ln.split("=", 1)
            cfg[k.strip()] = v.strip().strip('"').strip("'")
    return cfg


def list_runs() -> list[str]:
    if not RUNS_DIR.exists():
        return []
    logs = sorted((p for p in RUNS_DIR.glob("*.log") if p.is_file() and not p.is_symlink()), key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.stem for p in logs]


def resolve_run(requested: str | None) -> tuple[str, Path, Path]:
    runs = list_runs()
    if requested and requested in runs:
        name = requested
    elif runs:
        name = runs[0]
    else:
        name = ""
    return name, RUNS_DIR / f"{name}.log", RUNS_DIR / f"{name}.meta.json"


def read_sanitized_lines(log_path: Path) -> list[str]:
    if not log_path.exists():
        return []
    text = log_path.read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"sk-[A-Za-z0-9_-]{12,}", "sk-***REDACTED***", text)
    return text.splitlines()


def build_numbered_log_context(lines: list[str], question: str, max_chars: int = 62000) -> str:
    numbered = [f"L{i}: {ln}" for i, ln in enumerate(lines, 1)]
    full = "\n".join(numbered)
    if len(full) <= max_chars:
        return full

    # Large-log fallback: keep structural lines + keyword match windows + tail
    keep: set[int] = set()
    structural_markers = (
        "[第 ", "============", "执行子任务", "独立核验分支", "裁决", "依据：",
        "剔除原因：", "幸存候选", "剔除候选", "初筛抽取候选", "追加第 1 站",
        "反思诊断", "战术调整", "三道护栏判定", "新增补查任务", "最终运行报告",
        "已写入执行记忆", "压缩摘要", "执行策略：", "审查结论：", "最终答案",
    )
    q_tokens = [
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9_]{2,}|[\u4e00-\u9fff]{2,}", question or "")
        if tok not in ("为什么", "排除", "哪个", "环节", "证据", "什么", "哪里", "怎么", "如何", "目前", "这个", "那个", "一下", "里面")
    ]
    n = len(lines)
    for idx, ln in enumerate(lines):
        low = ln.lower()
        if any(m in ln for m in structural_markers):
            keep.add(idx)
        if q_tokens and any(tok in low for tok in q_tokens):
            for w in range(max(0, idx - 8), min(n, idx + 10)):
                keep.add(w)
    for idx in range(max(0, n - 120), n):
        keep.add(idx)

    parts: list[str] = []
    last = -2
    total_len = 0
    for idx in sorted(keep):
        if idx > last + 1 and last >= 0:
            parts.append("...（省略非相关细节行）...")
        entry = numbered[idx]
        if total_len + len(entry) > max_chars:
            break
        parts.append(entry)
        total_len += len(entry) + 1
        last = idx
    return "\n".join(parts)


def ask_log_llm(question: str, requested_run: str | None, history: list[dict]) -> dict:
    t0 = time.perf_counter()
    active_run, log_path, _ = resolve_run(requested_run)
    lines = read_sanitized_lines(log_path)
    if not lines:
        return {"error": "当前运行日志为空，请等待输出生成后再提问。", "run": active_run}

    cfg = load_env_config()
    api_key = cfg.get("DASHSCOPE_API_KEY") or os.environ.get("DASHSCOPE_API_KEY", "")
    base_url = (cfg.get("DEEPRESEARCH_BASE_URL") or os.environ.get("DEEPRESEARCH_BASE_URL", "https://api.deepseek.com/v1")).rstrip("/")
    model = cfg.get("FLASH_MODEL") or cfg.get("DEEPRESEARCH_MODEL") or "deepseek-chat"
    if not api_key:
        return {"error": "未在 repo/.env 中找到可用的 API Key，无法调用问答模型。", "run": active_run}

    log_ctx = build_numbered_log_context(lines, question)
    messages = [
        {"role": "system", "content": QA_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"以下是当前运行批次 `{active_run}` 的真实带行号日志（共 {len(lines)} 行）：\n\n"
                f"{log_ctx}\n\n"
                "请记住上述日志内容，接下来我会针对这份日志向你提问。"
            ),
        },
        {"role": "assistant", "content": f"明白，我已完整读取 `{active_run}` 的 {len(lines)} 行日志，请提问。"},
    ]
    for h in (history or [])[-6:]:
        role = h.get("role")
        content = str(h.get("content", "")).strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content[:2500]})
    messages.append({"role": "user", "content": question})

    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 1400,
        },
        ensure_ascii=False,
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        ans = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )
        return {
            "answer": ans or "（模型未返回内容）",
            "run": active_run,
            "model": model,
            "total_lines": len(lines),
            "elapsed_s": time.perf_counter() - t0,
        }
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:200]
        return {"error": f"LLM 接口返回 HTTP {e.code}：{err_body}", "run": active_run}
    except Exception as e:
        return {"error": f"调用问答模型失败：{type(e).__name__}: {str(e)[:160]}", "run": active_run}


def parse_state(requested_run: str | None = None) -> dict:
    runs = list_runs()
    active_run, log_path, meta_path = resolve_run(requested_run)

    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        except Exception:
            meta = {}

    lines = read_sanitized_lines(log_path)

    visited: list[str] = []
    current_stage = ""
    iteration_display = 1
    parallel_groups = ""
    subtasks: dict[str, dict] = {}
    subtask_order: list[str] = []
    active_st_id = ""
    docs_count = 0
    final_answer = ""

    in_final_ans = False
    final_ans_lines: list[str] = []

    restored = meta.get("restored") or {}
    if restored:
        docs_count = restored["documents"]
        iteration_display = restored["iteration"]
        if restored["stage"].startswith("04_"):
            visited.extend(["parse_claims", "review_plan", "execute_subtasks", "finalize"])
        for old in restored["subtasks"]:
            sid = old["id"]
            passed = old["passed"]
            subtask_order.append(sid)
            subtasks[sid] = {"id": sid, "title": old["title"], "guess": "",
                             "state": "pending" if passed is None else "ok" if passed else "fail",
                             "passed": passed or "", "rejected": ""}

    for ln in lines:
        s = ln.strip()
        if not s:
            if in_final_ans:
                final_ans_lines.append("")
            continue

        if in_final_ans and (s.startswith("【2.") or s.startswith("[runner]") or s.startswith("======")):
            in_final_ans = False

        matched_stage = False
        for sid, markers in STAGE_MARKERS:
            if any(m in s for m in markers):
                matched_stage = True
                if sid != "done" and sid not in visited:
                    visited.append(sid)
                current_stage = sid
                if sid == "done":
                    if "====== [finalize 输出]" in s:
                        in_final_ans = True
                else:
                    in_final_ans = False
                break
        if matched_stage:
            continue

        if s == "【1. 最终答案】":
            in_final_ans = True
            final_ans_lines = []
            continue

        if in_final_ans:
            final_ans_lines.append(ln)
            continue

        m_pg = re.search(r"\[parse_claims\] subtasks=\d+, parallel_groups=(.+)", s)
        if m_pg:
            parallel_groups = m_pg.group(1)

        m_pg_new = re.search(r"拆解结果：共 \d+ 个子任务，分 \d+ 层执行：(.+)", s)
        if m_pg_new:
            parallel_groups = m_pg_new.group(1)

        m_pg_exec = re.search(r"执行计划：共 \d+ 个子任务，分 \d+ 层：(.+)", s)
        if m_pg_exec:
            parallel_groups = m_pg_exec.group(1)

        m_st = re.match(r"^\[([A-Za-z0-9_]+)\]\s+(.+?)\s+\(deps=(\[.*?\])\)$", s)
        if m_st:
            sid, title, deps = m_st.group(1), m_st.group(2), m_st.group(3)
            if sid not in subtasks:
                subtask_order.append(sid)
                subtasks[sid] = {"id": sid, "title": title, "deps": deps, "guess": "", "state": "pending", "passed": "", "rejected": ""}

        m_st_new = re.match(r"^•\s+\[([A-Za-z0-9_]+)\]\s+(.+?)（依赖：(.+?)）$", s)
        if m_st_new:
            sid, title, deps = m_st_new.group(1), m_st_new.group(2), m_st_new.group(3)
            if sid not in subtasks:
                subtask_order.append(sid)
                subtasks[sid] = {"id": sid, "title": title, "deps": deps, "guess": "", "state": "pending", "passed": "", "rejected": ""}

        if "guess:" in s and subtask_order:
            subtasks[subtask_order[-1]]["guess"] = s.split("guess:", 1)[1].strip()
        if s.startswith("初步猜测：") and subtask_order:
            subtasks[subtask_order[-1]]["guess"] = s.split("初步猜测：", 1)[1].strip()

        m_run = re.search(r"执行子任务 \[([^\]]+)\]\s*(.+?)\s*──", s)
        if m_run:
            sid, title = m_run.group(1), m_run.group(2)
            active_st_id = sid
            if sid not in subtasks:
                subtask_order.append(sid)
                subtasks[sid] = {"id": sid, "title": title, "deps": "无", "guess": "", "state": "running", "passed": "", "rejected": ""}
            else:
                subtasks[sid]["title"] = title
                subtasks[sid]["state"] = "running"

        m_pass = re.search(r"\[([^\]]+)\] 经二次交叉网搜校验保留下来的有效候选:\s*(.+)", s)
        if m_pass:
            sid, val = m_pass.group(1), m_pass.group(2)
            if sid in subtasks:
                subtasks[sid]["passed"] = val
                subtasks[sid]["state"] = "ok" if val != "[]" else "fail"
        m_rej = re.search(r"\[([^\]]+)\] ⚠️ 被验证结果剔除的候选:\s*(.+)", s)
        if m_rej:
            sid, val = m_rej.group(1), m_rej.group(2)
            if sid in subtasks:
                subtasks[sid]["rejected"] = val

        if s.startswith("✅ 幸存候选：") and active_st_id in subtasks:
            subtasks[active_st_id]["passed"] = s.split("✅ 幸存候选：", 1)[1].strip()
            subtasks[active_st_id]["state"] = "ok"
        if s.startswith("❌ 剔除候选：") and active_st_id in subtasks:
            subtasks[active_st_id]["rejected"] = s.split("❌ 剔除候选：", 1)[1].strip()
            if not subtasks[active_st_id]["passed"]:
                subtasks[active_st_id]["state"] = "fail"

        if s.startswith("💾 ["):
            m_mem = re.search(r"💾 \[([^\]]+)\].*成功=(是|否)", s)
            if m_mem and m_mem.group(1) in subtasks:
                subtasks[m_mem.group(1)]["state"] = "ok" if m_mem.group(2) == "是" else "fail"

        m_fin = re.search(r"\[finalize\] iteration=(\d+)/(\d+),\s*documents=(\d+)", s)
        if m_fin:
            iteration_display = int(m_fin.group(1)) + 1
            docs_count = int(m_fin.group(3))

        m_fin_new = re.search(r"当前轮次：第 (\d+) / (\d+) 轮｜累计文档：(\d+) 篇", s)
        if m_fin_new:
            iteration_display = int(m_fin_new.group(1))
            docs_count = int(m_fin_new.group(3))

        m_docs_done = re.search(r"(?:累计 |已完成 \d+ 步｜)(\d+) 篇(?:去重)?文档", s)
        if m_docs_done:
            docs_count = max(docs_count, int(m_docs_done.group(1)))

    if final_ans_lines:
        final_answer = "\n".join(final_ans_lines).strip()

    status = meta.get("status", "idle")
    started_at = meta.get("started_at")
    finished_at = meta.get("finished_at")
    job = QUEUE.snapshot()
    if status == "running" and (not job or job["run"] != active_run):
        # Old metadata can outlive its controller. Never stop an arbitrary PID from a file.
        status = "interrupted"
        finished_at = log_path.stat().st_mtime if log_path.exists() else started_at
    elapsed_s = ((finished_at or time.time()) - started_at) if started_at else 0.0

    max_tail = 5000
    line_offset = max(0, len(lines) - max_tail)
    return {
        "runs": runs,
        "job": job,
        "checkpoints": checkpoints(RUNS_DIR, active_run),
        "batch_index": meta.get("batch_index"),
        "batch_count": meta.get("batch_count"),
        "source_run": meta.get("source_run"),
        "active_run": active_run,
        "status": status,
        "current_stage": current_stage,
        "visited_stages": visited,
        "iteration_display": iteration_display,
        "elapsed_s": max(0.0, elapsed_s),
        "log_lines": len(lines),
        "docs_count": docs_count,
        "parallel_groups": parallel_groups,
        "subtasks": [subtasks[k] for k in subtask_order],
        "final_answer": final_answer,
        "line_offset": line_offset,
        "lines": lines[line_offset:],
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _reply(self, code, obj):
        html = isinstance(obj, bytes)
        body = obj if html else json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.end_headers()
        self.wfile.write(body)

    def _local(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        return (host in (f"127.0.0.1:{port}", f"localhost:{port}") and
                self.headers.get("Origin") in (None, f"http://{host}"))

    def do_GET(self):
        if not self._local():
            return self._reply(403, {"error": "仅限本机访问"})
        url = urlparse(self.path)
        if url.path == "/api/state":
            run = parse_qs(url.query).get("run", [None])[0]
            return self._reply(200, parse_state(run))
        if url.path in ("/", "/index.html"):
            return self._reply(200, Path(__file__).with_name("index.html").read_bytes())
        self._reply(404, {"error": "未知地址"})

    def do_POST(self):
        if not self._local() or self.headers.get_content_type() != "application/json":
            return self._reply(403, {"error": "请从本机监控页操作"})
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 128 * 1024:
                raise ValueError("请求长度无效")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("请求格式无效")
            if path == "/api/rerun":
                result = QUEUE.start("rerun", count=body.get("count"), config=load_env_config())
            elif path == "/api/resume":
                run = body.get("run")
                if run not in list_runs():
                    raise ValueError("未找到原运行记录")
                result = QUEUE.start("resume", run=run, checkpoint=body.get("checkpoint"),
                                     config=load_env_config())
            elif path == "/api/stop":
                result = QUEUE.stop(body.get("id"))
            elif path == "/api/ask":
                question = str(body.get("question", "")).strip()
                if not question:
                    raise ValueError("问题不能为空")
                result = ask_log_llm(question, body.get("run"), body.get("history") or [])
            else:
                return self._reply(404, {"error": "未知操作"})
        except BusyError as exc:
            return self._reply(409, {"error": str(exc)})
        except (ValueError, KeyError, TypeError) as exc:
            return self._reply(400, {"error": str(exc)})
        except Exception as exc:
            return self._reply(500, {"error": f"操作失败 {type(exc).__name__}"})
        self._reply(500 if "error" in result else 200, result)


def main():
    with ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as server:
        print(f"DeepSearch Agent http://127.0.0.1:{PORT}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            current = QUEUE.snapshot()
            if current:
                try:
                    QUEUE.stop(current["id"])
                except BusyError:
                    pass
