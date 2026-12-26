"""Single-flight evaluation queue. Only this process can stop its own jobs."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get("DEEPRESEARCH_RUNS_DIR", REPO.parent / "runs")).resolve()
MAX_REPEATS = 100


class BusyError(Exception):
    pass


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _save_meta(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


@lru_cache(maxsize=256)
def _checkpoint_info(path, mtime_ns, size):
    """Cache only the label, never the document contents. Ignore incomplete snapshots."""
    data = _read_json(path)
    stage = data["_meta"]["stage"]
    if path.stem not in (stage, "latest") or not data["question"].strip() or not data["subtasks"]:
        return None
    if stage == "01_after_parse_claims":
        label = "① 拆题后 → 审查计划"
    elif stage == "02_after_review_plan":
        label = "② 审查后 → 执行子任务"
    elif re.fullmatch(r"03_r\d+_after_[\w-]+", stage):
        done = data["subtask_findings"]
        if not done or not isinstance(done, dict):
            return None
        remaining = [sid for group in data["parallel_groups"] for sid in group if sid not in done]
        next_step = remaining[0] if remaining else "终审"
        label = f"③ 第 {int(data.get('iteration', 0)) + 1} 轮 · {len(done)} 步已存 → {next_step}"
    elif re.fullmatch(r"04_r\d+_after_finalize", stage) and data.get("needs_followup"):
        label = f"④ 第 {int(data['iteration'])} 轮终审后 → 补查"
    else:
        return None
    return stage, label


def checkpoints(root: Path, run: str) -> list[dict]:
    if not isinstance(run, str) or not re.fullmatch(r"[\w.-]+", run) or run in (".", ".."):
        return []
    base = root / "checkpoints"
    folder = base / run
    if not folder.is_dir() or folder.resolve().parent != base.resolve():
        return []
    entries = {}
    for path in folder.glob("*.json"):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            stat = path.stat()
            info = _checkpoint_info(path, stat.st_mtime_ns, stat.st_size)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
        if info:
            stage, label = info
            if stage not in entries or path.stem != "latest":
                entries[stage] = (stat.st_mtime_ns, path.name, label)
    return [{"file": name, "label": label} for _, name, label in sorted(entries.values(), reverse=True)]


def _terminate(proc):
    # Windows venv launchers can have a child interpreter. Never sweep other runs by name.
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        if proc.poll() is None:
            proc.kill()
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def _restored(path):
    raw = _read_json(path)
    findings = raw.get("subtask_findings", {})
    return {
        "documents": len(raw.get("documents", [])),
        "iteration": int(raw.get("iteration", 0)) + 1,
        "stage": raw["_meta"]["stage"],
        "subtasks": [
            {"id": st["id"], "title": st.get("title", ""),
             "passed": "、".join(map(str, findings[st["id"]].get("candidates") or []))
             if st["id"] in findings else None}
            for st in raw["subtasks"]
        ],
    }


class EvaluationQueue:
    def __init__(self, root=RUNS, command=None):
        self.root = root
        self.command = command or [sys.executable, "-u", str(REPO / "run_one_eval.py")]
        self.lock = threading.Lock()
        self.job = None
        self.cancel = threading.Event()

    def snapshot(self):
        with self.lock:
            return self.job.copy() if self.job else None

    def start(self, mode, *, count=1, run=None, checkpoint=None, config=None):
        if type(count) is not int or not 1 <= count <= MAX_REPEATS:
            raise ValueError(f"重跑次数须为 1 到 {MAX_REPEATS} 的整数")
        if mode not in ("resume", "rerun") or (mode == "resume" and count != 1):
            raise ValueError("断点续跑一次只能执行一轮")
        with self.lock:
            if self.job:
                raise BusyError("已有批次在执行，请等待完成或停止后再试")
            source = None
            if mode == "resume":
                valid = checkpoints(self.root, run)
                if not any(row["file"] == checkpoint for row in valid):
                    raise ValueError("请选择该运行记录下的有效断点")
                source = self.root / "checkpoints" / run / checkpoint
            key = time.strftime("%Y-%m-%d_%H%M%S") + "_" + mode + "_" + uuid.uuid4().hex[:8]
            first = f"{key}_01"
            self.cancel.clear()
            self.job = dict(id=key, mode=mode, index=1, count=count, run=first, stopping=False)
            thread = threading.Thread(target=self._batch, args=(key, count, source, config or {}),
                                      name=key, daemon=False)
            try:
                thread.start()
            except Exception:
                self.job = None
                raise
            return {"ok": True, "run": first, "id": key}

    def stop(self, key):
        with self.lock:
            if not self.job or self.job["id"] != key:
                raise BusyError("该批次已结束或已切换，未停止其他运行")
            self.job["stopping"] = True
            self.cancel.set()
            return {"ok": True, "run": self.job["run"]}

    def _batch(self, key, count, source, config):
        try:
            for index in range(1, count + 1):
                name = f"{key}_{index:02d}"
                with self.lock:
                    if self.cancel.is_set():
                        return
                    self.job.update(index=index, run=name)
                if self._one(name, key, index, count, source, config) != "done":
                    break  # don't charge for the rest of a failed batch
        finally:
            with self.lock:
                self.job = None

    def _one(self, name, key, index, count, source, config):
        root = self.root
        target = root / "checkpoints" / name
        target.mkdir(parents=True, exist_ok=False)
        meta_path = root / f"{name}.meta.json"
        meta = dict(run_name=name, batch_id=key, batch_index=index, batch_count=count,
                    started_at=time.time(), finished_at=None, exit_code=None, status="running",
                    source_run=source.parent.name if source else None,
                    checkpoint_dir=str(target), resumed_from=str(source) if source else None,
                    model=f"Plus={config.get('DEEPRESEARCH_MODEL', 'default')} / Flash={config.get('FLASH_MODEL', 'default')}",
                    search_sources=config.get("SEARCH_SOURCES", "default"))
        env = os.environ.copy()
        env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                   DEEPRESEARCH_CHECKPOINT_DIR=str(target),
                   DEEPRESEARCH_RESUME_FROM="", DEEPRESEARCH_RERUN_FROM="")
        cmd = [*self.command, "--checkpoint-dir", str(target)]
        if source:
            cmd.extend(["--resume", str(source)])
        with (root / f"{name}.log").open("x", encoding="utf-8", buffering=1) as log:
            print(f"[runner] 批次 {index}/{count} · {name}\n[runner] 断点目录 {target}", file=log)
            proc = None
            try:
                if source:
                    meta["restored"] = _restored(source)
                    print(f"[runner] 从 {source.parent.name} / {source.name} 续跑", file=log)
                _save_meta(meta_path, meta)
                if not self.cancel.is_set():
                    proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                                            stdout=log, stderr=subprocess.STDOUT,
                                            start_new_session=os.name != "nt")
                    meta["pid"] = proc.pid
                    _save_meta(meta_path, meta)
                    while proc.poll() is None:
                        if self.cancel.wait(0.2):
                            _terminate(proc)
                            break
                    meta["exit_code"] = proc.wait()
                if self.cancel.is_set():
                    meta["status"] = "stopped"
                else:
                    meta["status"] = "done" if meta["exit_code"] == 0 else "error"
            except Exception as exc:
                if proc is not None and proc.poll() is None:
                    _terminate(proc)
                meta["status"] = "error"
                print(f"[runner] 启动或执行失败 {exc}", file=log)
            meta["finished_at"] = time.time()
            label = {"done": "完成", "error": "失败，已取消后续运行", "stopped": "已停止，已取消后续运行"}
            print(f"\n[runner] {label[meta['status']]} · 总耗时 {meta['finished_at'] - meta['started_at']:.1f}s", file=log)
            _save_meta(meta_path, meta)
            return meta["status"]
