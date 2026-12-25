# run_one_eval.py
# -*- coding: utf-8 -*-
import argparse
import asyncio
import os
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from deepresearch.checkpoint import load_checkpoint
from deepresearch.config import create_llm, create_flash_llm, enable_langsmith_tracing_from_env
from deepresearch.graph import build_deepresearch_graph
from deepresearch.tools.search_tool import build_searcher
from deepresearch.tools.fetch_tool import build_fetcher


TEST = {"id": 1,
        "question": "一位物理学领域的学者为一种经典棋盘游戏设计的评分系统，后来被一家北美游戏公司广泛应用于其一款多人在线战术竞技游戏中。这家公司的母公司是一家亚洲科技巨头，该巨头在21世纪10年代完成了对前者的全资收购，并涉足量子计算等前沿科技领域。在这家北美公司开发的另一款第一人称射击游戏中，有一件适合近距离作战的武器，其名称与上述亚洲巨头代理发行的一款格斗手游中的一名在登场角色中年龄偏大的武术教官角色相同。这款格斗手游的名字是什么？"
        }


def parse_args():
    parser = argparse.ArgumentParser(description="DeepSearch_Agent 单题评估入口（支持步骤级断点续跑）")
    parser.add_argument(
        "--resume",
        default=os.getenv("DEEPRESEARCH_RESUME_FROM", "").strip(),
        help="断点 JSON 文件路径（跳过已完成的前序节点与子任务，节省 Token 和时间）",
    )
    parser.add_argument(
        "--rerun-from",
        default=os.getenv("DEEPRESEARCH_RERUN_FROM", "").strip(),
        help="从指定步骤重新运行（如 ST3 / ST4 / review_plan / finalize），自动保留该步之前的全部成果",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=os.getenv("DEEPRESEARCH_CHECKPOINT_DIR", "").strip(),
        help="断点保存目录（默认 .checkpoints/default）",
    )
    return parser.parse_args()


async def main():
    args = parse_args()
    if args.checkpoint_dir:
        os.environ["DEEPRESEARCH_CHECKPOINT_DIR"] = args.checkpoint_dir
    elif not os.getenv("DEEPRESEARCH_CHECKPOINT_DIR", "").strip():
        os.environ["DEEPRESEARCH_CHECKPOINT_DIR"] = str(Path(__file__).resolve().parent / ".checkpoints" / "default")

    # 1) 初始化：LLM + 工具 + 图
    llm = create_llm()
    flash_llm = create_flash_llm()
    searcher = build_searcher()
    fetcher = build_fetcher()

    graph_builder = build_deepresearch_graph(llm, searcher, fetcher, flash_llm=flash_llm)
    graph = graph_builder.compile(checkpointer=MemorySaver(), store=InMemoryStore())

    # 2) 组装输入（支持从断点 JSON 恢复，直接跳过已验证通过的前序步骤）
    if args.resume:
        print(f"\n🔄 从断点恢复运行：{args.resume}" + (f"（重跑起点：{args.rerun_from}）" if args.rerun_from else ""))
        initial_state = load_checkpoint(args.resume, rerun_from=args.rerun_from or None)
    else:
        question = TEST["question"]
        initial_state = {"messages": [HumanMessage(content=question)]}

    config = {"configurable": {"thread_id": f"test-{TEST['id']}"}}

    # 3) 跑图
    result_state = await graph.ainvoke(initial_state, config=config)

    # 4) 打印人类友好的最终汇总报告
    print("\n" + "=" * 62)
    print("                    🎯 最终运行报告")
    print("=" * 62)

    print("\n【1. 最终答案】")
    print(result_state.get("final_answer", "").strip() or "（未生成最终答案）")

    print("\n【2. 子任务推理链总览】")
    subtasks = result_state.get("subtasks", []) or []
    st_findings = result_state.get("subtask_findings", {}) or {}
    for st in subtasks:
        st_id = st.get("id", "")
        title = st.get("title", "")
        f = st_findings.get(st_id)
        if isinstance(f, dict):
            cands = f.get("candidates", []) or []
            status = "✅" if cands else "❌"
            best = cands[0] if cands else "未锁定候选"
            conf = f.get("confidence", 0)
            print(f"  {status} [{st_id}] {title}")
            print(f"     结论：{best}（置信度 {conf}）")
            if len(cands) > 1:
                print(f"     其他候选：{'；'.join(cands[1:])}")
        else:
            print(f"  ⏳ [{st_id}] {title}（无记录）")

    docs = result_state.get("documents", []) or []
    print(f"\n【3. 参考来源清单（共 {len(docs)} 篇去重网页）】")
    for i, d in enumerate(docs[:15], start=1):
        title = (d.title or "无标题").strip().replace("\n", " ")
        print(f"  [S{i}] {title[:70]} | {d.url}")
    if len(docs) > 15:
        print(f"  ... 其余 {len(docs) - 15} 篇略")
    print("=" * 62)


if __name__ == "__main__":
    asyncio.run(main())
