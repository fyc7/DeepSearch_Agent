# run_one.py
# -*- coding: utf-8 -*-
import asyncio
import json

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from deepresearch.config import create_llm, create_flash_llm, enable_langsmith_tracing_from_env
from deepresearch.graph import build_deepresearch_graph
from deepresearch.tools.search_tool import build_searcher
from deepresearch.tools.fetch_tool import build_fetcher


TEST = {"id": 1, 
        "question": "一位物理学领域的学者为一种经典棋盘游戏设计的评分系统，后来被一家北美游戏公司广泛应用于其一款多人在线战术竞技游戏中。这家公司的母公司是一家亚洲科技巨头，该巨头在21世纪10年代完成了对前者的全资收购，并涉足量子计算等前沿科技领域。在这家北美公司开发的另一款第一人称射击游戏中，有一件适合近距离作战的武器，其名称与上述亚洲巨头代理发行的一款格斗手游中的一名在登场角色中年龄偏大的武术教官角色相同。这款格斗手游的名字是什么？"
        }
# 一位物理学领域的学者为一种经典棋盘游戏设计的评分系统，后来被一家北美游戏公司广泛应用于其一款多人在线战术竞技游戏中。这家公司的母公司是一家亚洲科技巨头，该巨头在21世纪10年代完成了对前者的全资收购，并涉足量子计算等前沿科技领域。在这家北美公司开发的另一款第一人称射击游戏中，有一件适合近距离作战的武器，其名称与上述亚洲巨头代理发行的一款格斗手游中的一名在登场角色中年龄偏大的武术教官角色相同。这款格斗手游的名字是什么？
# 有一位 20 世纪 70 年代出生的欧洲编剧兼作家，其哥哥和妻子均为导演。他的哥哥曾依据他创作的短篇小说拍摄了分为两条叙事线展开的电影。而他与妻子共同创作并编剧了多部电视剧。请问，在 2024 年夫妻二人共同创作的电视剧的中文译名叫什么？不要加任何标点符号。
async def main():
    # # 启用 LangSmith tracing（如果环境变量配置了）
    # enable_langsmith_tracing_from_env()

    # 1) 初始化：LLM + 工具 + 图
    llm = create_llm()
    flash_llm = create_flash_llm()
    searcher = build_searcher()
    fetcher = build_fetcher()

    graph_builder = build_deepresearch_graph(llm, searcher, fetcher, flash_llm=flash_llm)

    # baseline：先用内存 checkpoint/store
    graph = graph_builder.compile(checkpointer=MemorySaver(), store=InMemoryStore())

    # 2) 组装输入
    question = TEST["question"]
    msgs = [HumanMessage(content=question)]

    # thread_id 用于 checkpoint
    config = {"configurable": {"thread_id": f"test-{TEST['id']}"}}

    # 3) 跑图
    result_state = await graph.ainvoke({"messages": msgs}, config=config)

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
