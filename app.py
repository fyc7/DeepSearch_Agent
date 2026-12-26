# app.py
# -*- coding: utf-8 -*-
import uuid
from typing import AsyncIterator, List

from agentscope_runtime.engine import AgentApp
from agentscope_runtime.engine.schemas.agent_schemas import AgentRequest
from langchain_core.messages import AIMessage, BaseMessage

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from deepresearch.config import create_llm, create_flash_llm, enable_langsmith_tracing_from_env
from deepresearch.graph import build_deepresearch_graph
from deepresearch.tools.search_tool import build_searcher
from deepresearch.tools.fetch_tool import build_fetcher


short_term_memory: BaseCheckpointSaver = None
long_term_memory: BaseStore = None

agent_app = AgentApp(
    app_name="DeepResearchAPI",
    app_description="A minimal DeepResearch API (4-node graph: claims->queries->retrieve->finalize)",
)


@agent_app.init
async def initialize(self):
    """
    只初始化一次：构建 LLM、工具、图。
    """
    global short_term_memory
    global long_term_memory

    # 启用 LangSmith tracing（如果环境变量配置了）
    enable_langsmith_tracing_from_env()

    short_term_memory = MemorySaver()
    long_term_memory = InMemoryStore()

    llm = create_llm()
    flash_llm = create_flash_llm()
    searcher = build_searcher()
    fetcher = build_fetcher()

    graph_builder = build_deepresearch_graph(llm, searcher, fetcher, flash_llm=flash_llm)
    # 目前先不做复杂持久化，把 checkpointer/store 先挂上
    self.graph = graph_builder.compile(checkpointer=short_term_memory, store=long_term_memory)


def _extract_final_message(result_state: dict) -> BaseMessage:
    """优先读取 finalize 写入的 final_answer，避免误取 replan 追加的流程消息。"""
    final_answer = str((result_state or {}).get("final_answer") or "").strip()
    if final_answer:
        return AIMessage(content=final_answer)
    messages = (result_state or {}).get("messages") or []
    if messages:
        return messages[-1]
    return AIMessage(content="（未生成最终答案）")


@agent_app.query(framework="langgraph")
async def query_func(
    self,
    msgs: List[BaseMessage],
    request: AgentRequest = None,
    **kwargs,
) -> AsyncIterator[tuple[BaseMessage, bool]]:
    """
    最小实现：不做 token streaming，直接跑完图后返回最终 AIMessage。
    你先把“能跑通”当第一目标。
    """
    session_id = request.session_id
    user_id = request.user_id

    # LangGraph thread_id 用于短期记忆/检查点
    config = {"configurable": {"thread_id": session_id}}

    result_state = await self.graph.ainvoke(
        {"messages": msgs, "session_id": session_id, "user_id": user_id},
        config=config,
    )

    # 优先返回 finalize 写入的 final_answer，防止被 replan 追加到 messages 末尾的日志覆盖
    final_msg = _extract_final_message(result_state)
    yield final_msg, True


@agent_app.endpoint("/short-term-memory/{session_id}", methods=["GET"])
async def get_short_term_memory(session_id: str):
    config = {"configurable": {"thread_id": session_id}}
    value = await short_term_memory.aget_tuple(config)
    if value is None:
        return {"error": "No memory found for session_id"}

    return {
        "session_id": session_id,
        "messages": value.checkpoint["channel_values"]["messages"],
        "metadata": value.metadata,
    }


@agent_app.endpoint("/long-term-memory/{user_id}", methods=["GET"])
async def get_long_term_memory(user_id: str):
    namespace = (user_id, "memories")
    items = long_term_memory.search(namespace)

    def serialize(item):
        return {
            "namespace": item.namespace,
            "key": item.key,
            "value": item.value,
            "created_at": item.created_at,
            "updated_at": item.updated_at,
            "score": item.score,
        }

    return [serialize(i) for i in items]
