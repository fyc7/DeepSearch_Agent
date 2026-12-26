# DeepSearch Agent

基于 LangGraph 的 **子任务 DAG 拆解 + 执行前审查 + 分层并行核验 + 增量重规划** Deep Research 代理实现。

> 本文档已按当前代码实现（基线提交 `a66f170`）同步更新，覆盖真实 5 节点主流程、已接入能力与未接入模块边界。

```text
START -> parse_claims -> review_plan -> execute_subtasks -> finalize -> replan
                                               ▲                           │
                                               └── (needs_followup & <max) ┘
                                                                           └── (otherwise) -> END
```

核心思路：将复杂多跳问题拆成带依赖关系（`depends_on`）的子任务 DAG，执行前先审查风险与约束，再按拓扑序分层并行推进；后序子任务通过压缩任务包与执行记忆接入前序结果，并对每个候选答案发起独立分支的二次检索核验。

---

## 1. 当前已接入主流程的核心能力

- **子任务 DAG 拆解（`parse_claims`）**：生成研究简报（含 `problem_type`、`hard_constraints`、`key_entities`、`done_criteria`）及 2~5 个子任务（附 `guess_answer` 初步猜测），按 `depends_on` 拓扑排序计算 `parallel_groups`；搜索词延迟到执行阶段再生成。
- **执行前计划审查（`review_plan`）**：识别风险、补充遗漏的 `missing_constraints`，决定并行策略（`keep` 或 `serialize`），并为每个子任务产出 `subtask_guidance`（指令、关注点、局部约束、工具白名单、预算档位）。
- **显式任务包与执行记忆（`context_manager.py` / `memory.py`）**：为每个子任务构建裁剪后的 `TaskPacket`；每步记录 `StepRecord`，每并行组结束后用轻量模型生成 `group_summary` 压缩推理链。
- **分层并行执行与失败反思重试（`execute_subtasks`）**：同层 `asyncio.gather` 并行；首次尝试直接按题型 A/E/V 模板生成查询（跳过 `query_optimize`），仅在候选为空或全部被核验淘汰时，经失败反思后再走 `_reflect_and_expand` 泛化重试（默认 `max_retries=1`）。
- **原子级检索-抓取-压缩流水线**：多源并发检索、URL 归一化去重与轮询交错合并；网页抓完即刻并发进入 `compress_doc` 提取相关要点（网络 I/O 与 LLM I/O 重叠）。
- **候选分支独立核验**：对每个候选实体单独构造 `candidate_packet`、独立生成百科与交叉锚点查询、独立搜索抓取（不共享已见 URL 集合）并独立裁决保留/剔除，最后融合幸存候选。
- **综合判定与增量重规划（`finalize` + `replan`）**：`finalize` 汇总记忆与结构化发现并判断是否需要补查；`replan` 为纯规则节点，保留已完成子任务结果，仅追加 `gap_*` / `followup_*` 子任务并重算执行组。
- **多源搜索与混合抓取**：搜索支持 Serper / 阿里云 IQS / DuckDuckGo / Wikipedia / Bocha（兼容 SerpApi）；抓取默认 `HybridFetcher`（`Simple -> Jina(direct) -> Jina(browser)`）。

---

## 2. 实际 5 节点主流程

主图定义在 [deepresearch/graph.py](deepresearch/graph.py)：

| 节点 | 文件 | 实际使用的模型/逻辑 | 核心输入 → 输出 |
|---|---|---|---|
| `parse_claims` | [parse_claims.py](deepresearch/nodes/parse_claims.py) | 主模型 `llm`（默认 `qwen3.5-plus`） | 问题 + 匹配的 `plan_tips` → `research_brief`、`subtasks`（`queries=[]`）、`parallel_groups` |
| `review_plan` | [review_plan.py](deepresearch/nodes/review_plan.py) | `flash_llm or llm` | 简报 + DAG → 补齐 `hard_constraints`、确定 `group_strategy`、产出 `plan_review` |
| `execute_subtasks` | [execute_subtasks.py](deepresearch/nodes/execute_subtasks.py) | `flash_llm or llm` | `parallel_groups` + `plan_review` + 历史记忆 → `subtask_findings`、`documents`、`execution_memory`、`task_packets`、`worker_artifacts` |
| `finalize` | [finalize.py](deepresearch/nodes/finalize.py) | `flash_llm`（见 `graph.py`） | 执行记忆 + `subtask_findings` + 文档轻量索引 → `final_answer`、`needs_followup`、`research_gaps`、`queries`、`iteration+1` |
| `replan` | [replan.py](deepresearch/nodes/replan.py) | 纯程序规则（无 LLM） | `research_gaps` + `queries` → 追加增量补查子任务、重算 `parallel_groups` |

### 2.1 子任务内部闭环（`execute_subtasks`）

对当前并行组内尚未产出结果的每个子任务，内部执行如下步骤：

```text
[1] 占位符替换（用前序 candidates[0] 替换 [STx]） + build_task_packet()
      ↓
[2] 查询生成：
      - 首次尝试 (attempt=0)：_generate_queries()（按 problem_type 套 A/E/V 模板，跳过 query_optimize）
      - 失败重试 (attempt=1)：_optimize_queries_for_subtask()（带失败诊断调用 _reflect_and_expand）
      ↓
[3] 原子流水线 (_search_fetch_compress)：
      多源搜索（每条 query 默认取前 3 条，受 max_docs 上限控制）
      → 并发抓取（HTML 关键词切块选段 / PDF 前 5 页）
      → 抓完即刻 compress_doc()（最多读前 2,000 字符）
      ↓
[4] 结构化抽取 (_extract_structured_findings) + 融入规划阶段 guess_answer
      ↓
[5] 候选分支独立核验 (_verify_candidates_in_isolation)：
      每个候选各自独立走：生成验证词 → 独立检索抓取压缩 → 裁决保留/剔除 → 融合幸存者
      ↓
[6] 局部决策：
      - 有幸存候选 → 结束本子任务，写入 ExecutionMemory
      - 无幸存候选且未达 max_retries(默认1) → _failure_reflect_subtask() 产出诊断，回到 [2] 重试
```

### 2.2 全局补查与终止条件（`finalize` → `replan`）

- `finalize` 输出 `needs_followup` 后，只有同时满足以下三个条件才会进入补查循环：
  1. 模型判定 `needs_followup == True`
  2. `iteration + 1 < max_iterations`（默认 `max_iterations = 4`，含首轮）
  3. 给出的 `followup_queries` 非空（最多保留 6 条）
- `replan` 不会清空已有结果：原有已完成子任务保存在 `subtask_findings` 中，下一轮进入 `execute_subtasks` 时自动跳过，仅运行新增的 `gap_*` 或 `followup_*` 子任务。

---

## 3. 代码中存在但未接入当前主流程的模块

便于排查与后续二次开发时区分“已启用能力”和“保留/历史代码”：

| 模块 / 文件 | 说明 |
|---|---|
| `reflect_search_results()`（位于 [query_optimize.py](deepresearch/nodes/query_optimize.py)） | 基于 LLM 对搜索结果做相关性打分重排，当前 `execute_subtasks` 主流程未调用 |
| `make_query_optimize_node*`（位于 [query_optimize.py](deepresearch/nodes/query_optimize.py)） | 独立查询优化图节点，当前仅复用其内部 `_reflect_and_expand()` 用于重试阶段 |
| `search_result_filter_prompt` / `subtask_guess_prompt`（位于 [execute_subtasks.yaml](deepresearch/prompts/execute_subtasks.yaml)） | 已定义 Prompt，当前主代码未接入调用 |
| [deepresearch/nodes/retrieve.py](deepresearch/nodes/retrieve.py) | 旧版独立检索节点，不在当前 5 节点主图中 |
| [deepresearch_graph.mmd](deepresearch_graph.mmd) | 历史 6 节点旧流程图，已落后于 `graph.py` |

---

## 4. 搜索层与抓取层

### 4.1 多源搜索（[search_tool.py](deepresearch/tools/search_tool.py)）

- 支持源：`serper`（别名 `google`）、`iqs`（`aliyun_iqs` / `aliyun-iqs`）、`duckduckgo`（`ddg`）、`wikipedia`（`wiki`）、`bocha`，以及兼容 `serpapi[:engine]`。
- 聚合逻辑：并发请求各源 → 统一转 `SearchResult` → URL 归一化去重 → 轮询交错合并（round-robin）保证来源多样性。
- 说明：默认多源列表为 `serper,iqs,duckduckgo,wikipedia`；缺少对应 API Key 的源会自动跳过，全部不可用时回退 `DuckDuckGoSearcher`。

### 4.2 网页与文档抓取（[fetch_tool.py](deepresearch/tools/fetch_tool.py)）

| 抓取器 | 说明 |
|---|---|
| `SimpleFetcher` | `httpx` + `BeautifulSoup` 抓 HTML；`pypdf` 抽 PDF（**默认仅取前 5 页**）；HTML 按 `query` 做轻量关键词切块选段 |
| `JinaReaderFetcher` | 通过 Jina Reader 网关提取正文，支持 `direct` / `browser` 引擎与 token 预算控制 |
| `HybridFetcher`（默认） | 顺序回退：`SimpleFetcher -> Jina(direct) -> Jina(browser)` |

默认选段与压缩截断参数：
- 网页正文上限 `FETCH_MAX_CHARS=12000`
- 切块选段：`FETCH_QUERY_CHUNK_SIZE=800`、`FETCH_QUERY_CHUNK_OVERLAP=120`、`FETCH_QUERY_TOPK=3`（按关键词命中数选前 3 个正分块，无命中则回退原文）
- 压缩输入上限：`compress_doc` 默认最多读取前 `2000` 字符

---

## 5. 环境变量配置

在仓库根目录创建 `.env`（已被 `.gitignore` 忽略）：

```env
# ── LLM ──
DASHSCOPE_API_KEY=YOUR_DASHSCOPE_KEY
DEEPRESEARCH_MODEL=qwen3.5-plus
DEEPRESEARCH_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
DEEPRESEARCH_TEMPERATURE=0.2
ENABLE_THINKING=false

# 轻量模型（review_plan / execute_subtasks / finalize）
FLASH_MODEL=qwen-flash
FLASH_TEMPERATURE=0.2

# ── 多源搜索 ──
SEARCH_SOURCES=serper,iqs,duckduckgo,wikipedia
SEARCH_PER_SOURCE_RESULTS=5
SEARCH_MAX_RESULTS=8
SEARCH_TIMEOUT_S=20
SERPER_API_KEY=
SERPER_SAFE=active
IQS_API_KEY=
IQS_BASE_URL=https://cloud-iqs.aliyuncs.com
IQS_ENGINE_TYPE=Generic
IQS_AUTH_MODE=bearer
BOCHA_API_KEY=
SERPAPI_API_KEY=

# ── 抓取（默认 hybrid） ──
FETCH_MODE=hybrid
FETCH_TIMEOUT_S=20
FETCH_MAX_CHARS=12000
FETCH_QUERY_TOPK=3
FETCH_QUERY_CHUNK_SIZE=800
FETCH_QUERY_CHUNK_OVERLAP=120
JINA_READER_BASE_URL=https://r.jina.ai/http://
JINA_API_KEY=
JINA_ENGINE=direct
JINA_RETURN_FORMAT=text
JINA_TOKEN_BUDGET=50000
```

---

## 6. 运行方式

```bash
# 单题评测（默认运行 run_one_eval.py 内置验证题）
python run_one_eval.py

# 实时监控与重复评测（从项目根目录启动，使用当前 Python 环境）
python -m monitor

# 启动 AgentScope Runtime 服务（可选）
python app.py

# 单独测试搜索工具 / 抓取工具
python deepresearch/tools/search_tool.py
python deepresearch/tools/fetch_tool.py
```

打开 [本机监控页](http://127.0.0.1:18765/)。仅打开页面不会启动评测。运行或使用日志问答会调用已配置的服务。

| 操作 | 起点 | 结果 |
|---|---|---|
| 从头重跑 | 在“重跑次数”填入 1–100 的整数 | 按当前配置依次执行内置题，每次从拆题开始，单独写入日志和断点 |
| 断点续跑 | 选择历史记录和已保存的步骤，默认选最新可用断点 | 沿用该步及之前的结果，向后执行一次。尚未保存的并行层会重新执行 |
| 停止整批 | 当前监控页启动的批次 | 停止本次执行，取消剩余次数，保留已写好的断点 |

记录默认存放在仓库上一级的 `runs/`。每次运行对应 `<运行名>.log`、`<运行名>.meta.json` 和 `checkpoints/<运行名>/`。可用 `DEEPRESEARCH_RUNS_DIR` 指定目录，用 `MONITOR_PORT` 设置端口。请避免将记录和密钥提交到 Git。

评测进程异常退出时，本批后续运行会取消。正常退出仅表示执行完成，答案仍需对照证据核查。改过上游步骤时，选择改动前的断点或从头重跑，避免沿用旧结果。


---

## 7. 关键文件索引

| 文件 | 职责 |
|---|---|
| [deepresearch/graph.py](deepresearch/graph.py) | 5 节点主图定义与 `replan` 条件路由 |
| [deepresearch/state.py](deepresearch/state.py) | `DeepResearchState` 状态定义 |
| [deepresearch/schemas.py](deepresearch/schemas.py) | `SearchResult` / `Document` / `SubtaskResult` 数据模型 |
| [deepresearch/config.py](deepresearch/config.py) | LLM/Flash 配置加载与实例创建 |
| [deepresearch/nodes/parse_claims.py](deepresearch/nodes/parse_claims.py) | 子任务 DAG 拆解与拓扑分层 |
| [deepresearch/nodes/review_plan.py](deepresearch/nodes/review_plan.py) | 执行前计划审查、补约束与策略控制 |
| [deepresearch/nodes/execute_subtasks.py](deepresearch/nodes/execute_subtasks.py) | 分层执行、检索抓取压缩流水线、候选独立核验与局部重试 |
| [deepresearch/nodes/finalize.py](deepresearch/nodes/finalize.py) | 汇总推理、最终回答与补查决策 |
| [deepresearch/nodes/replan.py](deepresearch/nodes/replan.py) | 增量补查子任务生成与重分组（纯规则） |
| [deepresearch/nodes/query_optimize.py](deepresearch/nodes/query_optimize.py) | `_reflect_and_expand`（重试调用）与未接入的 `reflect_search_results` |
| [deepresearch/context_manager.py](deepresearch/context_manager.py) | `TaskPacket` 与 `CandidatePacket` 上下文裁剪构造 |
| [deepresearch/memory.py](deepresearch/memory.py) | `ExecutionMemory`、`StepRecord` 与组级摘要压缩 |
| [deepresearch/plan_tips.py](deepresearch/plan_tips.py) | 基于问题特征匹配的启发式规划经验库 |
| [deepresearch/prompt_loader.py](deepresearch/prompt_loader.py) | 加载 `deepresearch/prompts/*.yaml` 模板 |
| [deepresearch/tools/search_tool.py](deepresearch/tools/search_tool.py) | 多源并发搜索与交错合并 |
| [deepresearch/tools/fetch_tool.py](deepresearch/tools/fetch_tool.py) | Simple / Jina / Hybrid 网页与 PDF 抓取 |
| [deepresearch/tools/compress.py](deepresearch/tools/compress.py) | 单文档相关要点压缩（原子流水线组件） |
| [run_one_eval.py](run_one_eval.py) | 单题运行与调试入口 |

---

## 8. 常见问题

- **某搜索源返回 0 条**：检查 `source_errors`，常见原因为网络超时、代理未通或未配置对应 Key。
- **PDF 搜到了但抽不到关键句**：`SimpleFetcher._parse_pdf` 默认只读取前 5 页；长 PDF 中靠后的关键段落需依赖其他网页来源或扩展解析策略。
- **普通网页选了 3 段但关键句仍丢失**：3 个 800 字符分块合计可达 ~2,400 字符，而 `compress_doc` 默认仅截取前 2,000 字符。
- **`finalize` 报 `data_inspection_failed` (400)**：开启 `SERPER_SAFE=active` 并调低 `FETCH_MAX_CHARS`。
- **增量补查不会重跑旧子任务**：已完成子任务保留在 `subtask_findings` 中，新一轮自动跳过，只跑 `replan` 新增的 `gap_*` / `followup_*` 任务。
