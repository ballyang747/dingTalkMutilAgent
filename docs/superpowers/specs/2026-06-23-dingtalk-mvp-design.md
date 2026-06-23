# 钉钉 Multi-Agent 助手 — MVP 设计

> 从零搭建的最小可运行垂直切片。基于已有 `SPEC.md` / `TDD_TEST_PLAN.md` / `pii-masking-design.md` / `planner-p1-handoff.md`，本文档定义 MVP 的范围、架构与落地路径。

- 日期：2026-06-23
- 状态：待实现
- 关系：本仓库此前仅含设计文档、无任何代码。本 spec 是首个实现周期的起点。

---

## 1. 目标与范围

### 1.1 目标
端到端跑通钉钉消息 → 意图分类 → 工具执行 → 脱敏回复的完整链路，覆盖三条价值链：

1. **联网搜索问答**（SearchExecutor + DashScope `enable_search`）
2. **日程/TODO 记录**（RepoExecutor，本地 Markdown + OSS）
3. **多轮记忆**（MemoryExecutor + Milvus + DashScope embedding）

### 1.2 真实外部依赖（用户已确认可用）
- DashScope API Key（LLM + embedding + 联网搜索）
- 钉钉企业应用 App Key/Secret（Stream 回调）
- Milvus（向量存储）
- 阿里云 OSS（日程/知识库共享存储）
- GLiNER 模型 `gliner-pii-small-v1.0`（需下载到 `models/`）

### 1.3 MVP 包含
- LangGraph `StateGraph` 10 节点全异步流水线 + `SqliteSaver` checkpointer
- Router（结构化意图分类）+ Dispatcher（统一 `TOOL_MAP`）+ Planner（DAG 执行）
- SearchExecutor / RepoExecutor / MemoryExecutor / DomainExecutor
- PII 双向脱敏（正则优先 + GLiNER 补充）
- Security 过滤（长度/注入/特殊字符）
- OSSClient + RepoExecutor 的 OSS 优先 / 本地回退
- Tool guardrails（异常包装 + 输出截断 + 可选写操作 PII 检查）

### 1.4 明确不进 MVP（后续切片）
- ~~Vault Git 同步~~：**已删除**，不再考虑 Git 方案。多端同步统一由 OSS 承担。
- Wiki Manager 子系统：留后期；**存储用 OSS，不用 Git**。
- 知识库部门级权限控制（`dingtalk_org` / `knowledge_access`）
- Rerank（`qwen3-rerank`）
- `answer_style` 格式化输出
- Milvus 的 `user_profiles` / `knowledge_graph` 表

---

## 2. 架构

按 `SPEC.md` 第六节实现真正的 LangGraph `StateGraph`，10 个节点、全异步（FastAPI + 钉钉 Stream async）。状态用 `TypedDict`（`PlanState`）。按 `session_id` 用 `SqliteSaver` 做 checkpointer 支持多轮恢复。

Planner 产出的 `steps` 带 `depends_on`，由 `_execute_dag()` 拓扑排序 + `asyncio.gather` 并行执行；每个 tool 调用经 `_apply_guardrails()`。

### 2.1 数据流（10 节点）
```
钉钉 Stream → chat_callback → graph.ainvoke(state)
 ① security_filter   长度/特殊字符/注入检测；不安全 → 直接返回拒答
 ② pii_mask_input    正则优先 + GLiNER；JSON 跳过；产出脱敏文本
 ③ store_user_msg    脱敏消息写 Milvus（含 embedding、importance 初值）
 ④ build_context     Milvus 召回历史 + 构建上下文（profile/graph 留后期，先空）
 ⑤ reason            Router 意图分类 → action；决定 execute / plan 分支
   ├ execute          简单任务：Dispatcher 单步执行
   └ plan             复杂任务：Planner 产 steps → _execute_dag (拓扑+并行)
                       requires_confirmation=true → 存 pending plan，返回确认提示
 ⑦ synthesize_response 聚合 results → 最终回复
 ⑧ pii_mask_output   回复脱敏（双向）
 ⑨ store_assistant_msg 脱敏回复写 Milvus
 ⑩ END               回复钉钉；SqliteSaver 持久化 graph state
```

### 2.2 模块划分（单一职责、可独立测试）
```
dingtalk-poc/
├── agents/
│   ├── graph.py             # StateGraph 构建 + 10 节点 + _apply_guardrails + _execute_dag
│   ├── router.py            # Router: 意图分类 (structured output + JSON fallback)
│   ├── dispatcher.py        # Dispatcher: TOOL_MAP + dispatch_step(合并 step.args)
│   ├── structured_output.py # Pydantic: ReasonerOutput/PlannerOutput/PlanStepOutput
│   ├── planner.py           # PlannerAgent: plan() + execute_plan() DAG
│   ├── llm.py               # ChatOpenAI + DashScope (enable_search)
│   └── executor/{search,repo,memory,domain}.py
├── agents/memory/{milvus_store,embedding}.py   # reranker 留后期
├── services/{pii_masker,security,oss_client}.py # dingtalk_org/knowledge_access 留后期
├── dingtalk/client.py       # Stream 客户端
├── config.py / main.py / requirements.txt
├── tests/                   # 按 TDD_TEST_PLAN
├── models/gliner-pii-small-v1.0/   # 需下载
├── data/checkpoints.sqlite  # LangGraph 状态
└── vault/{日程,知识库}/      # RepoExecutor 本地 Markdown 缓存
```

### 2.3 组件职责
- **Router**：意图分类 → action（SEARCH_WEB/QUERY_TODO/WRITE_TODO/SEARCH_KNOWLEDGE/ANSWER…），`.with_structured_output(ReasonerOutput)` + JSON fallback。
- **Dispatcher**：`TOOL_MAP`（12 工具 → `(executor_key, method)`），大写别名归一化，`dispatch_step` 合并 `step.args` 进 context。
- **Planner**：产 `PlanStep[]{id,tool,args,depends_on,reason}`；DAG 执行；`requires_confirmation` 走 pending plan。
- **SearchExecutor**：`llm_with_search.ainvoke(query)`，`query` 取自 context，缺省 fallback `user_input`。
- **RepoExecutor**：`read_note/write_note/query_todo/write_todo/delete_todo/update_todo/delete_note` + `parse_relative_date`；OSS 优先、本地文件回退。
- **MemoryExecutor**：Milvus store/recall + DashScope embedding。
- **DomainExecutor**：简单 LLM 兜底回答。
- **PIIMasker**：正则优先 + GLiNER 补充，JSON 跳过，`lru_cache`，双向脱敏。
- **Security**：长度/注入模式/特殊字符过滤。
- **OSSClient**：put/get/exists/delete/list。

### 2.4 存储分层
| 存储 | 角色 | 存什么 | 谁读写 | 配置 |
|------|------|--------|--------|------|
| Milvus | 长期记忆 | 脱敏消息 + 向量 + 元数据，多轮召回 | Memory 节点 / MemoryExecutor | `MILVUS_*` |
| OSS | 多端共享源 | 日程/知识库 Markdown（source of truth） | RepoExecutor | `OSS_*` |
| `vault/{日程,知识库}/` | 本地缓存 | 同一份 Markdown 本地副本，OSS 失败回退 | RepoExecutor | `OBSIDIAN_VAULT_PATH` / `OBSIDIAN_SCHEDULE_FOLDER` |
| `data/checkpoints.sqlite` | LangGraph 状态 | 图执行状态快照，按 `thread_id=session_id` 恢复 | `SqliteSaver` | `CHECKPOINTER_DB_PATH` |

> Milvus 存脱敏消息内容（给召回用）；SQLite 存图运行状态（给恢复执行用）。二者不冲突。无 Git。

---

## 3. 错误处理与降级

- **Tool guardrails**：每个 tool 调用包在 `_apply_guardrails()`——异常→用户友好消息、输出截断 `TOOL_OUTPUT_MAX_LENGTH=4000`、可选写操作 PII 检查 `TOOL_PII_CHECK_WRITES=false`。
- **LLM 失败降级**：Router/Planner 的 structured output 解析失败 → JSON fallback → 再失败 → 默认 ANSWER 兜底，不中断链路。
- **OSS 失败**：RepoExecutor 读写 OSS 失败 → 回退本地文件，记录 warning。
- **Milvus 失败**：memory 节点失败 → 跳过记忆、不阻塞回复（回复优先于记忆）。
- **GLiNER 加载失败**：PIIMasker 降级为纯正则，记录 warning。
- **DAG**：单 step 异常只影响该 step（写入 `results[step.id]=error`），不中断后续无依赖步骤。

---

## 4. 测试策略（TDD，对齐 TDD_TEST_PLAN）

- 框架：`pytest` + `pytest-asyncio`。先写失败测试再实现。
- **隔离外部依赖**：LLM 用 fake/桩；Milvus/OSS/GLiNER 用接口 + 假实现，集成测试单独标记、可选跳过。
- 覆盖分组：Graph 端到端（T04）、Router/Dispatcher/Planner（T01-T03）、Repo CRUD + 相对日期（T06-T13）、PII 双层（T14-T17）、Security（T18-T20）、OSS（T21-T25）、Memory（T30-T32）。DAG 串/并行/异常（T04-11~14）。
- 每个组件可独立测试（单一职责边界）。

---

## 5. 落地步骤（MVP 内部顺序）

1. `git init` + 项目骨架 + `config.py`（从 .env 读全部配置）+ `requirements.txt`。
2. **services 层先 TDD**：`security.py` → `pii_masker.py`（下载 GLiNER 到 `models/`）→ `oss_client.py`。
3. **memory 层**：`embedding.py`（DashScope）→ `milvus_store.py`。
4. **llm.py** + **Router**（T01）+ **Dispatcher**（T02）+ **structured_output.py**。
5. **executors**：search → repo（含 parse_relative_date + OSS）→ memory → domain。
6. **Planner**（T03）+ DAG。
7. **graph.py** 10 节点 + guardrails + checkpointer（T04 端到端）。
8. **dingtalk/client.py** Stream + **main.py** chat_callback。
9. 真实环境联调（钉钉发消息→搜索/记日程/多轮）。

---

## 6. 验证命令

```bash
python -m py_compile agents/graph.py agents/planner.py agents/router.py agents/dispatcher.py agents/executor/*.py
python -m pytest tests/ -v
```

---

## 7. 关键决策记录

- **D1**：从零搭建 MVP 垂直切片（仓库此前无代码），superpowers 走 设计→计划→TDD。
- **D2**：真实服务（DashScope/钉钉/Milvus/OSS/GLiNER）全可用，MVP 跑真链路。
- **D3**：MVP 含搜索 + 日程 + 记忆三条链。
- **D4**：执行架构选真实 LangGraph 10 节点 StateGraph（非简化线性管线），避免后期重写控制流。
- **D5**：彻底去掉 Git 方案；多端同步统一 OSS。Wiki Manager 留后期，后期亦用 OSS。
- **D6**：PII 用正则 + GLiNER；Repo 存储用本地文件 + OSS。
