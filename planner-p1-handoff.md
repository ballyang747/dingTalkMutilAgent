# Planner Agent P1 交接说明

本文档用于给后续 Claude Code / Codex 接手时快速理解本轮 Planner Agent 改动。

## 本轮目标

将原来的“LLM 输出 task list，然后串行执行”的 Planner，升级为 P1 结构化 Planner：

- 增加意图识别字段 `intent`
- 增加结构化步骤 `steps`
- 每个步骤支持 `args`
- 每个步骤支持 `depends_on`
- 增加 `requires_confirmation`
- 增加 `risk_level`
- 增加 `answer_style`
- 执行器可以读取 Planner 生成的参数
- 每一步执行结果会写回 `context["results"]` 和 `context["last_result"]`

## 修改文件

### `agents/planner.py`

主要变化：

1. `ExecutorType` 和 `Task` 改为 `Enum`
2. 新增 `PlanStep`
3. `PlanState` 新增：
   - `intent`
   - `steps`
   - `requires_confirmation`
   - `risk_level`
   - `answer_style`
4. `plan()` 提示词从只返回：

```json
{"tasks": ["search_web", "answer"]}
```

升级为返回：

```json
{
  "intent": "web_search",
  "requires_confirmation": false,
  "risk_level": "low",
  "answer_style": "concise",
  "steps": [
    {
      "id": "step_1",
      "tool": "search_web",
      "args": {"query": "搜索关键词"},
      "depends_on": [],
      "reason": "需要查询最新信息"
    }
  ],
  "reasoning": "简短分析理由"
}
```

5. `execute_task()` 现在接收 `PlanStep`，并将 `step.args` 合并进执行上下文。
6. `execute_plan()` 会逐步写入：
   - `state.results[step.id]`
   - `state.results[step.tool]`
   - `context["last_result"]`
   - `context["results"]`
7. 如果 `requires_confirmation = true`，目前只返回确认提示，不执行实际步骤。

### `agents/executor/search.py`

`search_web()` 优先读取：

```python
context["query"]
```

没有时 fallback 到：

```python
context["user_input"]
```

### `agents/executor/repo.py`

`write_note()` 现在支持结构化参数：

```python
{
  "content": "记录内容",
  "date": "YYYY-MM-DD",
  "time": "HH:MM"
}
```

`search_knowledge()` 优先读取：

```python
context["query"]
```

`read_note()` 继续读取：

```python
context["date"]
```

## 当前限制

1. ~~`depends_on` 字段已经进入 schema，但当前执行仍是串行执行，没有做 DAG 调度。~~ ✅ 已实现 DAG 调度 (2026-06-23，`agents/graph.py` `_execute_dag()`)
2. ✅ `requires_confirmation` 已实现 pending plan 存储，支持用户回复”确认执行”后继续执行 (2026-05-10)。
3. ~~Planner 仍然使用 JSON prompt + 手动解析~~ ✅ 已升级为 Pydantic structured output (`agents/structured_output.py` 中 `PlannerOutput` 模型，JSON fallback 保留)
4. ~~代码仍然没有真正构建 LangGraph `StateGraph`，当前是”结构化 Planner + 串行执行器”。~~ ✅ 已升级为 LangGraph StateGraph (2026-06-23，`agents/graph.py`)

## 建议下一步

优先级建议：

1. ✅ ~~增加 pending plan 存储~~ (已完成 2026-05-10)
2. ✅ ~~升级为 LangGraph StateGraph + DAG 调度~~ (已完成 2026-06-23，`agents/graph.py`)
3. ✅ ~~用 Pydantic structured output 替代手写 JSON 解析~~ (已完成 2026-06-23，`agents/structured_output.py`)
4. ✅ ~~为工具调用增加 Tool Guardrail~~ (已完成 2026-06-23，`agents/graph.py` `_apply_guardrails()`):
   - 输出长度截断
   - PII 再检查
   - 错误统一包装
5. ✅ ~~添加 LangGraph checkpointer~~ (已完成 2026-06-23，`SqliteSaver` + `agents/graph.py`；**2026-06-24 升级 langgraph 1.x 后改用 `AsyncSqliteSaver`**，见 `agents/graph.py:make_checkpointer`；入口节点每轮重置瞬态字段避免跨轮 response 泄漏)

## 验证命令

```powershell
.\.venv\Scripts\python.exe -m py_compile agents\graph.py agents\planner.py agents\router.py agents\dispatcher.py agents\executor\search.py agents\executor\repo.py
.\.venv\Scripts\python.exe -m pytest tests/test_agent_graph.py tests/test_planner.py tests/test_planner_execute.py tests/test_planner_execute_action.py tests/test_reasoner.py -v
```

## 2026-06-23 架构升级

### LangGraph StateGraph (`agents/graph.py`)

整个请求处理流程用 LangGraph StateGraph 编排，10 个节点：

```
security_filter → pii_mask_input → store_user_msg → build_context
→ reason → route_decision
  ├→ execute (简单任务)
  └→ plan (复杂任务 + DAG 执行)
→ synthesize_response → pii_mask_output → store_assistant_msg → END
```

`main.py` 的 `chat_callback` 简化为 8 行，仅调用 `agent.graph.ainvoke()`。

### Router + Dispatcher (`agents/router.py` + `agents/dispatcher.py`)

替代了 `agents/reasoner/` 目录下的 5 个文件：

| 旧文件 | 新位置 |
|--------|--------|
| `reasoner/reasoner.py` | `router.py` (Router) |
| `reasoner/context_builder.py` | 合入 `Router._build_context` |
| `reasoner/action_router.py` | `dispatcher.py` (Dispatcher) |
| `reasoner/tool_registry.py` | `Dispatcher.TOOL_MAP` |

- **Router**: 意图分类，使用 `.with_structured_output(ReasonerOutput)` + JSON fallback
- **Dispatcher**: 统一 `TOOL_MAP`（12 个工具 → executor_key + method_name），支持大写别名

### Pydantic Structured Output (`agents/structured_output.py`)

- `ReasonerOutput`: Router 的 LLM 输出模型
- `PlannerOutput` + `PlanStepOutput`: Planner 的 LLM 输出模型
- 消除了手动 `json.loads()` + markdown 提取

### Tool Guardrails (`agents/graph.py` `_apply_guardrails()`)

- 异常包装: 工具异常 → 用户友好错误消息
- 输出截断: 默认 4000 字符 (`TOOL_OUTPUT_MAX_LENGTH`)
- 可选 PII 检查: 写入工具参数 PII 拦截 (`TOOL_PII_CHECK_WRITES`)

### LangGraph Checkpointer

- `AsyncSqliteSaver` 持久化 graph state per `thread_id=session_id`（langgraph 1.x；同步 `SqliteSaver` 不支持 `ainvoke`）
- 入口节点 `security_filter` 每轮重置 `response/action/results/context/masked_input`，避免 checkpointer 恢复的上一轮 `response` 触发短路、导致后续每轮复述首轮回复
- 配置: `CHECKPOINTER_ENABLED`, `CHECKPOINTER_DB_PATH`

### PlannerAgent 变化

- 删除了 `ExecutorType` 和 `Task` 枚举（Dispatcher 统一处理）
- 删除了 `TASK_EXECUTOR_MAP` 和 `_get_executor`（Dispatcher 替代）
- `plan()` 使用 `.with_structured_output(PlannerOutput)` + JSON fallback
- `execute_task()` 改为调用 `dispatcher.dispatch_step()`

