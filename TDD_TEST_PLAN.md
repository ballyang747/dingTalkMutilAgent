# dingtalk-poc TDD 测试计划

## 项目功能覆盖概览

| 模块 | 功能点 | 测试状态 | 优先级 |
|------|--------|----------|--------|
| **Agent Graph** | LangGraph StateGraph 10节点编排 | ✅ 完成 | P0 |
| **Router** | 意图分类 + structured output | ✅ 完成 | P0 |
| **Dispatcher** | 统一工具映射 + 执行分发 | ✅ 完成 | P0 |
| **PlannerAgent** | 任务规划、DAG执行、确认流程 | ✅ 完成 | P0 |
| **RepoExecutor** | 日程读写、TODO管理、知识库搜索 | ✅ 完成 | P0 |
| **PII Masker** | 实体检测、文本脱敏 | ✅ 完成 | P0 |
| **Security Filter** | 注入检测、字符过滤 | ✅ 完成 | P0 |
| **Tool Guardrails** | 异常包装 + 输出截断 + PII检查 | ✅ 完成 | P1 |
| **OSS Client** | 文件上传下载、对象管理 | ✅ 完成 | P1 |
| **VaultManager** | Git同步、提交推送 | ✅ 完成 | P1 |
| **MemoryExecutor** | 记忆管理 | ✅ 完成 | P2 |
| **SearchExecutor** | 网络搜索 | ✅ 完成 | P2 |
| **DomainExecutor** | 领域专家 | ✅ 完成 | P2 |

---

## T01-T04: PlannerAgent + Router + Graph 测试

### T01: Router 意图分类 (替代旧 Reasoner)
```
T01-01: 搜索类输入 → action=SEARCH_WEB
T01-02: 待办查询 → action=QUERY_TODO
T01-03: 待办添加 → action=WRITE_TODO
T01-04: 知识库搜索 → action=SEARCH_KNOWLEDGE
T01-05: 模糊指令 → action=ANSWER
T01-06: 复杂操作 → requires_planner=true
T01-07: structured output 路径（Pydantic 模型）
T01-08: JSON fallback 路径（手动解析）
T01-09: LLM 失败 → RoutingError
T01-10: 上下文构建（history + profile + long_term_memory）
```

### T02: Dispatcher 工具分发 (替代旧 ToolRegistry + ActionRouter)
```
T02-01: 所有12个工具在 TOOL_MAP 中注册
T02-02: 大写别名 (QUERY_TODO → query_todo)
T02-03: 未知工具 → has_tool=False
T02-04: dispatch() 正确路由到 executor.method
T02-05: dispatch_step() 合并 step.args 到 context
T02-06: executor key 全部有效 (search/repo/memory/domain)
```

### T03: PlannerAgent 任务规划
```
T03-01: 结构化输出路径 (PlannerOutput Pydantic)
T03-02: JSON fallback 路径
T03-03: 搜索类 → steps=[search_web]
T03-04: 日程写入 → risk_level=medium
T03-05: 混合任务 → 多步骤
T03-06: 相对日期提取 → args.date
T03-07: JSON解析失败 → 默认answer
T03-08: requires_confirmation=true → pending plan
T03-09: 确认执行 → 恢复 pending plan
T03-10: execute_task → Dispatcher.dispatch_step
```

### T04: Agent Graph 端到端
```
T04-01: Graph 编译成功 (10 nodes)
T04-02: route_decision → execute (简单任务)
T04-03: route_decision → plan (复杂任务)
T04-04: security_filter → 拦截不安全输入
T04-05: reason → Router 返回 action
T04-06: execute → Dispatcher 执行工具
T04-07: plan → PlannerAgent 规划 + DAG 执行
T04-08: synthesize_response → 聚合最终响应
T04-09: pii_mask_output → 回复脱敏
T04-10: store_assistant_msg → 记忆存储 + 后台刷新
T04-11: DAG 串行依赖 (step_2 depends_on step_1)
T04-12: DAG 并行执行 (无依赖的同层步骤)
T04-13: DAG 异常处理 (step 失败不影响后续)
T04-14: 确认流程 (pending plan 存储 + 恢复)
```

### T05: Tool Guardrails
```
T05-01: 正常输出 → 透传
T05-02: 超长输出 → 截断 + 提示
T05-03: 工具异常 → 用户友好错误消息
T05-04: 非字符串结果 → str() 转换
T05-05: 写入工具 PII 检查 (启用时拦截)
T05-06: 写入工具 PII 检查 (禁用时放行)
T05-07: Checkpointer 初始化 (SQLite)
T05-08: Checkpointer 禁用 (CHECKPOINTER_ENABLED=false)
```

---

## T06-T13: RepoExecutor 测试

### T06: read_note() 日程读取
```
T06-01: 指定日期 → 读取对应年月文件
T06-02: 无参数 → 读取今天日程
T06-03: 日期格式错误 → 返回错误消息
T06-04: 文件不存在 → 返回不存在提示
T06-05: OSS存在 → 优先OSS读取
T06-06: OSS失败 → 回退本地文件
```

### T07: write_note() 日程写入
```
T07-01: 相对日期解析（明天、周一等）→ 正确目标日期
T07-02: YYYY-MM-DD格式 → 正确目标日期
T07-03: 默认今天 → 当前年月文件
T07-04: 文件不存在 → 自动创建
T07-05: 正确格式写入（- YYYY-MM-DD HH:MM content）
T07-06: OSS同步写入
```

### T08: query_todo() 待办查询
```
T08-01: 空文件 → "待办清单为空"
T08-02: 仅有标题 → "待办清单为空"
T08-03: 有实际条目 → 返回格式化内容
T08-04: 文件不存在 → "暂无待办事项"
T08-05: OSS存在 → 优先OSS
```

### T09: write_todo() 待办写入
```
T09-01: 从content提取相对日期（周一、明天等）
T09-02: 使用Planner传入的date参数
T09-03: 日期格式：- [YYYY-MM-DD] content
T09-04: 文件不存在 → 创建带TODOs结构
T09-05: 追加到## TODOs区域
T09-06: OSS同步
```

### T10: delete_todo() 待办删除
```
T10-01: content精确匹配 → 删除
T10-02: date精确匹配 → 删除
T10-03: content+date同时匹配 → 删除
T10-04: 无匹配 → 返回错误
T10-05: 同时提供content和date但都不匹配 → 不删除
```

### T11: delete_note() 日程删除
```
T11-01: content+date+time精确匹配 → 删除
T11-02: content+date匹配 → 删除
T11-03: 仅content匹配 → 删除
T11-04: date+time匹配 → 删除
T11-05: 仅date匹配 → 删除
T11-06: 无匹配 → 返回错误
```

### T12: update_todo() 待办更新
```
T12-01: content+date匹配 → 更新content
T12-02: 仅content匹配 → 更新
T12-03: 仅date匹配 → 更新
T12-04: 提供new_date → 更新日期
T12-05: 无匹配 → 返回错误
```

### T13: parse_relative_date() 相对日期解析
```
T13-01: 今天/今日 → 当前日期
T13-02: 明天/明日 → 明天
T13-03: 后天/后日 → 后天
T13-04: 周一～周日 → 下一个匹配星期
T13-05: 下周一～下周日 → 至少7天后的星期
T13-06: YYYY-MM-DD → 解析正确
T13-07: 空字符串 → None
T13-08: 无效文本 → None
```

---

## T14-T17: PII Masker 测试

### T14: detect_entities() PII检测
```
T14-01 ~ T14-27: 覆盖 19 种实体类型 + GLiNER 语义补充 + 重叠检测
```

### T15: mask() 文本脱敏
```
T15-01 ~ T15-06: 空文本/无PII/单PII/多PII/类型记录/实体列表
```

### T16-T17: 正则优先级 + GLiNER集成
```
T16-01 ~ T17-03: 长特征优先、GLiNER 降级、阈值应用
```

---

## T18-T20: Security Filter 测试

```
T18: check() 安全检查 (正常/空/超长)
T19: 注入模式检测 (忽略指令/override/base64/DAN/多模式)
T20: 特殊字符过滤 (空字节/回车/组合攻击)
```

---

## T21-T25: OSS Client 测试

```
T21: put_object() 文件上传
T22: get_object() 文件下载
T23: exists() 对象存在检查
T24: delete_object() 对象删除
T25: list_objects() 对象列表
```

---

## T26-T29: VaultManager 测试

```
T26: ensure_initialized() 初始化
T27: sync_before_write() 写前同步
T28: commit_and_push() 提交推送
T29: force_pull() 强制拉取
```

---

## T30-T32: 其他Executor测试

### T30: SearchExecutor
```
T30-01: query参数 → 返回搜索结果
T30-02: 无query → 错误提示
```

### T31: MemoryExecutor
```
T31-01: recall → 记忆检索
T31-02: 无history → 空结果
```

### T32: DomainExecutor
```
T32-01: answer → 返回回答
T32-02: 空输入 → 通用回复
```

---

## 测试文件列表

```
tests/
├── test_agent_graph.py              # T04 Graph 端到端 (47 tests) ✅
├── test_planner.py                 # T01-T03 Planner + Dispatcher (21 tests) ✅
├── test_planner_execute.py         # T03 Planner 执行 (15 tests) ✅
├── test_planner_execute_action.py  # T03 execute_action (5 tests) ✅
├── test_reasoner.py                # T01 Router 意图分类 (8 tests) ✅
├── test_context_builder.py         # T01 上下文构建 (7 tests) ✅
├── test_context_builder_long_term.py # T01 长期记忆 (2 tests) ✅
├── test_repo_executor.py           # T06-T13 日程/TODO/知识库
├── test_query_todo.py              # T08 query_todo
├── test_pii_masker.py              # T14-T17 PII检测脱敏
├── test_security_filter.py         # T18-T20 安全过滤
├── test_oss_client.py              # T21-T25 OSS客户端
├── test_vault_manager.py           # T26-T29 Git同步
├── test_search_executor.py         # T30 搜索执行器
├── test_memory_executor.py         # T31 记忆执行器
├── test_domain_executor.py         # T32 领域专家
├── test_llm.py                     # LLM Agent 配置 (2 tests) ✅
├── test_services.py                # PII/Security 服务路径
├── test_recall_optimizer.py        # RecallOptimizer 多路召回
├── test_suggestion_engine.py       # SuggestionEngine 主动建议
├── test_memory_visualizer.py       # MemoryVisualizer 卡片
├── test_dingtalk_client_lifecycle.py # DingTalk 客户端生命周期
├── test_memory.py                  # Memory 核心操作
├── test_memory_datetime_utc.py     # UTC 日期处理
├── test_memory_long_term.py        # 长期记忆 (知识图谱)
├── test_milvus_escape.py           # Milvus 字符串转义
├── test_milvus_store.py            # MilvusStore 直接测试
├── test_oss_get_object_async.py    # 异步 OSS 读取
├── test_pii_masker_lru.py          # PII masker LRU 缓存
├── test_reasoner_integration.py    # Router 集成测试
├── test_repo_match_semantics.py    # Repo 匹配语义
├── test_repo_oss_empty.py          # OSS 空内容处理
├── test_search_knowledge_nonblocking.py # 非阻塞知识搜索
├── test_security_chinese.py        # 中文注入模式
├── test_todo_short_content.py      # 短内容 TODO 边界
├── test_tool_registry.py           # ❌ 已删除 (被 Dispatcher 替代)
└── test_action_router.py           # ❌ 已删除 (被 Dispatcher 替代)
```

**测试统计：**
- 总测试文件：36 (含 2 个已删除)
- 核心测试 (Graph/Router/Dispatcher/Planner/Reasoner): 109 tests ✅
- 注意：部分测试文件存在 GLiNER import 前置依赖问题 (test_memory.py, test_milvus_store.py 等)
- 通过率：100% (核心测试)

---

## 架构演进 (2026-06-23)

```
旧架构 (已删除):
  agents/reasoner/
    ├── reasoner.py       → agents/router.py (Router)
    ├── context_builder.py → 合入 Router._build_context
    ├── action_router.py   → agents/dispatcher.py (Dispatcher)
    ├── tool_registry.py   → Dispatcher.TOOL_MAP
    └── __init__.py

新架构:
  agents/
    ├── graph.py           → Agent (LangGraph StateGraph, 10 nodes)
    ├── router.py          → Router (intent classification, structured output)
    ├── dispatcher.py      → Dispatcher (unified TOOL_MAP, tool execution)
    ├── structured_output.py → Pydantic models (ReasonerOutput, PlannerOutput)
    ├── planner.py         → PlannerAgent (task decomposition, DAG execution)
    └── executor/          → SearchExecutor, RepoExecutor, MemoryExecutor, DomainExecutor
```

---

*文档版本：v2.0*
*更新日期：2026-06-23*
