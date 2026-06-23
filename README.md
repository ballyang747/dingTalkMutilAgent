# 钉钉 Multi-Agent 技术支持助手

基于 LangGraph 的多 Agent 协作系统：钉钉消息 → 意图分类 → 工具执行（联网搜索 / 日程待办 / 记忆）→ 隐私脱敏回复。

> 本仓库当前为 **MVP 垂直切片**：从设计文档从零搭建，端到端跑通三条价值链。详见 [`docs/superpowers/specs/2026-06-23-dingtalk-mvp-design.md`](docs/superpowers/specs/2026-06-23-dingtalk-mvp-design.md)。

---

## 功能

- **联网搜索问答**：DashScope `enable_search` 内置搜索 + 整合回答
- **日程 / TODO 管理**：自然语言记录与查询，相对日期解析（今天/明天/下周三/ISO），OSS 多端同步 + 本地回退
- **多轮记忆**：Milvus 向量存储 + 召回，`SqliteSaver` 持久化 graph 状态
- **PII 双向脱敏**：正则 21 类实体 + GLiNER 语义补充（人名/地址），输入与输出均脱敏，原始内容不落库
- **安全过滤**：长度限制、提示词注入检测、控制字符过滤
- **多 Agent 协作**：Router 意图分类 → Dispatcher 工具路由 → Planner DAG 并行执行

## 架构

```
钉钉 Stream → chat_callback → graph.ainvoke()
 ① security_filter   长度/特殊字符/注入检测
 ② pii_mask_input    正则优先 + GLiNER；JSON 跳过
 ③ store_user_msg    脱敏消息写 Milvus
 ④ build_context     Milvus 召回历史 + 构建上下文
 ⑤ reason            Router 意图分类 → action
   ├ execute          简单任务：Dispatcher 单步执行
   └ plan             复杂任务：Planner 产 steps → DAG (拓扑排序 + asyncio.gather)
 ⑦ synthesize_response 聚合 results → 最终回复（去重）
 ⑧ pii_mask_output   回复脱敏
 ⑨ store_assistant_msg 脱敏回复写 Milvus
 ⑩ END               回复钉钉
```

**存储分层：**

| 存储 | 角色 | 内容 |
|------|------|------|
| Milvus | 长期记忆 | 脱敏消息 + 向量 + 元数据 |
| OSS | 多端共享源 | 日程/知识库 Markdown（source of truth）|
| `vault/{日程,知识库}/` | 本地缓存 | Markdown 本地副本，OSS 失败回退 |
| `data/checkpoints.sqlite` | LangGraph 状态 | 图执行状态快照，按 session 恢复 |

> 无 Git 同步方案——多端同步统一由 OSS 承担。

## 项目结构

```
ding_talk_helper/
├── agents/
│   ├── graph.py              # LangGraph StateGraph (10 节点) + guardrails + checkpointer
│   ├── router.py             # 意图分类 (structured output + fallback)
│   ├── dispatcher.py         # TOOL_MAP (12 工具) + dispatch_step
│   ├── structured_output.py  # Pydantic: ReasonerOutput/PlannerOutput/PlanStepOutput
│   ├── planner.py            # PlannerAgent + execute_plan (DAG)
│   ├── llm.py                # ChatOpenAI + DashScope (enable_search)
│   ├── executor/{search,repo,memory,domain}.py
│   └── memory/{milvus_store,embedding}.py
├── services/{pii_masker,security,oss_client}.py
├── dingtalk/client.py        # Stream 客户端
├── tests/                    # 63 单元测试 + 3 集成测试（默认跳过）
├── config.py / main.py
├── requirements.txt / pytest.ini
└── docs/                     # 设计文档与实现计划
```

## 快速开始

### 1. 安装依赖

```bash
python -m pip install -r requirements.txt
```

> `gliner` 会拉取 `torch`（体积较大）。若仅跑单元测试，可暂不装 `oss2`/`langgraph-checkpoint-sqlite`（代码均有降级回退）。

### 2. 配置环境变量

```bash
cp .env.example .env
# 填入真实凭据：DINGTALK_APP_KEY/SECRET、LLM_API_KEY、EMBEDDING_API_KEY、
#              Milvus、OSS、(可选) VAULT_GITEE_TOKEN 等
```

关键配置项见 [`.env.example`](.env.example)。PII 模型需下载 `knowledgator/gliner-pii-small-v1.0` 到 `models/gliner-pii-small-v1.0/`。

### 3. 运行测试

```bash
# 单元测试（默认跳过集成测试）
python -m pytest -q

# 集成测试（需真实凭据，会调用真实 LLM/Milvus/OSS/钉钉）
python -m pytest -m integration -v
```

### 4. 启动服务

```bash
python -m uvicorn main:app --reload
# 健康检查：GET http://127.0.0.1:8000/health
```

启动时会自动：装配组件、`MilvusStore.ensure_collection()`、（凭据齐全时）启动钉钉 Stream。凭据为空或占位符时跳过 Stream，应用仍可启动。

## 当前状态与限制

- ✅ **63 个单元测试通过**（PII / Security / OSS / Milvus / Router / Dispatcher / Planner / Executors / Graph）
- ⚠️ **集成测试从未真跑**：`tests/test_integration_smoke.py` 默认跳过。真实 LLM 链路（Router/Planner 结构化输出、DashScope `enable_search`、真实 Milvus/OSS/钉钉）需填好 `.env` 后用 `pytest -m integration -v` 验证
- ⚠️ **GLiNER 在部分环境段错误**：`import gliner` 可能崩溃进程。此时 PII 自动降级为纯正则；需重装 torch/gliner 才能启用语义脱敏
- ⚠️ **Checkpointer 依赖未装时降级**：`langgraph-checkpoint-sqlite` 未安装则图编译为无 checkpointer，多轮状态持久化失效，单轮功能不受影响

## 不在 MVP 范围（后续切片）

- Wiki Manager 子系统（LLM Wiki 模式，存储用 OSS）
- 知识库部门级权限控制（`dingtalk_org` / `knowledge_access`）
- Rerank（`qwen3-rerank`）
- `answer_style` 格式化输出
- Milvus `user_profiles` / `knowledge_graph` 表

## 文档

- [设计 spec](docs/superpowers/specs/2026-06-23-dingtalk-mvp-design.md)
- [实现计划](docs/superpowers/plans/2026-06-23-dingtalk-mvp.md)
- [整体规格 SPEC.md](SPEC.md) · [TDD 测试计划](TDD_TEST_PLAN.md) · [PII 脱敏设计](pii-masking-design.md) · [Planner 交接](planner-p1-handoff.md)

## 技术栈

Python 3.11 · FastAPI · LangGraph · langchain-openai (DashScope) · pymilvus · oss2 · gliner · dingtalk-stream · pytest
