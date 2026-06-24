# 钉钉 Multi-Agent 技术支持助手

基于 LangGraph 的多 Agent 协作系统：钉钉消息 → 意图分类 → 工具执行（联网搜索 / 日程待办 / 记忆）→ 隐私脱敏回复。

> 本仓库当前为 **MVP 垂直切片**：从设计文档从零搭建，端到端跑通三条价值链。详见 [`docs/superpowers/specs/2026-06-23-dingtalk-mvp-design.md`](docs/superpowers/specs/2026-06-23-dingtalk-mvp-design.md)。

---

## 功能

- **联网搜索问答**：DashScope `enable_search` 内置搜索 + 整合回答
- **日程 / TODO 管理**：自然语言记录与查询，相对日期解析（今天/明天/下周三/ISO/月日），OSS 多端同步 + 本地回退；复选框模板、删除/完成/更新
- **多轮记忆**：Milvus 向量存储 + 召回，`AsyncSqliteSaver` 持久化 graph 状态
- **长期记忆（用户事实）**：mem0 风格——每轮自动抽取可记忆事实（偏好/背景/技能）入库并去重，并自动注入相关事实到上下文；也支持显式"记住X"/"你还记得我什么"
- **重要性 + 时间衰减重排**：召回按 `相似度 + 重要性 × 时效衰减` 重排，近期且重要的消息优先浮出
- **滚动摘要**：长会话超阈值时，LLM 把最旧一批消息压缩成摘要行、删除原消息，避免碎片噪声
- **PII 双向脱敏**：正则 21 类实体 + GLiNER 语义补充（人名/地址），输入与输出均脱敏，原始内容不落库
- **安全过滤**：长度限制、提示词注入检测、控制字符过滤
- **多 Agent 协作**：Router 意图分类 → Dispatcher 工具路由 → Planner DAG 并行执行

## 架构

```
钉钉 Stream → chat_callback → graph.ainvoke()
 ① security_filter   长度/特殊字符/注入检测
 ② pii_mask_input    正则优先 + GLiNER；JSON 跳过
 ③ store_user_msg    脱敏消息写 Milvus（自动打 importance）
 ④ extract_facts     mem0 风格：LLM 抽取可记忆事实 → 去重 → 写 user_facts
 ⑤ build_context     召回对话历史 + 注入相关长期事实；超阈值触发滚动摘要
 ⑥ reason            Router 意图分类 → action
   ├ execute          简单任务：Dispatcher 单步执行
   └ plan             复杂任务：Planner 产 steps → DAG (拓扑排序 + asyncio.gather)
 ⑧ synthesize_response 聚合 results → 最终回复（去重）
 ⑨ pii_mask_output   回复脱敏
 ⑩ store_assistant_msg 脱敏回复写 Milvus
 ⑪ END               回复钉钉
```

**记忆体系分层：**

| 层 | 触发 | 存储 / 作用 |
|------|------|------|
| 对话历史召回 | 每轮自动 | `conversations` collection（按 session），top-5，角色标记 + 去重 + 按时间 |
| 重要性 × 时效重排 | 每轮自动 | 召回按 `sim + 0.3·importance·exp(-age/半衰期)` 重排 |
| 滚动摘要 | 会话 > 阈值 | LLM 压缩最旧一批为 `is_summary` 行并删原消息 |
| 自动事实抽取 | 每轮自动 | `FactExtractor` 抽事实 → 去重 → 写 `user_facts` collection |
| 事实注入上下文 | 每轮自动 | top-3 相关长期事实注入 history（`[长期记忆] …`）|
| 显式事实工具 | "记住X"/"记得我什么" | Router → STORE_FACT / RECALL_FACTS |
| 跨会话消息召回 | — | `MilvusStore.search_by_user`（按 user_id）|

**存储分层：**

| 存储 | 角色 | 内容 |
|------|------|------|
| Milvus `conversations` | 对话记忆 | 脱敏消息 + 向量 + importance + is_summary + 时间 |
| Milvus `user_facts` | 长期事实 | 用户偏好/背景/技能（按 user_id，跨会话）|
| OSS | 多端共享源 | 日程/知识库 Markdown（source of truth）|
| `vault/{日程,知识库}/` | 本地缓存 | Markdown 本地副本，OSS 失败回退 |
| `data/checkpoints.sqlite` | LangGraph 状态 | 图执行状态快照，按 session 恢复 |

> 无 Git 同步方案——多端同步统一由 OSS 承担。

## 项目结构

```
ding_talk_helper/
├── agents/
│   ├── graph.py              # LangGraph StateGraph (11 节点) + guardrails + checkpointer
│   ├── router.py             # 意图分类 (structured output + fallback)
│   ├── dispatcher.py         # TOOL_MAP (14 工具) + dispatch_step
│   ├── structured_output.py  # Pydantic: ReasonerOutput/PlannerOutput/PlanStepOutput
│   ├── planner.py            # PlannerAgent + execute_plan (DAG)
│   ├── fact_extractor.py     # mem0 风格自动事实抽取
│   ├── summary_agent.py      # 滚动摘要 + maybe_summarize 触发器
│   ├── llm.py                # ChatOpenAI + DashScope (enable_search)
│   ├── executor/{search,repo,memory,domain}.py
│   └── memory/
│       ├── __init__.py       # format_history / format_facts / score_importance / rerank_hits / is_duplicate_fact
│       ├── milvus_store.py   # 对话存储 + 跨会话召回 + 摘要操作
│       ├── user_fact_store.py# 长期事实存储
│       └── embedding.py
├── services/{pii_masker,security,oss_client}.py
├── dingtalk/client.py        # Stream 客户端
├── tests/                    # 150 单元测试 + 3 集成测试（默认跳过）
├── config.py / main.py
├── requirements.txt / pytest.ini
└── docs/                     # 设计文档与实现计划
```

## 快速开始

### 1. 创建 conda 环境（国内镜像）

`repo.anaconda.com` 在国内常被墙，需配置清华 TUNA 镜像（conda 与 pip 都走）：

```bash
# conda 镜像（写到 ~/.condarc 和 <conda 根>/.condarc 两处，根目录配置会覆盖用户配置）
cat > ~/.condarc <<'EOF'
channels:
  - defaults
show_channel_urls: true
default_channels:
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r
custom_channels:
  conda-forge: https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
EOF

conda create -n ding_talk_helper python=3.11 -y
conda activate ding_talk_helper
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> **SSL 修复（Windows conda 环境必做）**：conda 的 `activate.d` 会把 `SSL_CERT_FILE` 指向 `<env>/ssl/cacert.pem`，但该文件默认不存在，导致所有 HTTPS 调用（DashScope/Milvus/OSS）报 `FileNotFoundError`。修复：复制 certifi 证书到该路径——
> `cp "$(python -c "import certifi;print(certifi.where())")" "$CONDA_PREFIX/ssl/cacert.pem"`

### 2. 配置环境变量

```bash
cp .env.example .env
# 填入真实凭据：DINGTALK_APP_KEY/SECRET、LLM_API_KEY、EMBEDDING_API_KEY、Milvus、OSS
```

关键配置项见 [`.env.example`](.env.example)。PII 模型需下载 `knowledgator/gliner-pii-small-v1.0` 到 `models/gliner-pii-small-v1.0/`。若 `LANGSMITH_API_KEY` 无效，建议设 `LANGSMITH_TRACING=false` 避免 403 刷屏与额外延迟。

**记忆模块开关**（均可选，默认开）：

| 变量 | 默认 | 作用 |
|------|------|------|
| `MEMORY_FACTS_ENABLED` | true | 启用长期事实存储（user_facts collection）|
| `MEMORY_AUTO_EXTRACT` | true | 每轮自动抽取事实（+1 LLM 调用/轮）|
| `MEMORY_DECAY_HALF_LIFE_DAYS` | 7.0 | 召回时效衰减半衰期 |
| `MEMORY_SUMMARIZE_ENABLED` | true | 启用滚动摘要 |
| `MEMORY_SUMMARIZE_THRESHOLD` | 20 | 触发摘要的非摘要消息条数 |
| `MEMORY_SUMMARIZE_BATCH` | 10 | 每次压缩的最旧消息条数 |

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

启动时会自动：装配组件（含 `AsyncSqliteSaver` checkpointer）、`MilvusStore.ensure_collection()`、（凭据齐全时）启动钉钉 Stream。凭据为空或占位符时跳过 Stream，应用仍可启动。控制台日志仅输出消息文字与应用告警，httpx/langsmith/pymilvus 噪音已压低。

## 当前状态与限制

- ✅ **150 个单元测试通过**（PII / Security / OSS / Milvus / Router / Dispatcher / Planner / Executors / Graph / DingTalk Client / 记忆格式化 / 事实抽取 / 摘要 / 用户事实存储）
- ✅ **记忆模块 MVP 范围功能完整**（2026-06-24）：对话召回格式化、跨会话 user_id 召回、长期事实（自动抽取+显式工具+上下文注入）、重要性×时效重排、滚动摘要
- ✅ **应用已验证可启动运行**（2026-06-24）：uvicorn 启动、`/health` 200、Milvus `ensure_collection` 通过、钉钉 Stream 连接成功、`AsyncSqliteSaver` checkpointer 生效
- ✅ **依赖齐全**：`oss2`、`langgraph-checkpoint-sqlite`、`gliner`+`torch` 均已安装，无运行时降级（OSS/checkpointer/GLiNER 全部 live）
- ⚠️ **集成测试从未真跑**：`tests/test_integration_smoke.py` 默认跳过。真实 LLM 链路（Router/Planner 结构化输出、DashScope `enable_search`、真实 Milvus/OSS/钉钉、FactExtractor/SummaryAgent）需填好 `.env` 后用 `pytest -m integration -v` 验证
- ✅ **Milvus 多轮记忆召回已修复**：pymilvus 3.0 三处不兼容已修——`search` 传 `data=[emb]`（非裸向量）、`ensure_collection` 加 `load_collection`、Hit 结果按 `entity` 解析（非元组解包）
- ℹ️ **记忆模块成本**：自动事实抽取每轮 +1 次 LLM 调用；滚动摘要仅在会话超阈值时 +1 次。均可通过配置关闭
- ⚠️ **GLiNER 对中文人名检出弱**：`gliner-pii-small-v1.0`（`ettin-encoder-68m` 基座）偏英文，对"张三"这类中文人名识别率低；正则 PII 仍覆盖手机/邮箱/身份证等主要场景。改进需换中文 NER 模型或加人名词典
- ℹ️ **基于最新 langchain 套件**：langgraph 1.x（非 0.2），checkpointer 用 `AsyncSqliteSaver`，`build_components()` 为 async；详见提交历史

## 不在 MVP 范围（后续切片）

- Wiki Manager 子系统（LLM Wiki 模式，存储用 OSS）
- 知识库部门级权限控制（`dingtalk_org` / `knowledge_access`）
- Rerank（`qwen3-rerank`）
- `answer_style` 格式化输出
- Milvus `user_profiles` / `knowledge_graph` 表
- 记忆模块进阶：余弦阈值事实去重（现为子串匹配）、衰减/摘要阈值按真实流量调参

## 文档

- [设计 spec](docs/superpowers/specs/2026-06-23-dingtalk-mvp-design.md)
- [实现计划](docs/superpowers/plans/2026-06-23-dingtalk-mvp.md)
- [整体规格 SPEC.md](SPEC.md) · [TDD 测试计划](TDD_TEST_PLAN.md) · [PII 脱敏设计](pii-masking-design.md) · [Planner 交接](planner-p1-handoff.md)

## 技术栈

Python 3.11 · FastAPI · LangGraph · langchain-openai (DashScope) · pymilvus · oss2 · gliner · dingtalk-stream · pytest
