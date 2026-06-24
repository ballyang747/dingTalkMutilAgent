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
- **Wiki 知识库**：粘贴文章 → LLM 消化成结构化摘要页（frontmatter + 概述 + 关键点）→ 写入 `vault/知识库/Wiki/` 并同步 OSS；可基于已归档内容 LLM 合成回答（带引用）

## 架构

```
钉钉 Stream → chat_callback → graph.ainvoke()
 ① security_filter   长度/特殊字符/注入检测
 ② pii_mask_input    正则优先 + GLiNER；JSON 跳过
 ③ store_user_msg    脱敏消息写 Milvus（自动打 importance + flush）
 ④ extract_facts     mem0 风格：后台 fire-and-forget 抽事实 → 去重 → 写 user_facts
 ⑤ build_context     取最近 N 条对话历史(按时间) + 注入相关长期事实；超阈值触发滚动摘要
 ⑥ reason            Router 意图分类 (plain ainvoke + JSON) → action
   ├ execute          简单任务：Dispatcher 单步执行（search_web 用独立超时）
   └ plan             复杂任务：Planner 产 steps → DAG (拓扑排序 + asyncio.gather)
 ⑧ synthesize_response 聚合 results → 最终回复（去重）
 ⑨ pii_mask_output   回复脱敏
 ⑩ store_assistant_msg 脱敏回复写 Milvus
 ⑪ END               回复钉钉（整轮 55s 超时兜底，保证落在钉钉 60s 窗口内）
```

**记忆体系分层：**

| 层 | 触发 | 存储 / 作用 |
|------|------|------|
| 对话历史 | 每轮自动 | `conversations` collection（按 session），最近 N 条按时间正序（非向量相似）|
| 重要性 × 时效重排 | 向量召回时 | `sim + 0.3·importance·exp(-age/半衰期)`（事实/跨会话召回用）|
| 滚动摘要 | 会话 > 阈值 | 内存计数器判定，LLM 压缩最旧一批为 `is_summary` 行并删原消息 |
| 自动事实抽取 | 每轮后台 | `FactExtractor` (fire-and-forget) 抽事实 → 去重 → 写 `user_facts` |
| 事实注入上下文 | 每轮自动 | top-3 相关长期事实注入 history（`[长期记忆] …`）|
| 显式事实工具 | "记住X"/"记得我什么" | Router → STORE_FACT / RECALL_FACTS |
| 跨会话消息召回 | — | `MilvusStore.search_by_user`（按 user_id）|

> **性能/可靠性护栏**：每个 LLM 调用、每次召回、整轮 run_graph 都有独立超时（见配置）；插入后 `flush()` 保证标量 query 可见；Router/FactExtractor 用 plain ainvoke + JSON（DashScope 的 `with_structured_output` 对部分 schema 会卡 30s）。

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
│   ├── router.py             # 意图分类 (plain ainvoke + JSON, 容错 fallback)
│   ├── dispatcher.py         # TOOL_MAP (14 工具) + dispatch_step
│   ├── structured_output.py  # Pydantic: ReasonerOutput/PlannerOutput/PlanStepOutput
│   ├── planner.py            # PlannerAgent + execute_plan (DAG)
│   ├── fact_extractor.py     # mem0 风格自动事实抽取 (fire-and-forget)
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
├── tests/                    # 219 单元测试 + 3 集成测试（默认跳过）
├── scripts/import_kb.py      # 批量导入现有 .md 到 OSS Wiki（无 LLM）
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

**LLM / 性能护栏**（均可选）：

| 变量 | 默认 | 作用 |
|------|------|------|
| `LLM_MODEL` | qwen3.6-max-preview | 分类/抽取/规划用模型 |
| `LLM_SEARCH_MODEL` | (空=LLM_MODEL) | search_web 专用模型，建议配更快的（如 qwen-plus）|
| `LLM_CALL_TIMEOUT_SECONDS` | 30 | 单次 LLM 调用超时（Router/FactExtractor）|
| `TOOL_DISPATCH_TIMEOUT_SECONDS` | 40 | 工具派发超时（search_web 等慢操作）|
| `GRAPH_RUN_TIMEOUT_SECONDS` | 55 | 整轮超时兜底（< 钉钉 60s 窗口，避免重发风暴）|
| `MEMORY_RECALL_TIMEOUT_SECONDS` | 10 | build_context 单次召回（embedding/Milvus/摘要）超时 |
| `CONVERSATION_HISTORY_LIMIT` | 10 | 每轮注入的最近对话消息条数 |

**记忆模块开关**（均可选，默认开）：

| 变量 | 默认 | 作用 |
|------|------|------|
| `MEMORY_FACTS_ENABLED` | true | 启用长期事实存储（user_facts collection）|
| `MEMORY_AUTO_EXTRACT` | true | 每轮后台抽取事实（fire-and-forget，不阻塞回复）|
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

启动时会自动：装配组件（含 `AsyncSqliteSaver` checkpointer）、`MilvusStore.ensure_collection()`、`WikiManager.ensure_layout()`、（凭据齐全时）启动钉钉 Stream。凭据为空或占位符时跳过 Stream，应用仍可启动。控制台日志仅输出消息文字与应用告警，httpx/langsmith/pymilvus 噪音已压低。

## Wiki 知识库使用

Wiki 是 LLM Wiki 模式的知识归档子系统：把用户粘贴的文章消化成结构化摘要页，自动维护目录与时间线，OSS 多端同步；并可基于已归档内容回答提问、做健康检查。**W1+W2+W3 完成**（ingest + query + lint）。

### 归档文章（ingest）

在钉钉里发一条带"归档"意图的消息，**正文 20 字以上**：

```
归档这篇文章: <粘贴一段技术文章/会议纪要/笔记，≥20字>
```

识别的触发前缀（任选其一，大小写不敏感）：
`归档这篇文章` / `归档这篇` / `归档以下` / `归档:` / `记入wiki` / `存入知识库` / `归档到wiki` / `archive:`

机器人会：
1. 调 LLM 把文章消化成一篇摘要页（YAML frontmatter + 2-3 句概述 + 3-5 个关键点）
2. 写入 `vault/知识库/Wiki/sources/YYYY-MM-DD-标题.md`
3. 在 `index.md` 追加目录条目，`log.md` 追加操作时间线
4. 同步到 OSS（多端可见）
5. 回复 `已归档: <标题>`

### 查询知识库（query）

归档后，直接就知识库内容提问，Router 会识别为 `WIKI_QUERY`：

```
知识库里关于 Rust 的内容
wiki 里有没有讲内存安全的
查一下知识库: 所有权机制
```

机器人会（2 次 LLM 调用，~20s）：
1. 读 `index.md` → LLM 选出最相关的 ≤3 个页面文件名（JSON）
2. 读这些页面正文 → LLM 合成回答，**用 `(页面名)` 标注来源**
3. `log.md` 记录查询

> WIKI_* 动作**直接 execute，不进 Planner**（Wiki 工具自带多步 LLM 逻辑，Planner 会乱拆步）。即使你的请求带"总结+QA"多个动作，Router 设了 `requires_planner`，仍走 `wiki_query` 一步完成。

边界情况：
- 知识库为空 → "知识库为空，先归档一些文章"
- LLM 选不到相关页 → "未在知识库中找到相关内容"
- LLM 返回的文件名漏了日期前缀 / 用标题当文件名 → **宽松匹配**（精确→后缀→子串）仍能命中，防误判"未找到"

### 健康检查（lint）

让机器人给知识库做个体检，Router 识别为 `WIKI_LINT`：

```
检查一下知识库健康
wiki 体检
```

机器人做**确定性结构检查**（无 LLM，秒回），返回问题列表 + 修复建议：

| 检查项 | 说明 |
|---|---|
| `empty` | 知识库无任何页面 |
| `missing_frontmatter` | 页面缺 YAML frontmatter |
| `missing_title` | frontmatter 缺 title |
| `short_page` | 正文 <30 字 |
| `unindexed` | 页面未出现在 index.md |
| `stale_index` | index 指向不存在的文件 |
| `duplicate_title` | 多个页面标题重复 |

示例输出：
```
Wiki 健康检查（共 5 个页面，发现 2 个问题：1 错误 / 1 警告）：
[错误] missing_title [2026-06-24-x.md] — frontmatter 缺少 title
  修复: 在 frontmatter 加 title: <标题>
[警告] unindexed [2026-06-24-y.md] — 页面未出现在 index.md
  修复: 调用 update_index 或重新归档
```

> LLM 矛盾检测（语义层面）未做——重且不稳，留后续。

### 导入现有知识库（批量，无 LLM）

把一个**已有的 .md 文件夹**整体搬进 OSS Wiki（原样导入，不摘要、不调 LLM）：

```bash
python scripts/import_kb.py "P:/新建文件夹/aws" --exclude 原始转录
```

- 递归扫描文件夹，每个 .md 原样写入 `Wiki/sources/`（自动补 frontmatter，已有的保留）
- 标题从 frontmatter → 首个 `# 标题` → 文件名推导
- 每个文件 + index.md 同步 OSS；log.md 记一条批量导入
- `--exclude 原始转录 草稿`：跳过路径中含这些片段的文件（如 raw 转录/草稿，只导提炼好的）
- **重复运行安全**：同标题 → 同文件名 → 覆盖（相当于更新）

导入后在钉钉里 `检查一下知识库健康` 验证，`知识库里关于 X 的内容` 走 WIKI_QUERY 查询。

### 生成的页面长这样

```markdown
---
title: Rust 所有权机制
source: 用户粘贴
date: 2026-06-24
tags: [rust, memory]
---

## 概述
所有权是 Rust 内存安全的核心机制，每个值有唯一所有者，作用域结束自动释放。

## 关键点
- 每个值有唯一所有者
- 作用域结束自动释放
- 借用检查器在编译期校验
```

### 目录结构

```
vault/知识库/Wiki/
├── .schema.md              # 操作规范（LLM 只读，可手动编辑调整 LLM 行为）
├── index.md                # 内容目录（自动维护）
├── log.md                  # 操作时间线（自动追加）
└── sources/
    └── 2026-06-24-rust-所有权机制.md
```

### 配置（`.env`，均可选）

| 变量 | 默认 | 作用 |
|------|------|------|
| `WIKI_ENABLED` | true | 启用 Wiki 归档（关闭后 WIKI_INGEST 回退到 ANSWER）|
| `WIKI_SUBFOLDER` | Wiki | 知识库下的 Wiki 子目录名 |
| `OSS_WIKI_PREFIX` | wiki/ | OSS 上 Wiki 文件的前缀 |
| `OBSIDIAN_KNOWLEDGE_FOLDER` | 知识库 | 知识库根目录名 |

### 注意

- **归档正文要够长**（≥20 字）。太短会被拒："请提供要归档的文章内容"。
- **Router 自动识别意图**——ingest/query 不用关键字也能触发，但带前缀更稳。
- 归档 1 次 LLM 调用（~10s）；查询 2 次（~20s），都在钉钉 60s 窗口内。
- W1+W2+W3 完成：归档 + 查询 + 健康检查；**不建实体图谱、不做交叉引用反向维护、不做 LLM 矛盾检测**（留后续）。
- 旧的 `查知识库 <关键词>`（SEARCH_KNOWLEDGE）仍是关键词检索；`WIKI_QUERY` 是 LLM 合成回答，更强但更慢。

## 当前状态与限制

- ✅ **219 个单元测试通过**（PII / Security / OSS / Milvus / Router / Dispatcher / Planner / Executors / Graph / DingTalk Client / 记忆格式化 / 事实抽取 / 摘要 / 用户事实存储 / LLM 配置 / Wiki）
- ✅ **记忆模块 MVP 功能完整并经真机验证**（2026-06-24）：对话历史按时间召回、跨会话 user_id 召回、长期事实（自动抽取+显式工具+上下文注入）、重要性×时效重排、滚动摘要、多轮对话上下文（ANSWER 路径带历史）
- ✅ **应用已验证可启动并端到端跑通**（2026-06-24）：uvicorn 启动、钉钉 Stream 连接、search_web 联网回答、多轮对话总结、长期事实存储与召回全部 live 验证
- ✅ **pymilvus 3.0 全部适配**：`create_collection` 传显式 schema（避免 auto-schema 要 dimension）、`create_index` 用 `IndexParams`（旧 kwargs 被静默忽略）、`load_collection`、Hit 按 `entity` 解析、插入后 `flush()` 让标量 query 可见、`list_indexes` 判重避免重复建索引
- ✅ **DashScope 适配**：Router/FactExtractor 用 plain ainvoke + JSON（`with_structured_output` 对单字段 schema 会卡 30s）；json_mode 提示词含 "json"；search_web 可配独立更快模型
- ✅ **性能护栏**：每轮 LLM/召回/整轮都有独立超时，55s 整轮兜底保证落在钉钉 60s 回复窗口内；extract_facts fire-and-forget 不阻塞回复
- ⚠️ **集成测试从未真跑**：`tests/test_integration_smoke.py` 默认跳过。真实 LLM/Milvus/OSS/钉钉 链路需填好 `.env` 后用 `pytest -m integration -v` 验证
- ⚠️ **GLiNER 对中文人名检出弱**：`gliner-pii-small-v1.0` 偏英文，对"张三"这类中文人名识别率低；正则 PII 仍覆盖手机/邮箱/身份证等主要场景。改进需换中文 NER 模型或加人名词典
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
