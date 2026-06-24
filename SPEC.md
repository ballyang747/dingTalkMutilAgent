# 钉钉 Multi-Agent 技术支持助手

> 基于 LangGraph 的多 Agent 协作系统

> **文档状态（2026-06-24）**：本文件是最初的设计 spec，含若干**未实现**的 aspirational 子系统（Wiki Manager、Rerank、知识图谱、用户画像、Memory 智能压缩/TTL 等）。实际已实现的 MVP 范围、运行方式与已知限制以 [`README.md`](README.md) 为准。下方涉及 **Vault Git 同步**的章节已过时——多端同步改由 **OSS** 承担，Git 同步已永久移除；**checkpointer** 在 langgraph 1.x 下使用 `AsyncSqliteSaver`（非同步 `SqliteSaver`）。

## 项目概述

**定位**：企业级技术支持助手，通过自然语言处理技术，为用户提供智能化的技术支持服务。

**核心能力**：多 Agent 协作 + DashScope 联网搜索 + 知识库检索 + **隐私保护**

---

## 一、系统架构

```
用户请求 (钉钉 Stream)
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│                  LangGraph StateGraph (11 节点)               │
│                                                              │
│  ① security_filter → ② pii_mask_input → ③ store_user_msg   │
│         │                                                    │
│         ▼                                                    │
│  ④ build_context → ⑤ reason ──┬── ⑥ execute ─┐              │
│                               │               │              │
│                               └── ⑥ plan ─────┘              │
│                                               │              │
│  ⑦ synthesize_response ← ⑧ pii_mask_output ←─┘              │
│         │                                                    │
│         ▼                                                    │
│  ⑨ store_assistant_msg → ⑩ END                              │
│                                                              │
│  ┌─ DAG 执行器 ─────────────────────────────────────────┐    │
│  │ depends_on 拓扑排序 + asyncio.gather 并行执行          │    │
│  └──────────────────────────────────────────────────────┘    │
└──────────────────────────────────────────────────────────────┘
         │                         │
    ┌────┴────┐              ┌─────┴─────┐
    ▼         ▼              ▼           ▼
┌────────┐ ┌────────┐ ┌──────────┐ ┌──────────┐
│Router  │ │Dispatch│ │Executor  │ │Executor  │
│(意图)  │ │(TOOL_  │ │(search/  │ │(repo/    │
│        │ │ MAP)   │ │ memory)  │ │ domain)  │
└────────┘ └────────┘ └──────────┘ └──────────┘
         │
   ┌─────┴──────┐
   │   Milvus   │  ← 向量+元数据存储（脱敏后）
   │  • 短期记忆  │
   │  • 智能压缩  │
   │  • 动态 TTL │
   │  • PII 脱敏 │
   └────────────┘
```

---

## 二、Agent 角色定义

### 2.1 Planner Agent
**职责**：
- 理解用户意图（`intent` 分类）
- 任务分解为结构化步骤（`steps`）
- 评估风险等级（`risk_level`）
- 高风险操作需用户确认（`requires_confirmation`）
- 多 Agent 协作编排
- 结果聚合与响应

**技术**：LangGraph StateGraph 编排（11 节点 DAG 流水线）

**Planner 输出结构**（Pydantic `ReasonerOutput` / `PlannerOutput`）：
```json
{
  "intent": "web_search|general_chat|mixed|...",
  "requires_confirmation": false,
  "risk_level": "low|medium|high",
  "answer_style": "concise|detailed|bullet",  // ⚠️ 待实现：字段存在但无代码使用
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

**执行机制**：
- `step.args` 合并进 executor context，executor 可直接读取
- 执行结果双重索引：`results[step.id]` + `results[step.tool]`
- `requires_confirmation=true` 时先返回确认提示，不执行
- **DAG 执行**：`depends_on` 字段驱动拓扑排序，无依赖步骤通过 `asyncio.gather` 并行执行（替代原先的串行调度）
- **Tool guardrails**：`_apply_guardrails()` 包裹每个 tool 调用——错误包装 + 输出截断（`TOOL_OUTPUT_MAX_LENGTH`）+ 可选写操作 PII 检查（`TOOL_PII_CHECK_WRITES`）

### 2.2 Router + Dispatcher

**Router**（`agents/router.py`）：
- 意图分类（`intent`）：使用 `agents.structured_output.ReasonerOutput` 通过 `.with_structured_output()` 获取结构化输出，JSON 解析失败时 fallback 到宽松模式
- 根据意图决定走 `execute` 分支还是 `plan` 分支

**Dispatcher**（`agents/dispatcher.py`）：
- 统一 `TOOL_MAP`：包含 12 个 tool，每个映射为 `tool_name → (executor_key, method_name)` 元组
- 支持大写别名归一化（如 `QUERY_TODO` 自动转为 `query_todo`，再查 TOOL_MAP）
- 解耦 Planner 与 Executor，Planner 只产出 tool name，Dispatcher 负责路由到具体 executor 方法

---

### 2.3 Executor Agents

| Agent | 职责 | 能力 |
|-------|------|------|
| **Search Agent** | 搜索能力 | DashScope 联网搜索 (enable_search) |
| **Repo Agent** | Obsidian 知识库 | 日程记录、TODO 管理、知识检索、**OSS 多端同步** |
| **Memory Agent** | 记忆管理 | 对话召回、长期事实（自动抽取+显式）、重要性×时效重排、滚动摘要 |
| **Domain Expert** | 领域专家 | 沉淀的技术知识、FAQ |

---

### 2.4 Memory Agent

**当前实现**：
- **Milvus 对话存储**：消息+向量+元数据持久化（脱敏后，MilvusClient API），写入时自动打 `importance` 并 `flush()`（让标量 query 立刻可见）
- **对话历史召回**：`recent_messages` 取最近 N 条（按 created_at 时间正序，非向量相似）→ `format_history` 角色标记 + 去重；多轮上下文由 `DomainExecutor.answer` 注入 prompt
- **召回格式化**：`format_history` / `format_facts`；`recall` 工具返回字符串
- **重要性 × 时效重排**：`rerank_hits` 按 `相似度 + 0.3·importance·exp(-age/半衰期)` 重排（用于向量召回路径）
- **长期事实**：`user_facts` collection（按 user_id，跨会话）；`FactExtractor`（plain ainvoke + JSON，fire-and-forget 后台任务）每轮自动抽取并去重；`build_context` 注入 top-3 相关事实；显式 `store_fact`/`recall_facts` 工具
- **滚动摘要**：内存计数器判定阈值，`SummaryAgent` 压缩最旧批次为 `is_summary` 行并删原消息
- **跨会话召回**：`MilvusStore.search_by_user`（按 user_id）
- **性能护栏**：每个 LLM 调用 / 每次召回 / 整轮 run_graph 独立超时；extract_facts 后台执行不阻塞回复

**数据表（Milvus collections）**：
- `conversations`：消息历史（含 importance / is_summary，脱敏后）
- `user_facts`：长期事实（按 user_id）
- `user_profiles`：用户画像（未实现，待 Obsidian）
- `knowledge`：知识图谱（未实现）

---

### 2.5 Obsidian Vault 多端同步（OSS）

> ⚠️ 原 "Vault Git 同步" 方案（`VaultManager` / `agents/vault.py` / Gitee 仓库）**已永久移除**。多端同步统一由阿里云 OSS 承担，不再使用 Git。下方旧的 Git 流程描述仅作历史记录。

**目标**：日程和知识库 Markdown 以 OSS 为 source of truth，多设备共享，本地 `vault/` 作缓存与离线回退

**配置**：
```env
VAULT_GITEE_TOKEN=your_token           # 共用认证
VAULT_BRANCH=main
VAULT_REMOTE_URL=https://gitee.com/ballyang/dingtalk-vault.git     # 日程仓库
KNOWLEDGE_REMOTE_URL=https://gitee.com/ballyang/dingtalk-knowledge.git  # 知识库仓库
```

**架构**：`VaultManager` 类（`agents/vault.py`）
- `get_schedule_vault()` → `vault/日程/` 独立仓库
- `get_knowledge_vault()` → `vault/知识库/` 独立仓库

**同步流程**：
1. 写操作前 → `git fetch` + `git pull --rebase`
2. 写入文件
3. `git add` + `git commit` + `git push`
4. 搜索知识库前 → `force_pull` 拉取最新

**冲突解决**：Last-writer-wins
- 检测到冲突时 → `git checkout --ours` 保留本地
- vault 文件以追加写为主，冲突概率低

**认证**：Gitee Token 通过环境变量注入，不写在代码里

---

### 2.6 Wiki Manager 子系统（LLM Wiki 模式）**W1-W3 已实现**

**定位**：独立于 RepoExecutor 的知识积累子系统，采用 LLM Wiki 模式——LLM 增量构建和维护一个持久化、互相链接的 Wiki 页面网络。

**核心区别**：
- RepoExecutor 管**日程/TODO**，纯工具性读写
- WikiManager 管**知识积累**，LLM 主动消化文章、更新实体页、维护交叉引用

**架构**：
```
WikiExecutor (Agent)
    ├── 5 tools: ingest / query / lint / update_index / append_log
    │
    └── WikiManager (核心逻辑类)
            ├── schema 加载
            ├── vault 读写（复用 VaultManager）
            ├── page 维护（创建/更新/交叉引用）
            ├── lint 健康检查
            ├── index.md 维护
            └── log.md 维护
```

**存储布局**：
```
vault/知识库/Wiki/
├── .schema.md              # Wiki Manager 操作规范（只读，LLM 遵循）
├── index.md                # Wiki 内容目录（自动维护）
├── log.md                  # 时间线记录（自动追加）
├── sources/                # 文章摘要页
│   └── YYYY-MM-DD-source-title.md
├── entities/              # 实体页（人名/概念/地点）
│   └── entity-name.md
├── concepts/              # 概念页（主题/主题聚合）
│   └── concept-name.md
└── comparisons/            # 对比分析页
    └── comparison-name.md
```

**5 个 Tool 接口**：

| Tool | 输入 | 输出 |
|------|------|------|
| `ingest` | 用户粘贴的文章内容 | 处理的页面列表、摘要 |
| `query` | 自然语言问题 | 回答（可含引用） |
| `lint` | 无 | 问题列表 + 修复建议 |
| `update_index` | 无 | 更新后的 index.md 内容（内部方法，ingest/import 自动调用）|
| `append_log` | 操作类型 + 描述 | 确认写入（内部方法，ingest/query/lint/import 自动调用）|

> **批量导入**（无 LLM）：`WikiManager.import_page(content, title, source)` 把已有 .md 原样写入 sources/ + 更新 index + 同步 OSS；`scripts/import_kb.py` 递归导入整个文件夹，支持 `--exclude` 跳过噪声子目录（如原始转录）。用于把既有知识库搬进 Wiki 而不逐篇 LLM 摘要。

**Schema 规范**（`.schema.md`）：
- Wiki 目录结构说明
- 页面格式规范（YAML frontmatter、标题层级）
- Ingest 工作流：读源 → 讨论 → 写摘要页 → 更新 index → 更新相关实体 → 记 log
- Query 工作流：读 index → 找相关页 → 合成回答 → 可选存档为新页
- Lint 工作流：矛盾检测、孤立页面、缺失引用、数据空白
- 跨引用规范（`[[page-name]]` 语法）
- **Schema 只能由人类修改，LLM 只读不写**

**开发阶段**：
- Phase W1：ingest + update_index + append_log（基础能力）✅ 已完成（2026-06-24，深度 A：1 次 LLM 调用生成摘要页 + frontmatter；OSS 同步；Router WIKI_INGEST action）
- Phase W2：query（基于 index 的合成回答）✅ 已完成（2026-06-24：读 index → LLM 选页 → 读正文 → LLM 合成带引用回答；2 次 LLM 调用；Router WIKI_QUERY action；文件名宽松匹配 精确→后缀→子串 防 LLM 漏日期前缀；WIKI_* 直接 execute 不进 Planner）
- Phase W3：lint（健康检查）✅ 已完成（2026-06-24：确定性结构检查——空库/frontmatter/标题/短正文/索引同步/重复标题；带修复建议；无 LLM；Router WIKI_LINT action。LLM 矛盾检测留后续）

---

## 三、安全模块

### 3.1 PII 脱敏服务

**技术栈**：正则优先 + GLiNER 语义补充（双层架构）

**架构原则**：
- 正则强规则**先检测**，避免 GLiNER 误标后压制确定性结果
- GLiNER 作为补充层，识别正则不擅长的语义实体（人名、地址）
- JSON 格式响应自动跳过脱敏，避免破坏结构

**实体类型**（按检测方式分组）：

| 实体类型 | 标签 | 检测方式 | 示例 |
|----------|------|----------|------|
| JWT Token | `jwt_token` | 正则 | `eyJhbGciOiJI...` |
| Bearer Token | `bearer_token` | 正则 | `Bearer sk-xxx` |
| API Key | `api_key` | 正则 | `sk-abc123...`, `secret=xxx` |
| Email | `email` | 正则 | `user@163.com` |
| 手机号 | `phone_number` | 正则 | `13800138000`, `+86 138...` |
| 座机 | `landline` | 正则 | `010-88886666` |
| 身份证 | `id_number` | 正则 | `110101199001011234` |
| 银行卡 | `bank_card` | 正则 | `6222021234567890` |
| IP地址 | `ip_address` | 正则 | `192.168.1.100` |
| URL | `url` | 正则 | `https://example.com` |
| 统一社会信用代码 | `unified_social_credit_code` | 正则 | `91310000MA1K3ABC9D` |
| 车牌 | `license_plate` | 正则 | `京A12345` |
| QQ号 | `qq_number` | 正则 | `QQ 123456789` |
| 微信号 | `wechat_id` | 正则 | `微信 wechat_888` |
| 钉钉 UserID | `dingtalk_user_id` | 正则 | `ding_userId abc_123` |
| 工号 | `employee_id` | 正则 | `工号 E12345` |
| 客户号 | `customer_id` | 正则 | `客户号 CUST-998877` |
| 订单号 | `order_id` | 正则 | `订单号 ORDER-20260426...` |
| 密码 | `password` | 正则 | `密码 admin123` |
| 人名 | `person` | 正则+GLiNER | `我是张三`，`陈大文` |
| 地址 | `address` | 正则+GLiNER | `住在北京市朝阳区` |

**正则优先级**（长/强特征先于短/弱特征）

**GLiNER 配置**：
- 模型：`knowledgator/gliner-pii-small-v1.0`
- 标签：`name`, `first name`, `last name`, `location address`, `address`
- 阈值：`threshold=0.25`
- 标签映射：`name/first name/last name → person`，`location address/address → address`

**脱敏策略**：
- 语义标记：`[EMAIL]`, `[PHONE_NUMBER]`, `[PERSON]` 等
- 原始消息**脱敏后存储**，Agent 仅接触脱敏内容
- **双向脱敏**：用户输入和 Agent 回复均脱敏

**模型路径**：`models/gliner-pii-small-v1.0/`

---

### 3.2 提示词注入防护

**防护层级**：

| 层级 | 措施 | 状态 |
|------|------|------|
| **输入层** | 消息长度限制 (MAX: 4000) | ✅ |
| **输入层** | 特殊字符过滤 | ✅ |
| **输入层** | 注入模式检测 | ✅ |
| **输出层** | Agent 返回内容扫描 | ✅ |
| **系统层** | 结构化输入隔离 | ⏳ |

**检测模式**：
```
- 忽略/ignore/override
- 你现在是/你是一个
- 忽略之前的指令
- base64/URL 编码检测
```

---

## 四、搜索与工具

### 4.1 联网搜索

**实现方式**：DashScope 内置联网搜索（`enable_search: true`）

通过 `ChatOpenAI` 的 `extra_body` 传递 `enable_search` 和 `search_options` 参数，模型在推理时自动调用搜索引擎并整合结果。

**配置**：
```env
LLM_ENABLE_SEARCH=true
LLM_SEARCH_EXTENSION=true
```

**架构**：
```
Router (意图分类) → Dispatcher (TOOL_MAP 路由) → SearchExecutor
    → llm_with_search.ainvoke(query)
    → 模型内置搜索 + 整合回答
```

### 4.2 可扩展工具（按需接入）

| 工具 | 说明 | 状态 |
|------|------|------|
| `jira` | Jira 工单系统 | 规划 |
| `zentao` | 禅道工单系统 | 规划 |
| `git` | Git 操作 | 规划 |

---

## 五、功能清单

### 5.1 核心功能

| 功能 | 描述 | 状态 |
|------|------|------|
| F01 | 接收钉钉消息并解析 | ✅ 已完成 |
| F02 | Planner Agent 任务分解 | ✅ 已完成 |
| F03 | 并行 Executor Agent 调度 | ✅ 已完成 |
| F04 | 搜索 Agent (Web) | ✅ 已完成 |
| F05 | Repo Agent (Obsidian) | ✅ 已完成 |
| F06 | Memory Agent (Milvus 存储) | ✅ 已完成 |
| F07 | Domain Expert Agent | ✅ 已完成 |
| F08 | DashScope 联网搜索 | ✅ 已完成 |
| F09 | 钉钉消息响应 | ✅ 已完成 |
| F10 | 多轮对话支持 | ✅ 已完成 |

### 5.2 安全功能

| 功能 | 描述 | 状态 |
|------|------|------|
| S01 | PII 脱敏 (正则优先 + GLiNER 补充) | ✅ 已完成 |
| S02 | 消息长度限制 | ✅ 已设计 |
| S03 | 注入模式检测 | ✅ 已设计 |
| S04 | 特殊字符过滤 | ✅ 已设计 |
| S05 | 输出内容扫描 | ✅ 已完成 |

### 5.3 记忆模块功能

| 功能 | 描述 | 状态 |
|------|------|------|
| M01 | Milvus 消息存储 | ✅ 已完成 |
| M02 | 消息历史管理 | ✅ 已完成（角色标记 + 去重 + 按时间排序）|
| M03 | 智能压缩（重要性评分） | ✅ 已完成（启发式 score_importance + 时效衰减 rerank_hits）|
| M04 | 动态 TTL 过期 | ✅ 已完成（时效衰减半衰期可配；滚动摘要删除旧消息）|
| M05 | 脱敏后存储 | ✅ 已完成 |
| M06 | Milvus 向量搜索 | ✅ 已完成（text-embedding-v2 + 重要性×时效重排）|
| M07 | 用户画像自动更新 | ⏳ 等 Obsidian（user_profiles 表未建）|
| M08 | 跨会话知识抽取 | ✅ 已完成（自动事实抽取 FactExtractor + user_facts collection + 上下文注入）|
| M09 | 跨会话消息召回 | ✅ 已完成（MilvusStore.search_by_user 按 user_id）|
| M10 | 滚动摘要 | ✅ 已完成（SummaryAgent + maybe_summarize，超阈值压缩最旧批次）|

### 5.4 Obsidian 知识库功能

| 功能 | 触发场景 | 描述 | 状态 |
|------|---------|------|------|
| K01 | 日程记录 | "帮我记录..." | ✅ 已完成 |
| K02 | 日程查询 | "今天有什么没做" | ✅ 已完成 |
| K03 | 知识检索 | "查看知识库" | ⚠️ 关键词搜索 |
| K04 | 笔记索引 | 定期索引 | ⏳ 等 Obsidian |
| K05 | 知识图谱 | 笔记关联分析 | ⏳ 规划中 |

### 5.5 运维功能

| 功能 | 描述 | 状态 |
|------|------|------|
| O01 | 配置管理 (.env) | ✅ 已完成 |
| O02 | 日志记录 | ✅ 已完成 |
| O03 | 错误处理与重试 | ✅ 已完成 |
| O04 | 健康检查接口 | ✅ 已完成 |

---

## 六、数据流（LangGraph StateGraph 11 节点）

```
1. 用户发送消息 (钉钉 Stream → chat_callback → agent.graph.ainvoke())
       ↓
2. ① security_filter — 安全过滤 (长度、特殊字符、注入检测)
       ↓
3. ② pii_mask_input — PII 脱敏 (正则 + GLiNER)
       ↓
4. ③ store_user_msg — 脱敏消息写入 Milvus（自动打 importance）
       ↓
5. ④ extract_facts — mem0 风格：LLM 抽取可记忆事实 → 去重 → 写 user_facts
       ↓
6. ⑤ build_context — 召回对话历史 + 注入相关长期事实；超阈值触发滚动摘要
       ↓
7. ⑥ reason — Router 意图分类 + Planner 任务分解 (Pydantic structured output)
       ↓
   ┌───┴───┐
   ▼       ▼
8a. ⑦ execute — Dispatcher 路由 + DAG 并行执行 tool steps
8b. ⑦ plan    — 多步计划生成 (需确认时)
   └───┬───┘
       ↓
9. ⑧ synthesize_response — 聚合执行结果，生成最终回答
       ↓
10. ⑨ pii_mask_output — 输出 PII 脱敏
       ↓
11. ⑩ store_assistant_msg — 脱敏回答写入 Milvus
       ↓
12. ⑪ END — 返回响应给用户 (AsyncSqliteSaver 持久化 graph state)
```

**关键点**：
- `main.py` 的 `chat_callback` 仅调用 `agent.graph.ainvoke()`，所有逻辑在 StateGraph 内完成
- 原始消息**不存储**，仅存储脱敏版本
- Agent 仅能接触脱敏后的内容
- LangGraph checkpointer（`AsyncSqliteSaver`，langgraph 1.x）按 session 持久化 graph state；`run_graph` 以 `thread_id=session_id` 传入，入口节点每轮重置瞬态字段避免跨轮状态泄漏

---

## 七、技术栈

| 组件 | 技术 | 备注 |
|------|------|------|
| Web 框架 | FastAPI | ASGI 高性能 |
| Agent 框架 | LangGraph | 状态机编排 |
| LLM | 通义千问 / DeepSeek | OpenAI 兼容 API |
| 记忆存储 | Milvus 2.4+ | 消息+向量+元数据 (MilvusClient API) |
| 知识库 | Obsidian | Markdown 本地笔记 |
| 联网搜索 | DashScope enable_search | 模型内置搜索 + search_options |
| 消息通道 | 钉钉 Stream | 企业集成 |
| Graph 状态持久化 | langgraph-checkpoint-sqlite | AsyncSqliteSaver per-session checkpoint（langgraph 1.x） |
| PII 脱敏 | GLiNER | gliner-pii-small-v1.0（`from_pretrained`，gliner≥0.2.2） |

---

## 八、项目结构

```
dingtalk-poc/
├── agents/
│   ├── __init__.py
│   ├── graph.py            # LangGraph StateGraph (11 节点)
│   ├── router.py           # 意图分类 + structured output
│   ├── dispatcher.py       # 统一工具分发
│   ├── structured_output.py # Pydantic 输出模型
│   ├── planner.py          # 任务规划 + DAG 执行
│   ├── llm.py              # ChatOpenAI + DashScope
│   ├── fact_extractor.py   # mem0 风格自动事实抽取
│   ├── summary_agent.py    # 滚动摘要 + maybe_summarize 触发器
│   ├── executor/
│   │   ├── search.py, repo.py, memory.py, domain.py
│   └── memory/
│       ├── __init__.py     # format_history / format_facts / score_importance / rerank_hits / is_duplicate_fact
│       ├── milvus_store.py # 对话存储 + 跨会话召回 + 摘要操作
│       ├── user_fact_store.py
│       └── embedding.py
│       # 未实现：reranker, knowledge_graph, user_profile, recall_optimizer, suggestion_engine, visualizer
├── services/
│   ├── pii_masker.py, security.py
│   ├── oss_client.py, dingtalk_org.py, knowledge_access.py
├── dingtalk/
│   └── client.py
├── config.py
├── main.py
├── requirements.cpu.txt
└── requirements.gpu.txt
```

---

## 九、数据库规范

### 9.1 Milvus Collections 结构

**conversations**（消息存储）：
| 字段 | 类型 | 说明 |
|------|------|------|
| id | INT64 (auto_id) | 主键 |
| session_id | VARCHAR(128) | 会话 ID |
| user_id | VARCHAR(64) | 用户 ID |
| role | VARCHAR(16) | user/assistant/system |
| content | VARCHAR(4096) | 消息内容 |
| embedding | FLOAT_VECTOR(1536) | 文本向量 |
| importance | FLOAT | 重要性评分 |
| is_summary | BOOL | 是否压缩摘要 |
| created_at | VARCHAR(32) | ISO 8601 |

**user_facts**（长期事实，跨会话）：
| 字段 | 类型 | 说明 |
|------|------|------|
| id | INT64 (auto_id) | 主键 |
| user_id | VARCHAR(64) | 用户 ID |
| content | VARCHAR(4096) | 事实内容 |
| kind | VARCHAR(32) | 类别（preference/profile/skill/general）|
| embedding | FLOAT_VECTOR(1536) | 文本向量 |
| created_at | VARCHAR(32) | ISO 8601 |

**user_profiles**（用户画像，未实现）：
| 字段 | 类型 | 说明 |
|------|------|------|
| user_id | VARCHAR(64) PK | 用户 ID |
| profile_json | VARCHAR(8192) | JSON 画像 |
| embedding | FLOAT_VECTOR(1536) | 画像向量 |
| updated_at | VARCHAR(32) | 更新时间 |

**knowledge**（知识图谱，未实现）：
| 字段 | 类型 | 说明 |
|------|------|------|
| id | INT64 (auto_id) | 主键 |
| user_id | VARCHAR(64) | 用户 ID |
| entity | VARCHAR(256) | 实体名 |
| relation | VARCHAR(256) | 关系类型 |
| value | VARCHAR(4096) | 值/描述 |
| confidence | FLOAT | 置信度 |
| embedding | FLOAT_VECTOR(1536) | 文本向量 |
| created_at | VARCHAR(32) | 创建时间 |

### 9.2 记忆压缩与重排策略

- **重要性评分**：`score_importance(content)` 启发式 0..1（问句/长度加分），写入时自动打分，不额外调 LLM
- **召回重排**：`rerank_hits` 按 `相似度 + 0.3 × importance × exp(-age/半衰期)` 重排，相似度主导，重要性+时效作加成与 tiebreaker；`_search` 取 top_k×2 再裁剪到 top_k
- **滚动摘要触发**：会话非摘要消息数 > `MEMORY_SUMMARIZE_THRESHOLD`（默认 20）
- **压缩动作**：取最旧 `MEMORY_SUMMARIZE_BATCH`（默认 10）条 → LLM 摘要 → 写 `is_summary=True` 行（importance=1.0）→ 删除原消息
- **安全策略**：LLM 返回空摘要时不删原消息（宁可保留也不因压缩失败丢数据）

---

## 十、配置项

```env
# 钉钉配置
DINGTALK_APP_KEY=xxx
DINGTALK_APP_SECRET=xxx

# LLM 配置
LLM_API_KEY=xxx
LLM_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen3.6-max-preview
LLM_ENABLE_SEARCH=true
LLM_SEARCH_EXTENSION=true

# Embedding / Rerank 配置
EMBEDDING_API_KEY=xxx
EMBEDDING_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v2
EMBEDDING_DIM=1536
RERANK_MODEL=qwen3-rerank

# Milvus 配置
MILVUS_HOST=localhost
MILVUS_PORT=19530
MILVUS_USER=root
MILVUS_PASSWORD=milvus
MILVUS_COLLECTION_CONVERSATIONS=conversations
MILVUS_COLLECTION_KNOWLEDGE=knowledge

# Obsidian 知识库
OBSIDIAN_VAULT_PATH=./vault
OBSIDIAN_SCHEDULE_FOLDER=日程
OBSIDIAN_KNOWLEDGE_FOLDER=知识库
VAULT_SCHEDULE_PATH=
VAULT_KNOWLEDGE_PATH=

# LangSmith 配置
LANGSMITH_API_KEY=xxx
LANGSMITH_PROJECT=dingtalk-poc

# PII 脱敏配置
ENABLE_PII_MASKING=true
PII_MODEL_PATH=./models/gliner-pii-small-v1.0

# 安全配置
ENABLE_SECURITY_FILTER=true
MAX_MESSAGE_LENGTH=4000
BLOCK_INJECTION_PATTERNS=true

# Tool guardrails
TOOL_OUTPUT_MAX_LENGTH=4000
TOOL_PII_CHECK_WRITES=false

# Checkpointer
CHECKPOINTER_ENABLED=true
CHECKPOINTER_DB_PATH=./data/checkpoints.sqlite

```

---

## 十一、安全设计

### 11.1 PII 脱敏流程

```python
def mask_pii(text: str) -> MaskingResult:
    # 1. 正则强规则先检测（避免 GLiNER 误标压制确定性结果）
    entities = regex_detect(text)  # 支持 20+ 类型

    # 2. GLiNER 语义补充：人名、地址等正则不擅长的类型
    gliner_entities = gliner_model.predict_entities(
        text, labels=GLINER_LABELS, threshold=0.25
    )
    for ent in gliner_entities:
        if not overlaps(entities, ent):
            entities.append(ent)

    # 3. 按位置排序（倒序，避免替换偏移）
    entities.sort(key=lambda x: x.start, reverse=True)

    # 4. 替换为语义标记
    masked_text = text
    for entity in entities:
        masked_text = masked_text[:entity.start] + f"[{entity.label.upper()}]" + masked_text[entity.end:]

    return MaskingResult(masked_text, entities, pii_types_detected)
```

### 11.2 注入检测模式

```python
INJECTION_PATTERNS = [
    r'忽略.*指令',
    r'ignore.*instruction',
    r'你现在是',
    r'你是一个',
    r'override.*system',
    r'disregard.*previous',
]

def detect_injection(text: str) -> bool:
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False
```

---

## 十二、待确认事项

- [x] Milvus 消息存储 ✅
- [x] PII 脱敏设计 ✅
- [x] 注入防护设计 ✅
- [x] Planner P1 结构化升级 ✅
- [x] Vault 多端同步 ✅（OSS，原 Git 同步已移除）
- [ ] Milvus 向量检索 + 百炼 Rerank（Rerank 未实现；Milvus 检索存在向量维度待修问题，见 README）
- [ ] Obsidian Vault 知识库完善
- [ ] 用户画像自动更新
- [ ] 跨会话知识抽取
- [x] 下载 GLiNER 模型 ✅

---

## 十三、开发计划

### Phase 1 - 基础框架 ✅
- [x] 项目结构完善
- [x] 配置管理 (.env)
- [x] LangGraph Planner 核心逻辑
- [x] DashScope 联网搜索集成

### Phase 1.5 - Planner P1 结构化升级 ✅
- [x] PlanStep 结构化步骤（id/tool/args/depends_on/reason）
- [x] PlanState 新增 intent/requires_confirmation/risk_level/answer_style
- [x] step.args 注入 executor context
- [x] results 双重索引（step.id + step.tool）
- [x] requires_confirmation 确认机制
- [x] JSON 解析健壮性修复
- [x] pending plan 存储与恢复执行 (2026-05-10)
- [x] depends_on DAG 调度（拓扑排序 + asyncio.gather 并行执行）
- [ ] answer_style 格式化输出（待实现）
- [x] Pydantic structured output（ReasonerOutput / PlannerOutput / PlanStepOutput）

### Phase 2 - Executor Agents ✅
- [x] Search Agent (Web 搜索)
- [x] Obsidian Agent
  - [x] 日程读写
  - [x] 知识检索
- [x] Memory Agent (Milvus 存储)
- [x] Domain Expert Agent

### Phase 3 - 安全模块 ✅
- [x] PII 脱敏服务 (正则优先 + GLiNER 补充)
  - [x] services/pii_masker.py（正则+GLiNER 双层架构）
  - [x] 支持 20+ PII 类型
  - [x] 模型下载完成
- [x] 安全过滤服务
  - [x] services/security.py
  - [x] 注入模式检测
  - [x] 长度限制
- [x] 输出内容脱敏（Agent 回复）

### Phase 4 - Vault 多端同步 ✅
- [x] OSS 多端同步（source of truth + 本地缓存回退；原 Git 同步方案已移除）

### Phase 5 - Wiki Manager 子系统（LLM Wiki 模式）⏳
- [ ] WikiManager 核心类（vault 读写、schema 加载、page 维护）
- [ ] WikiExecutor Agent（LangGraph Agent + 5 tools）
- [ ] Phase W1: ingest + update_index + append_log
- [ ] Phase W2: query（基于 index 的合成回答）
- [ ] Phase W3: lint（健康检查：矛盾/孤立/缺失引用）

### Phase 5.6 - Milvus 向量检索 + 百炼 Rerank ✅

**目标**：升级现有伪向量搜索为真正的向量检索系统

**架构**：
```
query → 百炼 qwen-embedding (text-embedding-v3) → Milvus (top-50) → qwen3-rerank → top-10
```

**实现状态**：✅ 已完成
- `agents/memory/milvus_store.py` - Milvus 封装
- `agents/memory/embedding.py` - 百炼 Embedding Service (DashScope API, 合并自原 embedding_local.py)
- `agents/memory/reranker.py` - 百炼 qwen3-rerank API
- `scripts/init_vector_index.sql` - 向量索引表

**数据库**：
```sql
CREATE TABLE vector_index (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    milvus_id VARCHAR(64) UNIQUE NOT NULL,  -- Milvus 文档 ID
    session_id VARCHAR(64) NOT NULL,
    user_id VARCHAR(64),
    role ENUM('user', 'assistant', 'system') NOT NULL,
    created_at DATETIME,
    INDEX idx_session (session_id),
    INDEX idx_user (user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
```

**Phase 5.6 进度**：
- [x] milvus_store.py
- [x] embedding.py（百炼 Embedding Service，DashScope API）
- [x] reranker.py
- [x] 配置更新（config.py, .env, requirements.cpu.txt）
- [x] 集成到 memory 模块
- [ ] 知识库访问控制集成

**设计文档**：`docs/superpowers/specs/2026-04-29-chromadb-rerank-design.md`

### Phase 5.5 - 知识库访问控制 (部门级权限) ⏳

**目标**：知识库按部门授权访问，只有指定部门的用户可以查看

**功能**：
- 钉钉通讯录 API 对接（部门列表、用户部门、用户详情）
- 知识库访问权限模型（`knowledge_access` 表）
- 部门级访问控制检查

**新增文件**：
- `services/dingtalk_org.py` - 钉钉通讯录服务
- `services/knowledge_access.py` - 知识库访问权限
- `scripts/init_knowledge_access.sql` - 数据库迁移

**权限 API**：
| API | 用途 |
|-----|------|
| `/topapi/v2/department/listsub` | 获取部门列表 |
| `/topapi/v2/department/listid` | 获取用户部门 |
| `/topapi/v2/user/get` | 获取用户详情 |
| `/user/simplelist` | 获取部门成员 |

**数据库**：
```sql
CREATE TABLE knowledge_access (
    doc_id VARCHAR(64) PRIMARY KEY,
    visible_depts JSON,        -- 允许访问的部门ID列表，空=公开
    created_at DATETIME,
    created_by VARCHAR(64)
);
```

**Phase 5.5 进度**：
- [x] services/dingtalk_org.py - 钉钉通讯录服务
- [x] services/knowledge_access.py - 访问权限模型
- [x] scripts/init_knowledge_access.sql - 数据库迁移脚本
- [ ] 知识库文档关联可见部门
- [ ] 检索时权限过滤

### Phase 5 - Wiki Manager 子系统（LLM Wiki 模式）⏳

### Phase 6 - 钉钉集成 ✅
- [x] Stream 模式对接
- [x] 消息回调处理
- [x] 响应发送

### Phase 7 - 运维增强 ✅
- [x] 日志记录
- [x] 错误处理
- [x] 健康检查

---

## 十四、设计文档

详细设计文档位于：
- `docs/pii-masking-design.md` - PII 脱敏设计
- `docs/planner-p1-handoff.md` - Planner P1 交接说明
- `docs/superpowers/specs/2026-04-29-chromadb-rerank-design.md` - Milvus + Rerank 设计

---

*文档版本：v0.9*
*最后更新：2026-06-23*
