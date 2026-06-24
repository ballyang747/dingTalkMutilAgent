# PII 脱敏功能设计

## 1. 背景

在 dingtalk-poc 项目中实现 PII (Personally Identifiable Information) 脱敏，保护用户隐私数据。采用正则优先 + GLiNER 语义补充的双层架构，实现双向脱敏（输入 + 输出）。

## 2. 技术选型

| 项目 | 选择 |
|------|------|
| 模型 | GLiNER + gliner-pii-small-v1.0 |
| 模型来源 | ModelScope |
| 模型路径 | `models/gliner-pii-small-v1.0/` |
| 正则引擎 | Python `re` 模块 |
| 架构 | 正则优先 + GLiNER 语义补充（双层检测） |

## 3. 架构设计

### 双层检测架构

```
输入文本
    │
    ▼
┌──────────────────┐
│  Layer 1: 正则   │  ← 确定性规则，高精度
│  (21 种模式)     │
└────────┬─────────┘
         │ 未匹配部分
         ▼
┌──────────────────┐
│  Layer 2: GLiNER │  ← 语义识别，补充正则遗漏
│  (person/address) │
└────────┬─────────┘
         │
         ▼
    合并 + 去重 + 按位置倒序替换
         │
         ▼
    脱敏文本 + 实体列表
```

**核心原则**:
- 正则强规则**先检测**，避免 GLiNER 误标后压制确定性结果
- GLiNER 作为补充层，识别正则不擅长的语义实体（人名、地址）
- 重叠检测：同一位置不重复标记，长实体优先

### LangGraph 集成（双向脱敏）

```
StateGraph 11 节点流水线:

① security_filter    ← 安全检查
② pii_mask_input     ← 输入脱敏 (本模块)
③ store_user_msg     ← 脱敏后存入 Milvus
    ...
⑧ pii_mask_output    ← 输出脱敏 (本模块)
⑨ store_assistant_msg
```

- **输入脱敏**: 用户消息经 PII masking 后存入 Milvus，Agent 仅接触脱敏内容
- **输出脱敏**: Agent 回复也经 PII masking，防止回复中泄露 PII
- **JSON 跳过**: JSON 格式响应自动跳过脱敏，避免破坏结构

## 4. PII 实体类型

### 正则检测（19 种）

| 实体类型 | 标签 | 示例 |
|----------|------|------|
| JWT Token | `jwt_token` | `eyJhbGciOiJI...` |
| Bearer Token | `bearer_token` | `Bearer sk-xxx` |
| API Key | `api_key` | `sk-abc123...`, `secret=xxx` |
| 邮箱 | `email` | `user@163.com` |
| 手机号 | `phone_number` | `13800138000`, `+86 138...` |
| 座机 | `landline` | `010-88886666` |
| 身份证 | `id_number` | `110101199001011234` |
| 银行卡 | `bank_card` | `6222021234567890` |
| IP 地址 | `ip_address` | `192.168.1.100` |
| URL | `url` | `https://example.com` |
| 统一社会信用代码 | `unified_social_credit_code` | `91310000MA1K3ABC9D` |
| 车牌 | `license_plate` | `京A12345` |
| QQ 号 | `qq_number` | `QQ 123456789` |
| 微信号 | `wechat_id` | `微信 wechat_888` |
| 钉钉 UserID | `dingtalk_user_id` | `ding_userId abc_123` |
| 工号 | `employee_id` | `工号 E12345` |
| 客户号 | `customer_id` | `客户号 CUST-998877` |
| 订单号 | `order_id` | `订单号 ORDER-20260426...` |
| 密码 | `password` | `密码 admin123` |

### 正则 + GLiNER 语义检测（2 种）

| 实体类型 | 标签 | 检测方式 |
|----------|------|----------|
| 人名 | `person` | 正则（"我叫张三"）+ GLiNER 语义 |
| 地址 | `address` | 正则（"住在北京市"）+ GLiNER 语义 |

### GLiNER 配置

- **模型**: `knowledgator/gliner-pii-small-v1.0`（基座 `jhu-clsp/ettin-encoder-68m`，偏英文语料）
- **加载 API**: `GLiNER.from_pretrained(model_path)`（gliner ≥ 0.2.2 移除了旧 `GLiNER(model=...)` 构造方式）
- **阈值**: `threshold=0.25`
- **标签**: `name`, `first name`, `last name`, `location address`, `address`
- **标签映射**: `name/first name/last name → person`, `location address/address → address`
- **已知局限**: 模型偏英文，对中文人名（如"张三"）检出率低；中文场景下 PII 主要依赖正则层（手机/邮箱/身份证/银行卡等），GLiNER 仅作语义补充

## 5. 脱敏替换策略

**语义标记格式**: `[ENTITY_TYPE]`

### 示例

| 原文 | 脱敏后 |
|------|--------|
| 我的邮箱是 zhangsan@163.com | 我的邮箱是 [EMAIL] |
| 联系电话 13800138000 | 联系电话 [PHONE_NUMBER] |
| 张三的身份证是 110101199001011234 | [PERSON]的身份证是 [ID_NUMBER] |
| 服务器 IP 192.168.1.100 | 服务器 IP [IP_ADDRESS] |
| JWT: eyJhbGciOiJI... | JWT: [JWT_TOKEN] |
| 工号 E12345 | 工号 [EMPLOYEE_ID] |

## 6. 文件结构

```
ding_talk_helper/
├── models/
│   └── gliner-pii-small-v1.0/    # GLiNER 模型文件
├── services/
│   ├── __init__.py               # 导出 PIIMasker, get_pii_masker
│   ├── pii_masker.py             # 脱敏服务 (正则+GLiNER 双层)
│   └── security.py               # 安全防护 (注入检测)
├── agents/
│   ├── graph.py                  # pii_mask_input + pii_mask_output 节点
│   └── memory/
│       └── milvus_store.py       # 存储脱敏内容
├── config.py                     # ENABLE_PII_MASKING, PII_MODEL_PATH
└── main.py                       # FastAPI 入口
```

### 配置

```env
ENABLE_PII_MASKING=true
PII_MODEL_PATH=./models/gliner-pii-small-v1.0
TOOL_PII_CHECK_WRITES=false    # 可选：写入工具参数 PII 拦截
```

## 7. 正则优先级策略

正则模式按**长度/强度**排序，长特征先于短特征匹配：

1. `jwt_token` — 最长、最确定
2. `bearer_token` — 前缀明确
3. `api_key` — 特定前缀
4. `id_number` — 18 位固定格式
5. `bank_card` — 16-19 位数字
6. ... (依次递减)
7. `phone_number` — 较短但格式明确
8. `password` — 需要上下文关键词

**关键**: 长/强特征先匹配，避免短模式误匹配长实体的一部分。

## 8. LRU 缓存

`PIIMasker` 实例使用 `functools.lru_cache(maxsize=32)` 缓存，避免重复加载 GLiNER 模型。不同 `model_path` 会创建不同实例。

## 9. 实现状态

- [x] GLiNER 模型下载
- [x] `services/pii_masker.py` 实现（正则 + GLiNER 双层）
- [x] 21 种 PII 实体类型正则覆盖
- [x] FastAPI / LangGraph 节点集成（pii_mask_input + pii_mask_output）
- [x] 双向脱敏（输入 + 输出）
- [x] JSON 格式响应自动跳过
- [x] Milvus 存储脱敏内容
- [x] LRU 缓存
- [x] 单元测试 (`test_pii_masker.py`, `test_pii_masker_lru.py`)
- [x] Tool Guardrails PII 检查 (`_check_write_pii`)
