# Linux 部署指南

在云主机 / Linux 服务器上跑起钉钉 Multi-Agent 助手。面向弱硬件（无 GPU、内存 2-4G）优化。

---

## 0. 前置条件

| 组件 | 说明 |
|------|------|
| Python 3.10+（推荐 3.11） | `sudo apt install -y python3.11 python3.11-venv` |
| Docker + Docker Compose | 跑 Milvus 用（`sudo apt install -y docker.io docker-compose`）|
| DashScope API Key | LLM + Embedding（[百炼控制台](https://bailian.console.aliyun.com/)）|
| 钉钉企业内部应用 | AppKey/AppSecret（[钉钉开放平台](https://open.dingtalk.com/)）|
| 阿里云 OSS（可选） | 多端同步日程/Wiki；不配则只用本地 |

> 无 GPU 也能跑——LLM/Embedding 走 DashScope API，不在本地推理。

---

## 1. 拉代码 + 安装

```bash
git clone <你的仓库地址> ding_talk_helper
cd ding_talk_helper

# 一键安装（弱硬件用 --lite，不装 torch/gliner，省 ~700MB）
bash scripts/setup_linux.sh --lite

# 或完整安装（含 GLiNER，需 ~2G 内存给 torch）
# bash scripts/setup_linux.sh
```

脚本会：创建 `.venv` → 装依赖 → 从 `.env.example` 生成 `.env`。

---

## 2. 配置 `.env`

```bash
nano .env
```

必填：
```bash
DINGTALK_APP_KEY=...
DINGTALK_APP_SECRET=...
LLM_API_KEY=sk-...                  # DashScope
EMBEDDING_API_KEY=sk-...            # DashScope（可与 LLM_API_KEY 相同）
```

弱硬件推荐：
```bash
ENABLE_PII_MASKING=true
PII_USE_GLINER=false                # 不加载 torch/gliner，纯正则脱敏
LLM_SEARCH_MODEL=qwen-plus         # search_web 用快模型（默认 max-preview 较慢）
LANGSMITH_TRACING=false             # 避免无效 key 刷 403
```

Milvus / OSS 按实际填。详见 `.env.example` 注释。

---

## 3. 启动 Milvus（Docker）

```bash
mkdir -p deployments/milvus && cd deployments/milvus
# 下载官方 standalone docker-compose
wget https://github.com/milvus-io/milvus/releases/download/v2.4.0/milvus-standalone-docker-compose.yml -O docker-compose.yml
docker compose up -d
cd ../..
```

验证：`docker ps | grep milvus`（应有 3 个容器：etcd / minio / milvus）。

`.env` 里保持 `MILVUS_HOST=localhost MILVUS_PORT=19530`。

> 内存 < 2G 跑 Milvus 会吃力。可给 Milvus 限内存，或用更轻方案（本指南不展开）。

---

## 4. 启动服务

```bash
source .venv/bin/activate
python main.py
```

看到 `Uvicorn running on http://0.0.0.0:8000` + `Application startup complete` + 钉钉 Stream `endpoint` 即成功。

健康检查：
```bash
curl http://127.0.0.1:8000/health
# {"status":"ok"}
```

在钉钉里给机器人发消息测试。

---

## 5. 后台常驻（systemd，推荐）

```bash
sudo tee /etc/systemd/system/dingtalk-helper.service > /dev/null <<'EOF'
[Unit]
Description=DingTalk Multi-Agent Helper
After=network.target docker.service

[Service]
Type=simple
User=<你的用户名>
WorkingDirectory=<项目绝对路径，如 /home/ubuntu/ding_talk_helper>
EnvironmentFile=<项目绝对路径>/.env
ExecStart=<项目绝对路径>/.venv/bin/python main.py
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now dingtalk-helper
sudo systemctl status dingtalk-helper
# 看日志: journalctl -u dingtalk-helper -f
```

> 记得把 `<你的用户名>` 和 `<项目绝对路径>` 换成实际值。`main.py` 默认 `reload=True`（开发用），生产可改成 `uvicorn main:app --host 0.0.0.0 --port 8000`（去 reload）。

---

## 6. 导入已有知识库（可选）

把本地 .md 知识库批量导入 OSS Wiki：

```bash
# 先把知识库目录传到服务器（如 /home/ubuntu/kb）
python scripts/import_kb.py "/home/ubuntu/kb" --exclude 原始转录
```

需要 `oss2`（lite 依赖已含；若用完整 requirements 也有）。导入后钉钉里 `检查一下知识库健康` 验证。

---

## 7. 常见问题

**启动报 `No module named 'aiosqlite'`**
→ `pip install aiosqlite`（lite 依赖已含；旧环境补装）。

**启动报 `No module named 'oss2'`**
→ `pip install oss2`（lite 依赖已含）。不装则 OSS 不同步，仅本地。

**Milvus 连接拒绝**
→ `docker ps` 确认 milvus-standalone 容器在跑；`MILVUS_HOST/PORT` 与 `.env` 一致。

**钉钉收不到回复 / 60s 超时**
→ DashScope 慢。设 `LLM_SEARCH_MODEL=qwen-plus` 加速 search_web；`GRAPH_RUN_TIMEOUT_SECONDS=55` 保证回复落在钉钉窗口内。

**内存吃紧**
→ `PII_USE_GLINER=false`（已省 torch）；限制 Milvus 内存；或 `ENABLE_PII_MASKING=false` 连正则都关。

**GLiNER 相关报错**
→ 弱硬件直接 `PII_USE_GLINER=false`，不加载 gliner/torch，不需要 `models/` 目录。

---

## 8. 防火墙 / 端口

- 8000：uvicorn（如需外网访问才开放；钉钉走 Stream 出站，不需要入站端口）
- 19530：Milvus（仅本机访问，不要开外网）

钉钉用 Stream（出站 WebSocket），**不需要公网入站端口**——这点对没有公网 IP 的云主机很友好。
