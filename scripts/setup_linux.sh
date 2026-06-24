#!/usr/bin/env bash
# Linux 部署一键安装脚本
# 用法: bash scripts/setup_linux.sh [--lite]
#   --lite  安装轻量依赖（不含 gliner/torch，配合 PII_USE_GLINER=false）
set -euo pipefail

LITE=0
[[ "${1:-}" == "--lite" ]] && LITE=1

cd "$(dirname "$0")/.."
echo "==> 工作目录: $(pwd)"

# 1. Python 版本检查
if ! command -v python3.11 >/dev/null 2>&1; then
    PY=python3
else
    PY=python3.11
fi
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' 2>/dev/null; then
    echo "❌ 需要 Python >= 3.10（推荐 3.11）。当前:"
    "$PY" --version 2>&1 || true
    echo "   Ubuntu/Debian: sudo apt install -y python3.11 python3.11-venv"
    exit 1
fi
echo "==> Python: $("$PY" --version)"

# 2. venv
if [ ! -d ".venv" ]; then
    echo "==> 创建 venv..."
    "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip -q

# 3. 依赖
if [ "$LITE" -eq 1 ]; then
    echo "==> 安装轻量依赖（无 gliner/torch）..."
    pip install -r requirements-lite.txt -q
else
    echo "==> 安装完整依赖（含 gliner/torch）..."
    pip install -r requirements.txt -q
fi

# 4. .env
if [ ! -f ".env" ]; then
    echo "==> 从 .env.example 创建 .env"
    cp .env.example .env
    echo "   ⚠️  请编辑 .env 填入真实凭据（DingTalk/LLM/Embedding/Milvus/OSS）"
else
    echo "==> .env 已存在，跳过"
fi

# 5. 提示
cat <<EOF

✅ 安装完成。下一步:

1. 编辑 .env 填入凭据。弱硬件部署建议:
     ENABLE_PII_MASKING=true
     PII_USE_GLINER=false        # 不加载 torch/gliner
     LLM_SEARCH_MODEL=qwen-plus  # search_web 用快模型
   另外按需调整 Milvus / OSS / 钉钉 配置。

2. 启动 Milvus（如果还没跑）:
     docker compose -f deployments/milvus/docker-compose.yml up -d
   （见 docs/DEPLOY_LINUX.md）

3. 启动服务:
     source .venv/bin/activate
     python main.py
   或后台: nohup python main.py > app.log 2>&1 &
   健康检查: curl http://127.0.0.1:8000/health

4. (可选) 导入已有知识库到 OSS Wiki:
     python scripts/import_kb.py "/path/to/your/kb" --exclude 原始转录

详见 docs/DEPLOY_LINUX.md
EOF
