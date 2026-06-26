# DingTalk Helper — Multi-Agent bot
# 基于 Debian bookworm (glibc 2.36),所有 manylinux_2_28 wheel 直接可用,
# 不再受 CentOS 7 的 glibc 2.17 / GCC 4.8 / Rust 限制。
FROM python:3.11-slim

ENV TZ=Asia/Shanghai \
    LANG=C.UTF-8 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# 运行时依赖:
#   build-essential  — 极少数包仍可能源码编译
#   libgl1/libglib2.0-0/libsndfile1 — torch / transformers / gliner 运行时 .so
#   libgomp1         — torch OpenMP
#   curl             — HEALTHCHECK 用
#   tini             — PID 1 正确处理信号(优雅退出)
#   gosu             — entrypoint 里降权到 appuser(比 su/sudo 干净,不残留 sh 进程)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        tini \
        gosu \
        libgl1 \
        libglib2.0-0 \
        libsndfile1 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) 先装 CPU 版 torch(避免从默认 PyPI 拉到 2GB+ 的 CUDA 包)。
#    gliner 依赖 torch,先把 CPU torch 装好,后续 pip 就不会重复拉。
#    国内若 download.pytorch.org 慢,可换镜像:
#      --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cpu
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

# 2) 装其余依赖(清华 PyPI 镜像加速)
COPY requirements.txt .
RUN pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3) 复制项目代码 + 本地 GLiNER 模型(862MB,已含在仓库内)
COPY . .

# 4) 运行时目录(SQLite checkpointer / Obsidian vault);
#    生产环境通过 volume 挂载覆盖,这里只保证空目录存在以便首次启动
RUN mkdir -p /app/data /app/vault

# 5) 入口脚本:以 root 启动 → chown 挂载目录 → gosu 降到 appuser 执行 CMD。
#    sed 去 CRLF:脚本在 Windows 上编辑可能带 \r,会导致容器内 "/bin/sh^M: bad interpreter"。
COPY docker-entrypoint.sh /app/docker-entrypoint.sh
RUN sed -i 's/\r$//' /app/docker-entrypoint.sh && chmod +x /app/docker-entrypoint.sh

# 创建非 root 用户(但不在 Dockerfile 里 USER 切换 —— 由 entrypoint 用 gosu 降权,
# 这样启动时才能以 root 身份 chown 挂载目录,否则宿主机挂进来的 data/vault 是 root
# 属主,appuser 写不进去,SQLite 会报 "attempt to write a readonly database")。
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
# 注意:不设 USER appuser,容器以 root 启动,entrypoint 完成降权。

EXPOSE 8000

# 健康检查:main.py 暴露了 /health
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

# tini(PID 1)→ entrypoint(chown + 降权)→ CMD(uvicorn,以 appuser 运行)
ENTRYPOINT ["/usr/bin/tini", "--", "/app/docker-entrypoint.sh"]

# 生产模式:不 reload。--workers 1 必须:应用在进程内存里维护
# _conv_locks(会话锁)和 memoized _components,多 worker 会各自一份导致状态分裂。
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
