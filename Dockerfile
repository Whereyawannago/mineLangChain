# syntax=docker/dockerfile:1
# =============================================================================
# mineLangChain 服务镜像 —— 对应 docs/上线部署计划.md 阶段 1
#
# 构建：  docker compose build
# 灌库：  docker compose run --rm app uv run --frozen python demos/ingest_obsidian_notes.py
# 启动：  docker compose up -d
#
# ⚠️ 四条硬约束（都有历史踩坑记录，改动前先读）：
#   1. WORKDIR=/app 不可变更 —— BM25 索引 HMAC 签名包含 data/ 文件绝对路径
#      （agent/rag/bm25_index.py），换路径 = 签名失配 = 静默全量重建。
#   2. 单 worker —— agent 是进程内编译（sqlite 单例 + BM25 内存索引 + torch），
#      多 worker 必撞锁。CMD 固定跑 run_server.py，勿加 --workers。
#   3. HF 缓存烧进镜像（/app/.huggingface）—— 启动即命中缓存，
#      agent.bootstrap.configure_hf_offline 自动转离线，运行时不连 huggingface.co。
#      升级模型时先在线重 build（见文末注释）。
#   4. 前端产物走多阶段构建（web-build）—— 本机 web/dist 不进上下文（.dockerignore），
#      镜像里的 dist 永远由 npm ci + tsc + vite 从源码重建，不会出现陈旧页面。
# =============================================================================

# ── 前端构建阶段：React 19（web/）→ /web/dist ──
FROM node:22-alpine AS web-build
WORKDIR /web
# 依赖层先只拷 lock，改前端源码不触发 npm 重装
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    HF_HOME=/app/.huggingface

# uv 官方静态二进制（单文件，无额外依赖）
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# ── 依赖层：先只拷 lock，代码频繁改动不触发重装依赖 ──
# 注意：uv.lock 是跨平台 universal lock，Linux 上会解析到 PyPI 的 torch 默认 wheel
# （自带 CUDA 运行库，镜像会大 ~3-4GB）。磁盘紧张的机器可在 sync 之后追加：
#   RUN .venv/bin/python -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cpu
# 但这偏离 lock 的哈希锁定，属于知情选择，别当默认做法。
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# ── 代码层 ──
COPY . .
# React 生产构建：service/app.py 检测到 web/dist/index.html 就接管根路径（含 SPA 回退），
# 旧调试台仍保留在 /static/index.html。
COPY --from=web-build /web/dist /app/web/dist

# ── 构建期预下载 embedding 模型（BAAI/bge-small-zh-v1.5，~93MB）──
# 服务器（尤其国内机器）直连 huggingface.co 不通时，取消下一行注释：
# ENV HF_ENDPOINT=https://hf-mirror.com
RUN .venv/bin/python -c "from agent.rag.embeddings import build_embeddings; build_embeddings(); print('[build] embedding model cached into image')"

# 服务默认监听（可被 compose / .env 覆盖）。
# token 模式与密钥由部署侧注入，镜像里不放任何秘密。
ENV AGENT_SERVICE_HOST=0.0.0.0 \
    AGENT_SERVICE_PORT=8000

EXPOSE 8000

CMD ["uv", "run", "--frozen", "python", "run_server.py"]
