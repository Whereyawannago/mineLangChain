# syntax=docker/dockerfile:1
# =============================================================================
# myLangChain 服务镜像 —— 对应 docs/上线部署计划.md 阶段 1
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
# pyproject.toml 已将 Linux 下的 torch 显式锁定到 pytorch-cpu 源（见 [tool.uv.sources]），
# 避免拉取 ~5GB 的 CUDA/NVIDIA GPU 运行库，同时保留 uv.lock 完整哈希校验。
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# ── 构建期预下载 embedding 模型（BAAI/bge-small-zh-v1.5，~93MB）──
# 故意放在 COPY . . 之前：改业务代码/前端时命中 Docker 层缓存，不重下模型。
# 国内服务器直连 huggingface.co 不通时，构建时传 --build-arg HF_ENDPOINT=https://hf-mirror.com
# ⚠️ ARG HF_ENDPOINT= 为空时 BuildKit 仍会导出 HF_ENDPOINT=""，而 huggingface_hub 用
#    os.environ.get("HF_ENDPOINT", "https://huggingface.co") —— 空串会让 ENDPOINT 变成 ""
#    导致请求无域名直接报错，因此为空时必须显式 unset。
ARG EMBED_MODEL_NAME=BAAI/bge-small-zh-v1.5
ARG HF_ENDPOINT=
RUN if [ -n "$HF_ENDPOINT" ]; then export HF_ENDPOINT="$HF_ENDPOINT"; else unset HF_ENDPOINT; fi && \
    .venv/bin/python -c "from langchain_huggingface import HuggingFaceEmbeddings; HuggingFaceEmbeddings(model_name='${EMBED_MODEL_NAME}', model_kwargs={'device': 'cpu', 'trust_remote_code': False}); print('[build] embedding model cached into image')"

# ── 代码层（.huggingface 已在 .dockerignore 排除，不会覆盖上方缓存）──
COPY . .
# React 生产构建：service/app.py 检测到 web/dist/index.html 就接管根路径（含 SPA 回退），
# 旧调试台仍保留在 /static/index.html。
COPY --from=web-build /web/dist /app/web/dist

# 服务默认监听（可被 compose / .env 覆盖）。
# token 模式与密钥由部署侧注入，镜像里不放任何秘密。
ENV AGENT_SERVICE_HOST=0.0.0.0 \
    AGENT_SERVICE_PORT=8000

EXPOSE 8000

CMD ["uv", "run", "--frozen", "python", "run_server.py"]
