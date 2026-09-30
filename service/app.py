"""FastAPI 应用工厂 —— 把 build_agent() 包成 HTTP + SSE 服务。

路由：
  GET    /health                      就绪探针（未构建完 → 503）
  POST   /api/login                   登录（账号表验证 → 签发 JWT；不鉴权、不依赖 agent）
  GET    /api/me                      当前身份（前端刷新后用 token 恢复会话）
  GET    /                            React 产物（web/dist）或自带调试页（service/static）
  POST   /run/stream                  流式对话（SSE）
  POST   /run                         非流式对话（JSON；失败 → 500 + JSON 体）
  POST   /resume                      恢复 HITL 中断（SSE）
  GET    /threads/{thread_id}         会话状态 + 待审批中断
  GET    /threads/{thread_id}/history checkpoint 历史（观测摘要中间件）
  DELETE /threads/{thread_id}         删短期记忆（重置会话 / 遗忘）

启动：
  uv run python run_server.py
  uv run uvicorn service:create_app --factory --host 127.0.0.1 --port 8000

⚠️ 单 worker。agent 是进程内编译的（checkpointer/store 双检锁单例 + BM25 内存索引 + torch），
   多 worker = 多份 sqlite 连接 + 每份几百 MB，且并发写会撞锁。要横向扩先换 PostgresSaver。

为什么 build_agent() 放**后台线程**、而不是在 lifespan 里同步跑：
torch import + embedding 加载实测几十秒，而 uvicorn 是「lifespan startup 跑完之后才 bind
端口」的 —— 同步构建的话，那几十秒里端口根本没在监听（实测过：build 卡在 HF 网络重试的
三分钟里，端口一直 connection refused），/health 连 503 都发不出去，编排侧区分不了
「正在加载」和「进程挂了」。现在的顺序是：lifespan 立即 yield → 端口马上监听 →
构建在 daemon 线程里跑 → 期间 /health 与 /run 都回 503 → 构建完成自动转 200。
另一版曾经的坑是未就绪时返回 200 + agent_ready=false：就绪与否必须体现在**状态码**上，
否则编排系统会把正在加载的实例判活，流量进来全吃错误。

身份传递是两条路（见 runner.py 第 1 条）：header → UserContext → stream(context=...)
喂 ToolRuntime（偏好工具用），且 worker 线程内 set_current_context 喂 retriever 侧的 ACL。
两条都得有，少一条就是「检索静默 0 命中」。
"""
from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from agent import bootstrap, build_agent
from agent.context import ROLE_ADMIN, ROLE_USER, backend_name
from agent.llm import DEFAULT_MODEL

from .auth import (
    assert_supported_auth_mode,
    build_context,
    context_for_thread,
    make_access_token,
    resolve_identity,
)
from .config import ServiceConfig
from .events import EVENT_TYPES, serialize_message
from .runner import AgentRunner, resume_command
from .schemas import (
    ChatRequest,
    HealthResponse,
    LoginRequest,
    LoginResponse,
    MeResponse,
    ResumeRequest,
    RunResponse,
    ThreadHistoryResponse,
    ThreadStateResponse,
)
from .users import UserStoreBase, build_user_store

logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
#: React 19 前端（web/）的生产构建产物。存在则接管根路径，不存在（未 build）回退调试页。
_WEB_DIST = Path(__file__).resolve().parents[1] / "web" / "dist"

#: SSE 响应头。X-Accel-Buffering 少了它，nginx 默认 proxy_buffering on 会把整段流
#: 缓冲到结束才吐 —— 表现为「流式失效」，且极难定位（实测过响应头里两个都是 None）。
_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _build_in_background(app: FastAPI, runner: AgentRunner, builder: Callable[[], Any]) -> None:
    """在后台线程里构建 agent，成功后挂到 app.state 与 runner 上。

    不放在事件循环里跑：build_agent() 是同步阻塞的（torch import + embedding 加载 + BM25
    校验），放进 loop 会把整个服务的响应都卡住 —— 连 /health 都答不上来，那和没修一样。

    失败不重试：构建失败通常是配置/环境问题（缺 API key、模型缓存不在、sqlite 不可写），
    重试只会把同一份日志刷几十遍。让 /health 持续回 503，把「起不来」暴露给部署侧。
    """
    try:
        built = builder()
    except Exception as exc:  # noqa: BLE001
        logger.exception("[service] agent 构建失败，/health 将持续返回 503")
        app.state.build_error = type(exc).__name__  # 只存类名：完整消息可能带路径/凭据
        return
    app.state.agent = built
    runner.bind(built)
    logger.info("[service] agent 就绪 — memory=%s", backend_name())


def create_app(
    cfg: ServiceConfig | None = None,
    *,
    agent: Any = None,
    builder: Callable[[], Any] = build_agent,
    user_store: UserStoreBase | None = None,
) -> FastAPI:
    """构造 FastAPI 应用。

    Args:
        cfg:        缺省读环境变量。
        agent:      预构建的 agent —— **测试注入点**。传了就完全跳过构建，于是协议/鉴权/取消
                    这些测试完全离线（不需要 API key、磁盘、HF 模型）。这正是
                    tests/conftest.py 用占位 key 的前提。
        builder:    构建 agent 的可调用对象，缺省 build_agent。测试用它注入「慢构建 / 构建失败」
                    来验证未就绪期间的 503 —— 真 build_agent() 要拉 torch，几十秒起步，
                    拿它测就绪门等于把单测变成分钟级。
        user_store: 账号库 —— 测试注入点（sqlite 指到 tmp_path）。缺省由
                    build_user_store 决定：配了 AGENT_SERVICE_MYSQL_DSN 连线上 MySQL，
                    否则回落本机 sqlite。登录不依赖 agent，但建连/建表延到首次
                    使用（见 _ensure_store） —— 应用构造本身永远不碰库。
    """
    cfg = cfg or ServiceConfig.from_env()
    # 配置错误在启动时炸，不要等第一个请求进来才 500
    assert_supported_auth_mode(cfg)

    # 账号库**惰性**实例化：dev 模式的存量测试从不碰 /api/login，不该因为建应用就
    # 去连库（sqlite 会在仓库 data/ 下写文件；MySQL 会真建连）。Dsn 配了连 MySQL，
    # 没配回落 sqlite（conftest 把记忆后端强制进内存同理）。
    _store_box: list[UserStoreBase | None] = [user_store]

    def _ensure_store() -> UserStoreBase:
        if _store_box[0] is None:
            _store_box[0] = build_user_store(cfg.mysql_dsn, cfg.users_db)
        return _store_box[0]

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        bootstrap()  # 入口引导：.env → HF 缓存 → 日志（幂等，见 agent/bootstrap.py）
        for problem in cfg.validate():
            logger.warning("[service] 配置提醒：%s", problem)
        # seed 只在表为空时写入：重启不覆盖运行期改过的密码（见 users.py）。
        _ensure_store().seed_from_spec(cfg.seed_users)
        app.state.agent = None
        app.state.build_error = None  # 构建失败的异常类名（完整堆栈只进日志）
        runner = AgentRunner(None, cfg)
        runner.start()  # Semaphore 要绑运行中的事件循环，只能在这里建
        app.state.runner = runner

        if agent is not None:
            app.state.agent = agent
            runner.bind(agent)
            logger.info("[service] 使用外部注入的 agent（跳过构建）")
        else:
            # 构建必须在后台线程：理由见模块 docstring（uvicorn 先跑完 startup 才 bind 端口）。
            # daemon=True —— 关停时不为它阻塞进程退出；构建到一半被丢掉是无害的。
            threading.Thread(
                target=_build_in_background,
                args=(app, runner, builder),
                name="agent-build",
                daemon=True,
            ).start()
            logger.info("[service] 已在后台开始构建 agent（首次会加载 embedding / 校验 BM25）…")

        logger.info(
            "[service] 监听中 — %s:%d auth=%s concurrency=%d memory=%s（就绪前 /health 回 503）",
            cfg.host, cfg.port, cfg.auth_mode, cfg.max_concurrency, backend_name(),
        )
        yield
        runner.close()
        app.state.runner = None
        logger.info("[service] 已关闭")

    app = FastAPI(
        title="mineLangChain service",
        version="0.2.0",
        description="LangChain 1.x agent 的 HTTP/SSE 服务层。事件词汇表：" + ", ".join(EVENT_TYPES),
        lifespan=lifespan,
    )
    app.state.cfg = cfg
    app.state.agent = None
    app.state.runner = None
    app.state.user_store = user_store  # 可能为 None（惰性），登录时会补齐
    # 必须在 create_app 时就初始化，不能只靠 lifespan：lifespan 没跑（探针抢在 startup 前、
    # 或 TestClient 不进 with）时 /health 会因 AttributeError 变成 500，而不是该有的 503。
    app.state.build_error = None

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        # 身份走 header 不走 cookie，所以不需要 credentials。
        # 开着它 + 通配 origin，Starlette 会**回显任意 Origin** 并带
        # Access-Control-Allow-Credentials: true（实测过），等于允许任意网页跨源调用本服务。
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Thread-Id"],
    )

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR), html=True), name="static")
    # React 产物的哈希资源（js/css）：只挂 assets/ 子目录，不把整个 dist 暴露成静态树。
    if (_WEB_DIST / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=str(_WEB_DIST / "assets")), name="react-assets")

    # ─────────────────────────── 内部辅助 ───────────────────────────

    def _not_ready_detail(request: Request) -> str:
        """503 的原因要能区分「还在构建」和「构建失败」—— 前者该等，后者该报警。"""
        failed = request.app.state.build_error
        return f"agent 构建失败（{failed}），详见服务端日志" if failed else "agent 正在构建中"

    def _runner(request: Request) -> AgentRunner:
        runner = request.app.state.runner
        # is_ready：构建期间 runner 已经存在但还没拿到 agent，同样得回 503
        if runner is None or not runner.is_ready:
            raise HTTPException(status_code=503, detail=_not_ready_detail(request))
        return runner

    def _compiled(request: Request) -> Any:
        compiled = request.app.state.agent
        if compiled is None:
            raise HTTPException(status_code=503, detail=_not_ready_detail(request))
        return compiled

    def _sse(frames: Any, thread_id: str | None) -> StreamingResponse:
        headers = dict(_SSE_HEADERS)
        if thread_id:
            headers["X-Thread-Id"] = thread_id
        return StreamingResponse(frames, media_type="text/event-stream", headers=headers)

    # ─────────────────────────── 基础 ───────────────────────────

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        """就绪探针。构建中 / 构建失败 → 503，让部署侧「等」而不是「杀」/「放流量进来」。"""
        if request.app.state.agent is None:
            raise HTTPException(status_code=503, detail=_not_ready_detail(request))
        return HealthResponse(
            status="ok",
            memory_backend=backend_name(),
            model=os.getenv("ANTHROPIC_MODEL") or DEFAULT_MODEL,
            agent_ready=True,
            auth_mode=cfg.auth_mode,
            max_concurrency=cfg.max_concurrency,
        )

    @app.get("/", include_in_schema=False)
    def index() -> Any:
        # 优先级：React 生产构建 > 旧版单文件调试台（/static/index.html 仍可直接访问）
        web_index = _WEB_DIST / "index.html"
        if web_index.is_file():
            return FileResponse(str(web_index))
        index_file = _STATIC_DIR / "index.html"
        if index_file.is_file():
            return FileResponse(str(index_file))
        return {"message": "mineLangChain service", "docs": "/docs", "health": "/health"}

    # ─────────────────────────── 登录 ───────────────────────────

    @app.post("/api/login", response_model=LoginResponse)
    def login(body: LoginRequest) -> LoginResponse:
        """账号表验证 → 签发 JWT。

        故意不碰 agent 就绪门（不用 _runner/_compiled）：构建几十秒期间也应该能登录，
        前端进对话页后再自行轮询 /health 决定能不能发消息。
        dev/token 模式下也可用（方便同一套前端本地联调），但身份链路的权威入口是 jwt 模式。
        """
        role = _ensure_store().verify(body.username, body.password)
        if role is None:
            # 不区分“用户不存在 / 密码错”（防枚举），也不写哪一半错了
            logger.warning("[auth] 登录失败 username=%r", body.username)
            raise HTTPException(status_code=401, detail="用户名或密码错误")
        # 角色以白名单为准：账号表写了 admin 但不在白名单 → 签发的就是 user
        # （签发时定死，resolve_identity 里的降级只是第二道门）。
        granted = role if (role != ROLE_ADMIN or body.username in cfg.admin_ids()) else ROLE_USER
        token, expires_in = make_access_token(cfg, user_id=body.username, role=granted)
        logger.info("[auth] 登录成功 user=%s role=%s expires_in=%d", body.username, granted, expires_in)
        return LoginResponse(token=token, user_id=body.username, role=granted, expires_in=expires_in)

    @app.get("/api/me", response_model=MeResponse)
    def me(request: Request) -> MeResponse:
        """当前身份 —— 前端刷新后用 localStorage 里的 token 恢复会话。"""
        identity = resolve_identity(request, cfg)
        return MeResponse(user_id=identity.user_id, role=identity.role, auth_mode=cfg.auth_mode)

    # ─────────────────────────── 对话 ───────────────────────────

    @app.post("/run/stream")
    async def run_stream(body: ChatRequest, request: Request) -> StreamingResponse:
        ctx = build_context(request, cfg, session_id=body.session_id)
        logger.info(
            "[service] /run/stream user=%s role=%s thread=%s debug=%s",
            ctx.user_id, ctx.role, ctx.thread_id, body.debug_stream,
        )
        frames = _runner(request).stream_turn(
            context=ctx,
            payload={"messages": [{"role": "user", "content": body.message}]},
            request=request,  # 传进去才能在客户端断开时真取消（见 runner.py 第 2 条）
            debug_stream=body.debug_stream,
        )
        return _sse(frames, ctx.thread_id)

    @app.post("/run", response_model=RunResponse)
    async def run(body: ChatRequest, request: Request) -> Any:
        ctx = build_context(request, cfg, session_id=body.session_id)
        logger.info("[service] /run user=%s role=%s thread=%s", ctx.user_id, ctx.role, ctx.thread_id)
        result = await _runner(request).run_once(
            context=ctx,
            payload={"messages": [{"role": "user", "content": body.message}]},
        )

        error = result.get("error")
        if error:
            # 必须是 5xx：曾因这里返回 200 + 空 content，把 agent 失败（API key 错、
            # sqlite 锁、模型报错）静默变成「成功」，脚本与 evals 全判通过。
            # 用 JSONResponse 而不是 HTTPException，是为了把 thread_id 一起带回去，
            # 调用方好定位是哪一轮失败的。
            logger.error(
                "[service] /run 失败 thread=%s type=%s", ctx.thread_id, error.get("error_type")
            )
            return JSONResponse(
                status_code=500,
                content={
                    "thread_id": result.get("thread_id") or ctx.thread_id,
                    "run_id": result.get("run_id"),
                    "answer": "",
                    "error": error.get("detail"),
                    "error_type": error.get("error_type"),
                },
            )
        return RunResponse(**result)

    @app.post("/resume")
    async def resume(body: ResumeRequest, request: Request) -> StreamingResponse:
        """HITL 决策回填 —— 取代 main.py 里的 input()。"""
        # context_for_thread 会校验 thread 归属：不校验就能靠猜 thread_id 恢复/读取
        # 别人的会话（实测过 200 通过），并把长期记忆写进错误的命名空间。
        ctx = context_for_thread(request, cfg, thread_id=body.thread_id)
        decisions = [d.model_dump(exclude_none=True) for d in body.decisions]
        logger.info(
            "[service] /resume user=%s thread=%s decisions=%s",
            ctx.user_id, ctx.thread_id, [d.get("type") for d in decisions],
        )
        frames = _runner(request).stream_turn(
            context=ctx, payload=resume_command(decisions), request=request
        )
        return _sse(frames, ctx.thread_id)

    # ─────────────────────────── 会话状态 ───────────────────────────

    @app.get("/threads/{thread_id}", response_model=ThreadStateResponse)
    def thread_state(
        thread_id: str,
        request: Request,
        limit: int = Query(default=20, ge=1, le=200, description="只返回最近 N 条消息"),
    ) -> ThreadStateResponse:
        """会话当前状态 —— 也是「记忆真的落库了吗」的验证入口。"""
        ctx = context_for_thread(request, cfg, thread_id=thread_id)
        state = _compiled(request).get_state({"configurable": {"thread_id": thread_id}})
        values = getattr(state, "values", None)
        messages = list(values.get("messages") or ()) if isinstance(values, dict) else []
        pending = [
            {"value": getattr(intr, "value", None)}
            for task in (getattr(state, "tasks", None) or ())
            for intr in (getattr(task, "interrupts", None) or ())
        ]
        return ThreadStateResponse(
            thread_id=thread_id,
            user_id=ctx.user_id,
            role=ctx.role,
            message_count=len(messages),
            next=list(getattr(state, "next", None) or ()),
            pending_interrupts=pending,
            messages=[serialize_message(m, clip_chars=cfg.clip_chars) for m in messages[-limit:]],
        )

    @app.get("/threads/{thread_id}/history", response_model=ThreadHistoryResponse)
    def thread_history(
        thread_id: str,
        request: Request,
        limit: int = Query(default=10, ge=1, le=50),
    ) -> ThreadHistoryResponse:
        """checkpoint 历史 —— 也是摘要中间件的观测窗口：某一步之后 message_count
        突然变小，就是 SummarizationMiddleware 把老消息压缩了。"""
        context_for_thread(request, cfg, thread_id=thread_id)
        history = list(_compiled(request).get_state_history(
            {"configurable": {"thread_id": thread_id}}
        ))
        rows: list[dict[str, Any]] = []
        for snapshot in history[:limit]:
            values = getattr(snapshot, "values", None)
            messages = values.get("messages") if isinstance(values, dict) else None
            rows.append({
                "checkpoint_id": getattr(snapshot, "checkpoint_id", None),
                "created_at": getattr(snapshot, "created_at", None),
                "next": list(getattr(snapshot, "next", None) or ()),
                "message_count": len(messages) if messages is not None else None,
            })
        return ThreadHistoryResponse(thread_id=thread_id, checkpoints=rows)

    @app.delete("/threads/{thread_id}")
    def thread_delete(thread_id: str, request: Request) -> dict[str, str]:
        """删短期记忆（重置会话 / 遗忘权）。长期偏好走 delete_user_preference 工具。

        checkpointer 不支持删除时明确回 501 —— 「说删了其实没删」是记忆系统里最难查的 bug。
        """
        context_for_thread(request, cfg, thread_id=thread_id)
        checkpointer = getattr(_compiled(request), "checkpointer", None)
        delete_thread = getattr(checkpointer, "delete_thread", None)
        if delete_thread is None:
            raise HTTPException(
                status_code=501,
                detail=f"当前 checkpointer（{type(checkpointer).__name__}）不支持删除 thread",
            )
        delete_thread(thread_id)
        logger.info("[service] 已删除 thread=%s", thread_id)
        return {"deleted": thread_id}

    # ─────────────────── React SPA 回退（仅当已构建产物）───────────────────
    # BrowserRouter 的 /login /chat 硬刷新会打到服务端；除已注册路由外的一切 GET
    # 都回 index.html 交给前端路由。注册在所有路由**之后**，FastAPI 按注册序匹配，
    # 不会遮蔽上面的 API；未命中的 API 路径从 404 JSON 变成 SPA 页是可接受的代价
    # （/docs 里能区分，且旧调试台在 /static/index.html 直链保留）。
    if (_WEB_DIST / "index.html").is_file():
        @app.get("/{full_path:path}", include_in_schema=False)
        def spa_fallback(full_path: str) -> FileResponse:
            return FileResponse(str(_WEB_DIST / "index.html"))

    return app
