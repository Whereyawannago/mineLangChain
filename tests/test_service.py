"""服务层（service/）的协议与不变量测试。

为什么这里全用假 agent：``create_app(cfg, agent=...)`` 就是测试注入点。真 ``build_agent()``
要拉 torch + embedding，几十秒起步，还得有 API key —— 而服务层要验的东西（身份只从 header
出、断连真取消、失败不静默 200、SSE 事件词汇表）跟模型一点关系都没有。用假 agent 让这些
断言离线、毫秒级、可重复地跑。

⚠️ 本文件里绝大多数用例是**回归测试**：每条都对应一个曾经实测通过的缺陷（探针跑出来的，
不是推测），注释里写了当时的现象。改断言前请先读注释。

异步用例不依赖 pytest-asyncio（本仓库没装），一律用 ``asyncio.run()`` 自驱。
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.types import Command

from agent.context import ROLE_ADMIN, ROLE_USER, UserContext, current_context
from agent.llm import DEFAULT_MODEL
from service import ServiceConfig, create_app
from service.events import keepalive_frame
from service.runner import AgentRunner
from service.schemas import MAX_MESSAGE_CHARS

#: 异常里典型的机密内容：连接串 / 文件路径 / 账号报错。断言它不出现在响应里。
SECRET = "sqlite3.OperationalError: database is locked at /home/deploy/data/memory/checkpoints.sqlite"

#: search_docs 的双通道产物（agent/rag/search_tool.py 的 build_artifact）。
#: artifact 不进模型上下文，但必须能到前端 —— 否则 UI 无法显示引用、也无法做接地校验。
TOOL_ARTIFACT = {
    "schema_version": 1,
    "count": 2,
    "sources": ["notes/a.md", "notes/b.md"],
    "documents": [{"id": 1}, {"id": 2}],
}


# ────────────────────────────── 假 agent ──────────────────────────────


class FakeInterrupt:
    """只模仿服务层真正读到的那一个属性（``.value``）。

    不 import ``langgraph.types.Interrupt``：那是 LangGraph 内部结构，版本间会漂；
    服务层用的是 ``getattr(intr, "value", None)``，测试就照着这个契约造。
    """

    def __init__(self, value: object) -> None:
        self.value = value


class ReadOnlyCheckpointer:
    """SqliteSaver 的现状：没有 ``delete_thread`` —— 所以 DELETE 必须回 501。"""


class DeletingCheckpointer:
    def __init__(self) -> None:
        self.deleted: list[str] = []

    def delete_thread(self, thread_id: str) -> None:
        self.deleted.append(thread_id)


class FakeAgent:
    """按 LangGraph 的事件形状产出 ``(mode, event)``，不碰模型、不碰磁盘。"""

    def __init__(
        self,
        *,
        tokens: tuple[str, ...] = ("你", "好"),
        tool: bool = True,
        interrupt: bool = False,
        error: BaseException | None = None,
        checkpointer: object | None = None,
    ) -> None:
        self.tokens = tokens
        self.tool = tool
        self.interrupt = interrupt
        self.error = error
        self.checkpointer = ReadOnlyCheckpointer() if checkpointer is None else checkpointer
        #: run 结束后 get_state 回读到的消息（turn_count 就是它的长度）
        self.state_messages = [
            HumanMessage(content="上一轮问题"),
            AIMessage(content="上一轮回答"),
            HumanMessage(content="本轮问题"),
        ]
        # ── 观测点 ──
        self.calls: list[dict] = []
        self.seen_contexts: list = []
        self.worker_threads: list[str] = []

    # LangGraph 编译图的调用签名：input 位置参数 + config/context/stream_mode 关键字
    def stream(self, payload, *, config=None, context=None, stream_mode=None):
        modes = list(stream_mode or [])
        self.calls.append({"payload": payload, "config": config, "context": context, "modes": modes})
        # 这两行是「ContextVar 设在哪个线程」的断言依据：RAG 的 ACL 读的是
        # current_context()，若在这里取到 None，检索会 fail-closed 成 0 命中且**不报错**。
        self.seen_contexts.append(current_context())
        self.worker_threads.append(threading.current_thread().name)

        if self.error is not None:
            raise self.error

        for text in self.tokens:
            yield (
                "messages",
                (AIMessageChunk(content=text), {"ls_model_name": "fake-model", "langgraph_node": "model"}),
            )
        if self.tool:
            # custom：agent/tools.py 的 slow_lookup 用 get_stream_writer() 推进度
            yield ("custom", {"event": "progress", "step": 1, "total": 5, "query": "q"})
            yield ("updates", {"tools": {"messages": [
                AIMessage(content="", tool_calls=[
                    {"id": "c1", "name": "slow_lookup", "args": {"query": "q"}, "type": "tool_call"},
                ]),
                ToolMessage(
                    content="<docs>…几千字的检索 XML，必须被 clip…</docs>",
                    name="slow_lookup",
                    tool_call_id="c1",
                    artifact=TOOL_ARTIFACT,
                ),
            ]}})
        if self.interrupt:
            # LangGraph 不抛异常，而是把中断当 updates 里的 __interrupt__ 键 yield 出来
            yield ("updates", {"__interrupt__": [FakeInterrupt({
                "action_requests": [{"name": "slow_lookup", "args": {"query": "q"}}],
                "review_configs": None,
            })]})
        if "values" in modes:
            yield ("values", {"messages": [1, 2, 3]})

    def get_state(self, config):
        tasks = ()
        if self.interrupt:
            tasks = (SimpleNamespace(interrupts=(
                FakeInterrupt({"action_requests": [{"name": "slow_lookup"}]}),
            )),)
        return SimpleNamespace(values={"messages": self.state_messages}, next=(), tasks=tasks)

    def get_state_history(self, config):
        yield SimpleNamespace(
            checkpoint_id="cp-2", created_at="t2", next=(),
            values={"messages": self.state_messages},
        )
        yield SimpleNamespace(
            checkpoint_id="cp-1", created_at="t1", next=("model",),
            values={"messages": self.state_messages[:1]},
        )


class SlowAgent(FakeAgent):
    """按固定节奏产事件，并记录「同时在 stream 里的 run 数」。

    ``max_active`` 是并发不变量的唯一硬证据：曾实测断连后闸门放给下一个请求、
    而旧 worker 还在跑，于是 max_active=2 —— 两个 agent.stream 同时压一条 sqlite 连接。
    """

    def __init__(self, *, steps: int = 5, delay: float = 0.05, **kwargs) -> None:
        super().__init__(**kwargs)
        self.steps = steps
        self.delay = delay
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def stream(self, payload, *, config=None, context=None, stream_mode=None):
        self.seen_contexts.append(current_context())
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            for _ in range(self.steps):
                time.sleep(self.delay)
                yield ("messages", (AIMessageChunk(content="x"), {"ls_model_name": "fake-model"}))
        finally:
            with self._lock:
                self.active -= 1


# ────────────────────────────── 工具函数 ──────────────────────────────


def make_cfg(**overrides) -> ServiceConfig:
    """默认 dev + 本机；每个测试只覆盖自己关心的那几项（超时调短，失败别拖）。"""
    base = dict(
        host="127.0.0.1",
        port=8000,
        max_concurrency=1,
        queue_timeout=5,
        cancel_grace_seconds=5,
        auth_mode="dev",
        token="",
        cors_origins=("*",),
        default_user_id="local-dev",
        admin_user_ids="",
        clip_chars=2000,
    )
    base.update(overrides)
    return ServiceConfig(**base)


@contextmanager
def client_for(fake: FakeAgent | None = None, **cfg_overrides):
    """``with`` 进去才会跑 lifespan（建 agent + runner）；不进去就是「未就绪」状态。"""
    fake = fake if fake is not None else FakeAgent()
    app = create_app(make_cfg(**cfg_overrides), agent=fake)
    with TestClient(app) as client:
        yield client, fake


def parse_sse(text: str) -> list[tuple[str, dict]]:
    """SSE 文本 → ``[(事件名, data)]``。注释帧（keep-alive）与 id 行跳过。"""
    events: list[tuple[str, dict]] = []
    for block in text.split("\n\n"):
        name, data = None, None
        for line in block.splitlines():
            if not line or line.startswith(":"):
                continue
            if line.startswith("event: "):
                name = line[len("event: "):]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        if name is not None:
            events.append((name, data if data is not None else {}))
    return events


def payload_of(events: list[tuple[str, dict]], name: str) -> dict:
    """取某个事件名的第一份 data（没有就报错，比 [0] 抛 IndexError 好读）。"""
    for event_name, data in events:
        if event_name == name:
            return data
    raise AssertionError(f"事件流里没有 {name!r}，实际收到：{[n for n, _ in events]}")


def names_of(events: list[tuple[str, dict]]) -> list[str]:
    return [name for name, _ in events]


def post_stream(client: TestClient, *, user: str = "tester", **body) -> list[tuple[str, dict]]:
    body.setdefault("message", "hi")
    body.setdefault("session_id", "s1")
    resp = client.post("/run/stream", json=body, headers={"X-User-Id": user})
    assert resp.status_code == 200, resp.text
    return parse_sse(resp.text)


# ────────────────────────────── 就绪探针 ──────────────────────────────


def test_health_is_503_before_agent_ready():
    """未就绪必须是 503。

    曾实测返回 ``200 {"agent_ready": false}`` —— 编排系统会把正在加载 embedding 的实例
    判活，流量进来全吃 503，滚动更新形同没有就绪门。
    """
    app = create_app(make_cfg(), agent=FakeAgent())
    client = TestClient(app)  # 故意不进 with：lifespan 不跑 = agent 未构建
    assert client.get("/health").status_code == 503
    assert client.post("/run", json={"message": "hi"}).status_code == 503


def test_health_reports_runtime_facts():
    with client_for() as (client, _):
        body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["agent_ready"] is True
    assert body["memory_backend"] == "memory"  # conftest.py 强制的，防止测试写真实 sqlite
    assert body["auth_mode"] == "dev"
    assert body["max_concurrency"] == 1
    assert body["model"] == (os.getenv("ANTHROPIC_MODEL") or DEFAULT_MODEL)


def test_health_is_503_while_agent_is_building_and_200_after():
    """构建必须放后台线程，否则就绪门形同虚设。

    uvicorn 是「lifespan startup 跑完之后才 bind 端口」的 —— 实测过：`build_agent()`
    卡在 HuggingFace 网络重试的那三分钟里，端口根本没在监听，/health 连 503 都发不出去，
    客户端只拿到 connection refused。编排侧就区分不了「正在加载 embedding」和「进程挂了」。
    """
    release = threading.Event()
    built = FakeAgent()

    def slow_builder():
        assert release.wait(10)  # 卡住，模拟几十秒的 torch + embedding 加载
        return built

    app = create_app(make_cfg(), builder=slow_builder)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 503
        assert "正在构建" in resp.json()["detail"]
        # 构建期间业务端点也得是 503（不是 connection refused、也不是 500）
        assert client.post("/run", json={"message": "hi"}).status_code == 503
        assert client.get("/threads/local-dev:s1").status_code == 503

        release.set()
        for _ in range(200):
            if client.get("/health").status_code == 200:
                break
            time.sleep(0.05)
        assert client.get("/health").status_code == 200
        run = client.post(
            "/run", json={"message": "hi", "session_id": "s1"}, headers={"X-User-Id": "bob"}
        )
    assert run.status_code == 200
    assert run.json()["answer"] == "你好"


def test_build_failure_keeps_health_503_and_stays_sanitized():
    """构建失败不能让进程假装活着，也不能无限重试刷日志。"""
    def boom():
        raise RuntimeError("ANTHROPIC_API_KEY 缺失，路径 /home/deploy/.env")

    app = create_app(make_cfg(), builder=boom)
    with TestClient(app) as client:
        for _ in range(200):
            resp = client.get("/health")
            if "构建失败" in resp.json().get("detail", ""):
                break
            time.sleep(0.05)
        assert resp.status_code == 503
        detail = resp.json()["detail"]
        assert "构建失败" in detail and "RuntimeError" in detail
        # 原始异常消息只进服务端日志：里面可能带路径 / 凭据
        assert "/home/deploy" not in resp.text
        assert client.post("/run", json={"message": "hi"}).status_code == 503


def test_index_serves_debug_page():
    """旧调试台保留在 /static/index.html（根路径已让给 React 产物，见 app.py 的 index）。"""
    with client_for() as (client, _):
        resp = client.get("/static/index.html")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")

    html = resp.text
    # Markdown 渲染器必须存在且被接到流式链路上（累加到 _raw、渲染到 .md-body）
    assert "function renderMarkdown" in html
    assert "renderMarkdown(el._raw)" in html
    assert "_raw +=" in html
    # 刻意不引第三方 CDN：本机实测连不上外网，离线时调试页会静默退化成纯文本。
    # 想换成 marked/DOMPurify 就得先把依赖 vendor 到 service/static/ 下。
    assert "<script src=" not in html.lower(), "调试页必须自包含（无网络也能用）"
    # 先转义再做 markdown 变换 —— 这是堆 XSS 的唯一屏障，顺序反了就失效
    assert "esc(text).split" in html


# ────────────────────────────── SSE 协议 ──────────────────────────────


def test_stream_sets_sse_headers_and_thread_id():
    """少了 X-Accel-Buffering，nginx 默认 proxy_buffering on 会把整段流缓冲到结束才吐。"""
    with client_for() as (client, _):
        resp = client.post(
            "/run/stream", json={"message": "hi", "session_id": "s1"}, headers={"X-User-Id": "tester"}
        )
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["cache-control"] == "no-cache"
    assert resp.headers["x-accel-buffering"] == "no"
    assert resp.headers["x-thread-id"] == "tester:s1"


def test_stream_event_vocabulary_and_order():
    """事件词汇表就是前端的契约（service/events.py 的 EVENT_TYPES）。

    曾实测只收到 ``start / token / custom / done`` 四种自造名字，且 ToolMessage 从不转发
    —— 前端无从知道工具调了什么、检索到了哪些来源。
    """
    with client_for(FakeAgent(interrupt=True)) as (client, _):
        events = post_stream(client)
    assert names_of(events) == [
        "run_started",
        "token",
        "token",
        "tool_progress",
        "tool_call",
        "tool_result",
        "interrupt",
        "final",
        "done",
    ]


def test_run_started_echoes_identity_and_modes():
    with client_for() as (client, _):
        events = post_stream(client, user="tester", session_id="s1")
    started = payload_of(events, "run_started")
    assert started["user_id"] == "tester"
    assert started["role"] == ROLE_USER
    assert started["thread_id"] == "tester:s1"
    assert started["run_id"]
    # values（每节点全量快照）默认不订：白烧 CPU 和带宽
    assert started["modes"] == ["messages", "custom", "updates"]
    assert started["debug_stream"] is False


def test_final_carries_answer_tools_sources_and_state():
    with client_for(FakeAgent(interrupt=True)) as (client, _):
        events = post_stream(client)
    final = payload_of(events, "final")
    assert final["answer"] == "你好"
    assert final["tools_used"] == ["slow_lookup"]
    # sources 曾实测全丢：没订阅到 ToolMessage，前端就永远看不到引用来源
    assert final["sources"] == TOOL_ARTIFACT["sources"]
    assert final["interrupted"] is True
    # interrupt_info 曾实测永远为空：中断信息没被收进 final
    assert final["action_requests"] == [{"name": "slow_lookup", "args": {"query": "q"}}]
    # run 结束回读 checkpoint —— 证明短期记忆真的落库了（装配层的照妖镜）
    assert final["turn_count"] == 3
    assert final["thread_id"] == "tester:s1"
    assert final["cancelled"] is False


def test_tool_result_exposes_artifact_sources_and_is_clipped():
    with client_for() as (client, _):
        events = post_stream(client)
    result = payload_of(events, "tool_result")
    assert result["name"] == "slow_lookup"
    assert result["sources"] == TOOL_ARTIFACT["sources"]
    assert result["count"] == 2
    assert len(result["text"]) < len("<docs>…几千字的检索 XML，必须被 clip…</docs>") + 32
    call = payload_of(events, "tool_call")
    assert call["name"] == "slow_lookup"
    assert call["args"] == {"query": "q"}  # 取自 updates 里的 AIMessage，args 是完整的


def test_state_update_and_model_name_only_in_debug():
    with client_for() as (client, _):
        plain = post_stream(client)
    with client_for() as (client, _):
        debug = post_stream(client, debug_stream=True)

    assert "state_update" not in names_of(plain)
    assert "state_update" in names_of(debug)
    assert payload_of(debug, "run_started")["modes"] == ["messages", "custom", "updates", "values"]
    # debug 时 token 带模型名/节点名 —— 用来判 SummarizationMiddleware 的摘要调用是否混进了流
    debug_token = payload_of(debug, "token")
    assert debug_token["model"] == "fake-model"
    assert debug_token["node"] == "model"
    assert "model" not in payload_of(plain, "token")


def test_sse_frames_carry_incremental_ids():
    """``id:`` 让浏览器断线重连时能带 Last-Event-ID 回来。"""
    with client_for() as (client, _):
        text = client.post(
            "/run/stream", json={"message": "hi", "session_id": "s1"}, headers={"X-User-Id": "tester"}
        ).text
    ids = [line[len("id: "):] for line in text.splitlines() if line.startswith("id: ")]
    assert ids == [str(i) for i in range(1, len(ids) + 1)]
    assert len(ids) >= 5
    assert keepalive_frame() == ": keep-alive\n\n"


# ────────────────────────────── P0-1 身份 ──────────────────────────────


def test_identity_contextvar_is_visible_inside_worker_thread():
    """ACL fail-closed 是**静默**的：worker 里取不到身份 = 检索 0 命中且不报错。"""
    fake = FakeAgent()
    with client_for(fake, admin_user_ids="tester") as (client, _):
        client.post(
            "/run/stream",
            json={"message": "hi", "session_id": "s1"},
            headers={"X-User-Id": "tester", "X-Role": ROLE_ADMIN},
        )
    ctx = fake.seen_contexts[0]
    assert ctx is not None, "worker 线程里看不到身份 → RAG ACL 会 fail-closed，检索静默 0 命中"
    assert (ctx.user_id, ctx.thread_id, ctx.role) == ("tester", "tester:s1", ROLE_ADMIN)
    # 必须真的在另一个线程里（同步 stream 不能在事件循环线程跑）
    assert fake.worker_threads[0] != threading.current_thread().name
    # 两条身份通道都得有：context 喂 ToolRuntime（偏好工具），ContextVar 喂 retriever 的 ACL
    assert fake.calls[0]["context"] is ctx
    assert fake.calls[0]["config"] == {"configurable": {"thread_id": "tester:s1"}}


def test_request_body_cannot_override_identity():
    """P0：请求体里曾能填 user_id / role / thread_id，任何客户端都能冒充他人（实测通过）。"""
    fake = FakeAgent()
    with client_for(fake) as (client, _):
        resp = client.post(
            "/run/stream",
            json={
                "message": "hi",
                "session_id": "s1",
                "user_id": "mallory",
                "role": "admin",
                "thread_id": "alice:secret",
            },
            headers={"X-User-Id": "alice"},
        )
    assert resp.status_code == 200  # 多余字段忽略，而不是 422（老客户端不该被打断）
    ctx = fake.calls[0]["context"]
    assert ctx.user_id == "alice"
    assert ctx.role == ROLE_USER
    assert ctx.thread_id == "alice:s1"  # 由服务端用鉴权后的 user_id 拼，客户端碰不到


def test_admin_role_requires_whitelist():
    """admin 在 acl.py 里放行全集。越权成本应该是「配一个真 admin」，不是「改个 header 写法」。"""
    fake = FakeAgent()
    with client_for(fake, admin_user_ids="root, ops") as (client, _):
        for user, role in [("bob", "admin"), ("root", "admin"), ("ops", "ADMIN"), ("eve", "root")]:
            client.post("/run/stream", json={"message": "hi", "session_id": "s"}, headers={
                "X-User-Id": user, "X-Role": role,
            })
    assert [call["context"].role for call in fake.calls] == [
        ROLE_USER,   # bob 不在白名单 → 降级
        ROLE_ADMIN,  # root 在
        ROLE_ADMIN,  # ops 在（大小写不敏感）
        ROLE_USER,   # "root" 不是合法角色名 → 回落 user
    ]


def test_token_mode_requires_valid_bearer():
    with client_for(FakeAgent(), auth_mode="token", token="s3cret") as (client, _):
        body = {"message": "hi", "session_id": "s1"}
        assert client.post("/run", json=body, headers={"X-User-Id": "a"}).status_code == 401
        assert client.post(
            "/run", json=body, headers={"X-User-Id": "a", "Authorization": "Bearer wrong"}
        ).status_code == 401
        resp = client.post(
            "/run", json=body, headers={"X-User-Id": "a", "Authorization": "Bearer s3cret"}
        )
    assert resp.status_code == 200


def test_token_mode_without_configured_token_rejects_everything():
    """没配 token 就开 token 模式 = 全部 401，而不是「空 token 等于放行」。"""
    with client_for(FakeAgent(), auth_mode="token", token="") as (client, _):
        assert client.post("/run", json={"message": "hi"}).status_code == 401
        assert client.get("/threads/local-dev:s1").status_code == 401


def test_unsupported_auth_mode_fails_at_startup():
    """配置拼错要在启动时炸，不能等第一个请求进来才 500。"""
    with pytest.raises(RuntimeError, match="不支持"):
        create_app(make_cfg(auth_mode="oauth"))


def test_cors_never_allows_credentials():
    """曾实测：allow_credentials=True + origin=* → Starlette 回显任意 Origin 且带
    ``Access-Control-Allow-Credentials: true``，等于任何网页都能跨源调用本服务。"""
    with client_for(FakeAgent()) as (client, _):
        resp = client.get("/health", headers={"Origin": "https://evil.example"})
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "*"
    assert "access-control-allow-credentials" not in resp.headers


# ────────────────────────────── P0-1 thread 归属 ──────────────────────────────


def test_cross_user_thread_access_is_forbidden():
    """曾实测：bob 带 ``thread_id=alice:s1`` 调 /resume 返回 200 —— 靠猜 id 就能读写别人的
    短期记忆（里面可能装着上一轮检索到的私有笔记）。"""
    with client_for(FakeAgent()) as (client, _):
        bob = {"X-User-Id": "bob"}
        assert client.get("/threads/alice:s1", headers=bob).status_code == 403
        assert client.get("/threads/alice:s1/history", headers=bob).status_code == 403
        assert client.delete("/threads/alice:s1", headers=bob).status_code == 403
        assert client.post(
            "/resume", json={"thread_id": "alice:s1", "decisions": [{"type": "approve"}]}, headers=bob
        ).status_code == 403
        # 前缀必须是 "<user_id>:"，"bobby:x" 不该被 "bob" 命中
        assert client.get("/threads/bobby:s1", headers=bob).status_code == 403
        assert client.get("/threads/bob:", headers=bob).status_code == 403
        # 自己的会话放行
        assert client.get("/threads/bob:s1", headers=bob).status_code == 200


# ────────────────────────────── HITL ──────────────────────────────


def test_resume_sends_command_with_decisions():
    """decisions 与 interrupt 的 action_requests **按位置配对**（同 main.py 的约定），
    edit 决策必须走 LangChain 1.x HumanInTheLoopMiddleware 要求的 ``edited_action`` 形状。"""
    fake = FakeAgent()
    with client_for(fake) as (client, _):
        resp = client.post("/resume", json={
            "thread_id": "bob:s1",
            "decisions": [
                {"type": "edit", "edited_action": {"name": "slow_lookup", "args": {"query": "safe"}}},
                {"type": "reject"},
            ],
        }, headers={"X-User-Id": "bob"})
    assert resp.status_code == 200
    payload = fake.calls[0]["payload"]
    assert isinstance(payload, Command)
    assert payload.resume == {"decisions": [
        {"type": "edit", "edited_action": {"name": "slow_lookup", "args": {"query": "safe"}}},
        {"type": "reject"},
    ]}


def test_resume_edit_decision_accepted_by_real_hitl_middleware():
    """回归：把 /resume 实际发出的 edit 决策喂给真实 HumanInTheLoopMiddleware._process_decision，
    防止单测只用 FakeAgent 导致与 LangChain 框架契约漂移（曾出现缺 edited_action 报 KeyError）。"""
    from agent.middleware.human_in_the_loop import make_human_in_the_loop_middleware

    fake = FakeAgent()
    with client_for(fake) as (client, _):
        resp = client.post("/resume", json={
            "thread_id": "bob:s1",
            "decisions": [
                {"type": "edit", "edited_action": {"name": "slow_lookup", "args": {"query": "edited"}}},
            ],
        }, headers={"X-User-Id": "bob"})
    assert resp.status_code == 200
    emitted_decision = fake.calls[0]["payload"].resume["decisions"][0]

    mw = make_human_in_the_loop_middleware()
    tool_call = {"type": "tool_call", "name": "slow_lookup", "args": {"query": "orig"}, "id": "tc-1"}
    revised, tool_msg = mw._process_decision(
        emitted_decision, tool_call, mw.interrupt_on["slow_lookup"]
    )
    assert tool_msg is None
    assert revised["name"] == "slow_lookup"
    assert revised["args"] == {"query": "edited"}
    assert revised["id"] == "tc-1"


@pytest.mark.parametrize("decisions", [
    [],                            # min_length=1：空决策恢复不了任何中断
    [{"type": "banana"}],          # 非法决策类型（必须与中间件的 allowed_decisions 一致）
    [{"type": "edit"}],            # edit 不带 edited_action → 422
    [{"type": "edit", "args": {"query": "x"}}],  # 旧格式（缺 edited_action）→ 422
    [{"type": "edit", "edited_action": {"name": "", "args": {"query": "x"}}}],
    [{"type": "edit", "edited_action": {"name": "slow_lookup", "args": {}}}],
    [{"type": "approve"}, None],
    "approve",                     # 不是列表
])
def test_resume_validates_decisions(decisions):
    with client_for(FakeAgent()) as (client, _):
        resp = client.post(
            "/resume", json={"thread_id": "bob:s1", "decisions": decisions},
            headers={"X-User-Id": "bob"},
        )
    assert resp.status_code == 422


def test_thread_state_reports_pending_interrupts():
    fake = FakeAgent(interrupt=True)
    with client_for(fake) as (client, _):
        resp = client.get("/threads/bob:s1?limit=2", headers={"X-User-Id": "bob"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["thread_id"] == "bob:s1"
    assert body["user_id"] == "bob"
    assert body["message_count"] == 3
    assert len(body["messages"]) == 2          # limit 生效：全量正文走这里，不走 SSE
    assert [m["role"] for m in body["messages"]] == ["assistant", "user"]
    assert body["pending_interrupts"] == [
        {"value": {"action_requests": [{"name": "slow_lookup"}]}}
    ]


def test_thread_history_reports_message_counts():
    """checkpoint 历史也是摘要中间件的观测窗口：某步之后 message_count 突然变小 = 压缩了。"""
    with client_for(FakeAgent()) as (client, _):
        resp = client.get("/threads/bob:s1/history", headers={"X-User-Id": "bob"})
    rows = resp.json()["checkpoints"]
    assert [r["checkpoint_id"] for r in rows] == ["cp-2", "cp-1"]
    assert [r["message_count"] for r in rows] == [3, 1]
    assert rows[1]["next"] == ["model"]


def test_delete_thread_is_501_when_checkpointer_cannot_delete():
    """「说删了其实没删」是记忆系统里最难查的 bug —— 不支持就明说。"""
    with client_for(FakeAgent()) as (client, _):
        resp = client.delete("/threads/bob:s1", headers={"X-User-Id": "bob"})
    assert resp.status_code == 501
    assert "不支持删除" in resp.json()["detail"]


def test_delete_thread_calls_checkpointer_when_supported():
    cp = DeletingCheckpointer()
    with client_for(FakeAgent(checkpointer=cp)) as (client, _):
        resp = client.delete("/threads/bob:s1", headers={"X-User-Id": "bob"})
    assert resp.status_code == 200
    assert resp.json() == {"deleted": "bob:s1"}
    assert cp.deleted == ["bob:s1"]


# ────────────────────────────── 入参边界 ──────────────────────────────


def test_message_length_is_bounded():
    """实测 5 万字符照收：输入不设限 = 把成本和上下文炸裂的风险交给客户端。"""
    with client_for(FakeAgent()) as (client, _):
        bob = {"X-User-Id": "bob"}
        assert client.post("/run", json={"message": ""}, headers=bob).status_code == 422
        assert client.post("/run", json={"message": "x" * (MAX_MESSAGE_CHARS + 1)}, headers=bob).status_code == 422
        assert client.post("/run", json={"message": "x" * MAX_MESSAGE_CHARS}, headers=bob).status_code == 200
        assert client.post("/run", json={}, headers=bob).status_code == 422


def test_session_id_generates_new_thread_when_absent():
    fake = FakeAgent()
    with client_for(fake) as (client, _):
        client.post("/run/stream", json={"message": "hi"}, headers={"X-User-Id": "bob"})
        client.post("/run/stream", json={"message": "hi"}, headers={"X-User-Id": "bob"})
    first, second = (call["context"].thread_id for call in fake.calls)
    assert first.startswith("bob:") and second.startswith("bob:")
    assert first != second  # 缺省 session = 新会话（服务端随机短 id）


# ────────────────────────────── P0-3 失败不静默 ──────────────────────────────


def test_run_surfaces_failure_as_500_without_leaking_details():
    """P0：曾实测 worker 抛错时 /run 返回 ``200 {"content": "", "interrupted": false}``
    —— API key 错、sqlite 锁、模型报错全被吞成「成功」，脚本和 evals 一律判通过。"""
    with client_for(FakeAgent(error=RuntimeError(SECRET))) as (client, _):
        resp = client.post("/run", json={"message": "hi", "session_id": "s1"}, headers={"X-User-Id": "bob"})
    assert resp.status_code == 500
    body = resp.json()
    assert body["error_type"] == "RuntimeError"
    assert body["error"]  # 有一行脱敏文案
    assert body["answer"] == ""
    assert body["thread_id"] == "bob:s1"  # 带回去，调用方好定位是哪一轮失败
    assert SECRET not in resp.text
    assert "database is locked" not in resp.text


def test_stream_error_event_is_sanitized():
    with client_for(FakeAgent(error=RuntimeError(SECRET))) as (client, _):
        events = post_stream(client, user="bob")
    assert names_of(events)[-1] == "done"  # 出错也要有终止帧，否则前端一直转圈
    err = payload_of(events, "error")
    assert err["error_type"] == "RuntimeError"
    assert SECRET not in json.dumps(err, ensure_ascii=False)


def test_run_returns_aggregated_json():
    """/run 与 /run/stream 共用同一套 ``(name, dict)`` 事件核心 —— 不是把 SSE 文本再解析回来。"""
    with client_for(FakeAgent(interrupt=True)) as (client, _):
        resp = client.post("/run", json={"message": "hi", "session_id": "s1"}, headers={"X-User-Id": "bob"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "你好"
    assert body["thread_id"] == "bob:s1"
    assert body["run_id"]
    assert body["tools_used"] == ["slow_lookup"]
    assert body["sources"] == TOOL_ARTIFACT["sources"]
    assert body["interrupted"] is True
    assert body["action_requests"] == [{"name": "slow_lookup", "args": {"query": "q"}}]
    assert body["turn_count"] == 3
    assert body["error"] is None


# ────────────────────────────── P0-2 取消与串行化 ──────────────────────────────


def test_gate_serializes_concurrent_runs():
    """max_concurrency=1 是「同步 SqliteSaver 不能并发跑事务」的兜底，必须真的生效。"""
    fake = SlowAgent(steps=5, delay=0.05)
    runner = AgentRunner(fake, make_cfg(max_concurrency=1, queue_timeout=30))

    async def scenario() -> None:
        runner.start()
        ctx = UserContext(user_id="bob", thread_id="bob:s1")
        await asyncio.gather(*[
            runner.run_once(context=ctx, payload={"messages": []}) for _ in range(3)
        ])

    asyncio.run(scenario())
    assert fake.max_active == 1, f"同时在跑的 run 峰值 {fake.max_active}，闸门没起作用"


def test_gate_honours_configured_parallelism():
    """反向断言：闸门不是「永远只放一个」，调大就该真的并行（换 Async/Postgres 后端后）。"""
    fake = SlowAgent(steps=4, delay=0.05)
    runner = AgentRunner(fake, make_cfg(max_concurrency=2, queue_timeout=30))

    async def scenario() -> None:
        runner.start()
        ctx = UserContext(user_id="bob", thread_id="bob:s1")
        await asyncio.gather(*[
            runner.run_once(context=ctx, payload={"messages": []}) for _ in range(2)
        ])

    asyncio.run(scenario())
    assert fake.max_active == 2


def test_queue_timeout_reports_busy_instead_of_hanging():
    fake = SlowAgent(steps=40, delay=0.05)  # 单个 run 约 2s
    runner = AgentRunner(fake, make_cfg(max_concurrency=1, queue_timeout=1))

    async def scenario():
        runner.start()
        ctx = UserContext(user_id="bob", thread_id="bob:s1")
        return await asyncio.gather(*[
            runner.run_once(context=ctx, payload={"messages": []}) for _ in range(2)
        ])

    results = asyncio.run(scenario())
    busy = [r for r in results if r["error"] and r["error"]["error_type"] == "QueueTimeout"]
    assert len(busy) == 1, f"应恰好一个请求排队超时，实际 {results}"
    assert "繁忙" in busy[0]["error"]["detail"]


def test_client_disconnect_stops_worker_thread():
    """P0 回归：断连后 worker 必须**真的**停下。

    探针实测（断连于 t=0.03s，第二个请求 t=4.01s 返回）：旧 run 白跑到底，
    且 STATE max_active=2 —— 两个 agent.stream 同时压在一条 sqlite 连接上，
    正是 max_concurrency=1 想避免的事。
    """
    fake = SlowAgent(steps=1_000_000, delay=0.02)  # 事实上跑不完 = 模拟卡住的 run
    runner = AgentRunner(fake, make_cfg(max_concurrency=1, cancel_grace_seconds=5))

    async def scenario() -> tuple[int, int]:
        runner.start()
        ctx = UserContext(user_id="bob", thread_id="bob:s1")
        gen = runner.iter_events(context=ctx, payload={"messages": []})
        seen = 0
        async for _name, _data in gen:
            seen += 1
            if seen >= 3:
                break              # 模拟客户端断开：消费方直接走人
        await gen.aclose()         # starlette 关流就是这个动作
        at_close = fake.max_active
        await asyncio.sleep(0.6)   # 给 worker 足够时间「继续白跑」，如果它没停
        return at_close, fake.active

    _at_close, still_active = asyncio.run(scenario())
    assert still_active == 0, "断连后 worker 仍在跑 agent.stream —— 取消没生效"
    runner.close()


def test_worker_thread_is_cleaned_up_after_normal_run():
    fake = SlowAgent(steps=2, delay=0.01)
    runner = AgentRunner(fake, make_cfg())

    async def scenario():
        runner.start()
        ctx = UserContext(user_id="bob", thread_id="bob:s1")
        result = await runner.run_once(context=ctx, payload={"messages": []})
        await asyncio.sleep(0.2)
        return result

    result = asyncio.run(scenario())
    assert result["error"] is None
    assert fake.active == 0
    # ContextVar 用完必须 reset：线程池里的线程是复用的，残留身份会串到下一个请求
    assert current_context() is None
    runner.close()


def test_contextvar_is_reset_in_worker_thread_even_on_error():
    """worker 线程会复用；异常路径漏 reset = 下一个请求可能带着上一个人的身份跑 ACL。"""
    fake = FakeAgent(error=RuntimeError("boom"))
    runner = AgentRunner(fake, make_cfg())

    async def scenario():
        runner.start()
        ctx = UserContext(user_id="bob", thread_id="bob:s1", role=ROLE_ADMIN)
        await runner.run_once(context=ctx, payload={"messages": []})
        # 再跑一次不带身份的（worker 线程大概率复用同一条）
        await runner.run_once(context=UserContext(user_id="bob", thread_id="bob:s2"), payload={})

    asyncio.run(scenario())
    assert fake.seen_contexts[0].role == ROLE_ADMIN
    assert fake.seen_contexts[1].role == ROLE_USER
    runner.close()


# ─────────────────────────── P1 回归：摘要流过滤 / /run 不截断 / 登录 / 惰性库 ───────────────────────────


def test_run_does_not_truncate_long_answer_at_clip_chars():
    """POST /run 应返回流式累加的完整回答，而不是被 final.answer 的 clip_chars 静默截断。"""
    long_text = "A" * 120
    fake = FakeAgent(tokens=("A" * 60, "A" * 60), tool=False)
    with client_for(fake, clip_chars=30) as (client, _):
        resp = client.post("/run", json={"message": "hi", "session_id": "s1"}, headers={"X-User-Id": "bob"})
    assert resp.status_code == 200
    assert resp.json()["answer"] == long_text


def test_summarization_middleware_chunks_filtered_from_stream():
    """SummarizationMiddleware.before_model 广播出的摘要模型 chunk 不得混进用户回答流。"""
    class SummaryLeakAgent(FakeAgent):
        def stream(self, payload, *, config=None, context=None, stream_mode=None):
            yield ("messages", (
                AIMessageChunk(content="内部摘要草稿"),
                {"langgraph_node": "SummarizationMiddleware.before_model"},
            ))
            yield ("messages", (
                AIMessageChunk(content="真正回答"),
                {"langgraph_node": "model"},
            ))

    with client_for(SummaryLeakAgent(tool=False)) as (client, _):
        events = post_stream(client, user="bob")
    tokens = "".join(d["text"] for n, d in events if n == "token")
    assert tokens == "真正回答"
    assert "内部摘要草稿" not in payload_of(events, "final")["answer"]


def test_login_rejects_when_jwt_secret_empty(tmp_path):
    """dev/token 模式未配 jwt_secret 时，/api/login 不得用空密钥签发 JWT。"""
    from service.users import SQLiteUserStore

    store = SQLiteUserStore(tmp_path / "u.sqlite")
    store.set_user("alice", "pw", "user")
    app = create_app(make_cfg(auth_mode="dev", jwt_secret=""), agent=FakeAgent(), user_store=store)
    with TestClient(app) as client:
        resp = client.post("/api/login", json={"username": "alice", "password": "pw"})
    assert resp.status_code == 503


def test_lifespan_keeps_user_store_lazy_when_no_seed(monkeypatch):
    """未配置 seed_users 时，lifespan 启动期不得触碰账号库。"""
    called = False

    def fail_build(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("无 seed 时不应在 lifespan 建库")

    monkeypatch.setattr("service.app.build_user_store", fail_build)
    with client_for(FakeAgent(), seed_users="") as (client, _):
        assert client.get("/health").status_code == 200
    assert called is False
