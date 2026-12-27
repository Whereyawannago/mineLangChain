# 07 服务层（FastAPI + SSE）

> 覆盖文件：`service/config.py`(117行)、`auth.py`(113行)、`events.py`(120行)、`schemas.py`(97行)、`runner.py`(492行★最难)、`app.py`(365行)、`run_server.py`(91行)
> 服务层的本质：**把"进程内一个同步的 LangGraph 生成器"翻译成"网络上一个异步的 SSE 事件流"**，同时守住鉴权、并发、取消三条线。

## 7.0 分层地图

```
run_server.py    命令行参数 → uvicorn（入口）
app.py           路由 + 生命周期（HTTP 层）
 ├─ config.py    环境变量 → ServiceConfig（进程级读一次）
 ├─ auth.py      HTTP 头 → UserContext（身份）
 ├─ schemas.py   请求体/响应体的 pydantic 模型（协议）
 ├─ runner.py    UserContext + payload → 异步事件泵（执行）
 └─ events.py    (事件名, dict) → SSE 文本帧（序列化，唯一出口）
```

## 7.1 `config.py` —— 服务配置

```python
# service/config.py : 51-85（骨架）
@dataclass(frozen=True)
class ServiceConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    max_concurrency: int = 1
    queue_timeout: int = 60
    cancel_grace_seconds: int = 30
    auth_mode: str = AUTH_DEV          # "dev" | "token"
    token: str = ""
    cors_origins: tuple[str, ...] = field(default_factory=lambda: ("*",))
    default_user_id: str = "local-dev"
    admin_user_ids: str = ""
    clip_chars: int = 2000

    @classmethod
    def from_env(cls) -> "ServiceConfig":
        return cls(host=(os.getenv("AGENT_SERVICE_HOST") or "127.0.0.1").strip(), ...)
```

💡 **`@classmethod` + `from_env` 命名**：类工厂的惯用法——"从环境变量构造"这种带解析逻辑的构造不塞 `__init__`，而是给一个有名字的备用构造器（`ServiceConfig.from_env()` 自读性远好于满位置参数的 `ServiceConfig(...)`）。

### validate()：提醒而不是拒启

```python
# service/config.py : 91-116（节选）
def validate(self) -> list[str]:
    problems: list[str] = []
    if self.auth_mode == AUTH_TOKEN and not self.token:
        problems.append("auth_mode=token 但没配 AGENT_SERVICE_TOKEN：所有请求都会 401。")
    if self.host not in _LOCALHOSTS and self.auth_mode == AUTH_DEV:
        problems.append(f"监听 {self.host} 但 auth_mode=dev：任何人都能靠 X-User-Id 冒充别人。")
    if self.max_concurrency > 1:
        problems.append("max_concurrency>1 而后端仍是同步 SqliteSaver：并发 run 可能撞 sqlite 事务。")
    return problems
```

返回"问题清单"由启动时打 WARNING——部署新手的环境变量小错不该让进程起不来，但一定要在日志里喊出来。**上次服务器 401 事故的第一现场就是这条 WARNING**（token 配成了字面量 `***`）。

### 为什么默认并发是 1（架构级约束）

`t : 18-26`：checkpointer/store 是**同步** SqliteSaver/SqliteStore，且全进程共用一条连接（`backends.open_sqlite`）；两个请求同时开显式事务必炸。要提并发，先换 AsyncSqliteSaver（aiosqlite）或 PostgresSaver——**顺序不能反**。这条约束一路传导到：uvicorn 单 worker、runner 的 Semaphore、Dockerfile 的 `MAX_CONCURRENCY=1`。

## 7.2 `auth.py` —— 头里取身份，body 一概不信

```python
# service/auth.py : 60-82（resolve_identity 全文）
def resolve_identity(request: Request, cfg: ServiceConfig) -> Identity:
    headers = request.headers
    if cfg.auth_mode == AUTH_TOKEN:
        auth_header = headers.get("Authorization", "")
        expected = f"Bearer {cfg.token}"
        # compare_digest：普通 != 会因短路比较泄漏 token 长度/前缀信息
        if not cfg.token or not hmac.compare_digest(auth_header, expected):
            raise HTTPException(status_code=401, detail="缺少或错误的 Authorization Bearer token")

    user_id = (headers.get("X-User-Id") or cfg.default_user_id).strip() or cfg.default_user_id
    role = (headers.get("X-Role") or "").strip().lower()

    if role not in VALID_ROLES:
        role = ROLE_USER                                # 非法值静默降级 + WARNING
    elif role == ROLE_ADMIN and user_id not in cfg.admin_ids():
        role = ROLE_USER                                # 越权请求 admin → 降为 user
    return Identity(user_id=user_id, role=role)
```

三个安全点逐一品：

1. 💡 **`hmac.compare_digest`**：定长时间比较，防"计时侧信道"——普通 `!=` 遇到第一个不同字符就返回，攻击者可以通过测响应耗时逐字符猜出 token。凡"秘密值比对"一律用这个函数。
   ⚠️ `not cfg.token` 排第一：**token 未配置时任何请求都 401**（空串拼成 `"Bearer "` 永远配不上合理输入，且这是配置事故而不是漏洞）。
2. **身份只从 header 解析**（`t : 8-9`）：曾实测"header 写 alice、body 写 mallory，agent 拿到 mallory"的漏洞——所以 `schemas.py` 里**根本不存在** user_id 字段（见 7.4）。
3. **admin 是白名单特权**（`t : 10-12`）：越权成本应该是"配置一个真 admin"，不是"换个 header 写法"。

### thread 归属校验

```python
# service/auth.py : 99-112（context_for_thread）
identity = resolve_identity(request, cfg)
if not thread_id.startswith(f"{identity.user_id}:") or thread_id == f"{identity.user_id}:":
    raise HTTPException(status_code=403, detail="thread_id 与当前身份不匹配，拒绝访问该会话")
```

回顾 [[03 上下文管理（记忆与身份）]] 的 `new_thread_id` 格式 `<user_id>:<session>`——前缀就是归属证明。`t : 102-104` 论证了不校验的深层危害：能造出"user_id 与 thread_id 错位"的 UserContext，短期记忆读别人的、长期记忆写自己的、ACL 按自己 role 过滤——**三个维度错位，静默污染两个租户**。

`build_context`（`t : 85-96`）与 `context_for_thread` 的分工：新会话由服务端**派生** thread_id（客户端只给 session_id）；操作已有会话则**校验**客户端交回的 thread_id。

## 7.3 `events.py` —— 前后端唯一契约

```python
# service/events.py : 33-44
EVENT_TYPES: tuple[str, ...] = (
    "run_started",     # {run_id, thread_id, user_id, role, modes, debug_stream}
    "token",           # {text}                     LLM 逐 token
    "tool_call",       # {name, args}               模型发起工具调用
    "tool_progress",   # {data}                     工具内 get_stream_writer 推的
    "tool_result",     # {name, sources, count, text}
    "state_update",    # {node, ...}                仅 debug_stream
    "interrupt",       # {action_requests, review_configs}  HITL 暂停
    "final",           # {answer, tools_used, ..., turn_count, next}
    "error",           # {detail, error_type}       脱敏一行文本
    "done",            # {}                         流的最后一条
)
```

```python
# service/events.py : 49-55
def sse_frame(event: str, data: Any, *, seq: int | None = None) -> str:
    """一条 SSE 帧。seq 会写成 ``id:`` —— 断线重连时浏览器能带 Last-Event-ID 回来。"""
    lines = [f"event: {event}"]
    if seq is not None:
        lines.append(f"id: {seq}")
    lines.append("data: " + json.dumps(data, ensure_ascii=False, default=str))
    return "\n".join(lines) + "\n\n"
```

💡 **SSE 协议**就这么朴素：`text/event-stream` 响应里，每条消息就是 `event:`/`id:`/`data:` 行 + 一个空行。💡 `json.dumps(default=str)` 让任何不可序列化对象降级成 str 而不是炸掉整个流；`ensure_ascii=False` 保住中文原文。

`serialize_message`（`t : 93-119`）把 LangChain 消息对象折成 JSON 友好 dict——注意 `t : 115-118`：**artifact.sources 被特意透传**给 UI（服务层丢掉它，前端就没法做引用展示与接地校验）。正文一律 `clip()` 截断并标注 `…(+N)`（`t : 86-90`），防止几千字的 XML 检索块逐条轰炸浏览器。

## 7.4 `schemas.py` —— 协议即文档

```python
# service/schemas.py : 22-30
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)   # 8000 上限
    session_id: str | None = Field(default=None, max_length=128)
    debug_stream: bool = False
    # 注意：没有任何身份字段！—— t:3-5 注释记录了曾经的 body 冒充漏洞
```

```python
# service/schemas.py : 33-46（HITL 决策）
DecisionType = Literal["approve", "edit", "reject"]    # 必须与中间件 allowed_decisions 一致

class Decision(BaseModel):
    type: DecisionType
    args: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _edit_needs_args(self) -> "Decision":
        if self.type == "edit" and not self.args:
            raise ValueError("type='edit' 必须同时给出 args（替换后的完整工具入参）")
        return self
```

💡 **`@model_validator(mode="after")`**：pydantic v2 的**跨字段校验**钩子，在所有单字段校验完成后执行——"edit 必须带 args"这种字段间约束没法用 Field 表达。不拦的后果：中间件拿到空入参在 worker 里炸，客户端只见脱敏错误。
💡 `MAX_MESSAGE_CHARS = 8000`（`t : 17-19`）：llm.py 只管了输出上限，输入不设限等于把成本和上下文炸裂风险交给客户端（实测 5 万字符照收过）。

## 7.5 `runner.py` —— 全场最难（492 行，值得逐段啃）

### 要解决的根本矛盾

`agent.stream()` 是**同步生成器**（torch/sqlite 都是同步库），FastAPI 的世界是**异步事件循环**。硬约束：同步生成器不能跑在事件循环线程里（会冻结整个服务），只能丢给工作线程——于是产生四件"不显眼但做错就出事的事"（模块 docstring `t : 3-24`，逐条对应下面小标题）：

1. ContextVar 必须设在**工作线程内**（否则 ACL fail-closed → 检索静默 0 命中）；
2. 闸门必须等 worker **真停了**才放（否则并发 1 名存实亡）；
3. 队列跨线程只能走 `call_soon_threadsafe`（asyncio.Queue 非线程安全）；
4. run 结束回读一次 checkpoint（证明短期记忆真的落库）。

### 总体结构

```python
# service/runner.py : 200-267（iter_events 骨架）
async def iter_events(self, *, context, payload, request=None, debug_stream=False):
    run_id = uuid.uuid4().hex
    config = {"configurable": {"thread_id": context.thread_id}}
    modes = list(_BASE_MODES) + (["values"] if debug_stream else [])   # ("messages","custom","updates")
    yield "run_started", {...}                       # ① 先报元信息

    if gate is not None:                             # ② 抢并发闸门
        try:
            await asyncio.wait_for(gate.acquire(), timeout=self._cfg.queue_timeout)
            acquired = True
        except asyncio.TimeoutError:
            yield "error", {"detail": "服务繁忙：排队超过 ...", "error_type": "QueueTimeout"}
            yield "done", {}
            return

    try:
        async for item in self._pump(...):           # ③ 真正的事件泵
            yield item
    except Exception as exc:
        yield "error", public_error(exc)             # ④ 异常→脱敏事件
    finally:
        if acquired and gate is not None:
            gate.release()                           # ⑤ 放闸（_pump 已确认 worker 停了）
    if flags["cancelled"]:
        yield "error", {"error_type": "ClientDisconnected", ...}
    yield "done", {}
```

### `_pump`：线程 ↔ 事件循环的桥梁

```python
# service/runner.py : 282-319（核心设置）
loop = asyncio.get_running_loop()
queue: asyncio.Queue = asyncio.Queue()
cancel = threading.Event()
sentinel = object()                     # 💡 唯一对象做"结束哨兵"，is 比较绝不误判

def push(item):
    """worker 线程 → 事件循环。**所有**入队都走这里（asyncio.Queue 非线程安全）。"""
    try:
        loop.call_soon_threadsafe(queue.put_nowait, item)
    except RuntimeError:                # 循环已关（服务退出中）：丢掉即可
        ...

def drive():
    """在 worker 线程里跑同步 stream；身份 ContextVar 就在本线程设/清。"""
    token = set_current_context(context)          # ★ 第 1 条：设在 worker 线程！
    try:
        for mode, event in self._agent.stream(
            payload, config=config, context=context, stream_mode=modes
        ):
            if cancel.is_set():                   # ★ 第 2 条：事件之间检查取消
                break                             # break 关闭底层生成器 = 真取消
            push((mode, event))
    except Exception as exc:
        push((_EXC, exc))
    finally:
        reset_current_context(token)
        push(sentinel)

driver = loop.run_in_executor(self._executor, drive)   # 丢进线程池
```

消费侧循环（`t : 321-340`）：

```python
while True:
    if request is not None and await request.is_disconnected():   # 客户端断了吗
        cancel.set(); flags["cancelled"] = True; break
    try:
        item = await asyncio.wait_for(queue.get(), timeout=_IDLE_SECONDS)   # 15s
    except asyncio.TimeoutError:
        yield KEEPALIVE, {}                        # 空闲→注释帧，防反代掐线
        continue
    if item is sentinel:
        break
    mode, event = item
    if mode == _EXC:
        raise event                                # worker 的异常在循环侧重抛
    for name, data in self._translate(mode, event, ...):
        yield name, data
```

💡 概念补课：
- **`asyncio.Queue`** 只能在事件循环线程用；工作线程往里放东西必须 `loop.call_soon_threadsafe(队列.put_nowait, 元素)`——把"放队列"这个动作调度回循环线程执行。
- **`threading.Event`** 是最简单的跨线程信号灯：worker 侧 `is_set()` 轮询，循环侧 `set()` 发停止信号。
- **keep-alive**：`slow_lookup` 连 sleep 5 轮 + 模型首 token 延迟，反代常见 60s idle timeout 会静默掐线（`events.py : 58-64`）。

下面这张图把“**两个线程靠一个队列对话**”这件事画清楚——左边是工作线程（跑同步的 agent.stream），右边是事件循环（FastAPI 待的地方），中间三样东西把它们连起来（队列 / 取消灯 / 哨兵）：

```mermaid
flowchart LR
    subgraph worker["🧵 工作线程（executor 里跑 drive）"]
        W1["set_current_context(ctx)<br/>★身份写入本线程 ContextVar"]
        W2["agent.stream(...) 逐步产出事件"]
        W3{"cancel.is_set()?"}
        W4["reset_current_context<br/>push(sentinel) 收尾"]
        W1 --> W2 --> W3
        W3 -- 是 --> W4
        W3 -- 否 --> W2
    end

    subgraph loop["⚡ 事件循环（iter_events 消费侧）"]
        L1["await queue.get()<br/>(wait_for 15s)"]
        L2{"item is sentinel?"}
        L3["_translate → yield 对外事件"]
        L4["request.is_disconnected()?"]
        L5["超时 → KEEPALIVE 注释帧"]
        L1 --> L2
        L2 -- 否 --> L3
        L2 -- 是 --> L6["break 结束"]
        L4 -- 断开 --> L7["cancel.set()"]
    end

    W2 -- "push(item)<br/>call_soon_threadsafe" --> Q[("asyncio.Queue")]
    Q --> L1
    L7 -. "threading.Event 信号灯" .-> W3

    classDef q fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    class Q q;
```

> [!note] 三个跨线道具（背下来就不怕线程 bug）
> - **`asyncio.Queue`（绿）**：worker 不能直接 `put_nowait`（非线程安全），必须用 `call_soon_threadsafe` 把“放队列”调度回事件循环线程执行。
> - **`threading.Event cancel`（虚线）**：循环侧 `set()` 发停止信号，worker 侧每个事件之间 `is_set()` 轮询→`break`（break 会关闭底层生成器 = 真取消）。
> - **`sentinel` 哨兵对象**：worker 收尾时 `push(sentinel)`，循环侧 `item is sentinel` 用身份比较，绝不会与正常数据误判。

### 收尾的 finally：不变量的守护者

```python
# service/runner.py : 367-389
finally:
    cancel.set()
    if not driver.done():
        try:
            await asyncio.wait_for(
                asyncio.shield(driver), timeout=self._cfg.cancel_grace_seconds
            )
        except asyncio.TimeoutError:
            logger.warning("[service] worker 未在 %ss 内退出…（可能有工具卡住）")
        except asyncio.CancelledError:
            logger.info("[service] 断连取消，worker 已收到停止信号…")   # 吞掉，让 worker 自行退出
```

💡 **`asyncio.shield`**：外层任务被取消（断连路径）时保护 inner await 不被顺手取消，至少留一次等到 worker 自己退出的机会。**为什么非等不可**：worker 可能还挂在 sqlite 事务里，闸门马上放给下一个请求 = 两个 run 同时压一条连接——实测抓到过的事故（`t : 12-14`）。

💡 还有一个易错过节：`final` 事件写在 try 内而不是 finally 后（`t : 353-355`）——客户端断开时消费方 aclose() 本生成器，`GeneratorExit` 从 yield 点抛出，之后再 yield 会触发 "async generator ignored GeneratorExit"。

### `_translate`：LangGraph 事件 → 对外事件

一条图事件进、0..n 个对外事件出（`t : 391-475`），按 stream_mode 分派：

| mode | 翻译成 | 细节 |
|---|---|---|
| `messages` | `token` | 只认 `chunk.type == "AIMessageChunk"`（`t : 406-408`：曾用 `hasattr(response_metadata)` 是"代理条件"，会把工具消息正文当助手回答推出去）；debug 时附 `ls_model_name` 证据 |
| `custom` | `tool_progress` | slow_lookup 的 writer 载荷 |
| `updates` | `tool_call` / `tool_result` / `interrupt` / `state_update` | **`__interrupt__` 不是异常**，是普通 update（`t : 432-434`）；tool_call 以 updates 里的完整 AIMessage 为准（messages 模式的 tool_call_chunks 是半截 JSON 片段，`t : 454-455`） |
| `values` | `state_update` | 仅 debug |

`_state_summary`（`t : 477-491`）在 final 前 `get_state()` 回读一次，把 `turn_count/next` 塞进 final——第 4 条：**装配层的问题（checkpointer 忘挂/thread_id 错）在 token 流里永远看不见**，回读状态是照妖镜。

## 7.6 `app.py` —— 路由与生命周期

### 为什么 agent 构建放后台线程

`t : 20-27`：torch import + embedding 加载几十秒起步，而 **uvicorn 是"lifespan startup 跑完才 bind 端口"**——同步构建期间端口根本没监听，/health 连 503 都发不出（实测 HF 重试卡了三分钟）。所以：

```python
# service/app.py : 119-152（lifespan 骨架）
@asynccontextmanager
async def lifespan(app: FastAPI):
    bootstrap()                            # 幂等引导（[[01 引导与环境准备（bootstrap）]]）
    for problem in cfg.validate():
        logger.warning("[service] 配置提醒：%s", problem)
    runner = AgentRunner(None, cfg)
    runner.start()                         # Semaphore 要绑运行中的事件循环，只能在这建
    if agent is not None:                  # 测试注入点：传了就跳过构建
        runner.bind(agent)
    else:
        threading.Thread(target=_build_in_background, args=(app, runner, builder),
                         name="agent-build", daemon=True).start()
    yield
    runner.close()
```

就绪门必须体现在**状态码**上（`t : 25-27`）：曾经"未就绪返回 200 + agent_ready=false"，编排系统把正在加载的实例判活、流量进来全吃错误。现在构建中/构建失败都回 503，且 detail 区分「还在建」与「建挂了」（`_not_ready_detail`，`t : 184-187`）。

### 路由清单

| 路由 | 函数 | 一句话 |
|---|---|---|
| `GET /health` | `health` (`t : 210-222`) | 就绪探针：`app.state.agent is None` → 503 |
| `GET /` | `index` (`t : 224-229`) | 返回 static/index.html 调试页 |
| `POST /run/stream` | `run_stream` (`t : 233-246`) | SSE 流式对话 |
| `POST /run` | `run` (`t : 248-276`) | 非流式：**失败必须 5xx**（曾因 200+空 content 把 API key 错误静默判成"成功"，evals 全绿骗人） |
| `POST /resume` | `resume` (`t : 278-292`) | HITL 决策回填 → `Command(resume=...)` |
| `GET /threads/{id}` | `thread_state` (`t : 296-320`) | 会话状态 + 待审批中断（"记忆落库了吗"验证入口） |
| `GET /threads/{id}/history` | `thread_history` (`t : 322-344`) | checkpoint 历史（摘要中间件观测窗口：message_count 突然变小=压缩发生） |
| `DELETE /threads/{id}` | `thread_delete` (`t : 346-362`) | 删短期记忆；checkpointer 不支持删除时**明确 501**（"说删了其实没删"是最难查的 bug） |

🦜 `get_state` / `get_state_history` / `delete_thread` 都是 LangGraph 编译图/ saver 的官方 API。

💡 所有路由处理函数都是**同步** `def`（不是 async）——FastAPI 自动把它们丢线程池执行；`/run/stream` 等 async 的则直接跑在事件循环。SSE 响应头三件套（`t : 69-75`）：`X-Accel-Buffering: no` 少了它 nginx 会把流缓冲到结束才吐——"流式失效"且极难定位。

CORS 配置（`t : 167-177`）刻意 `allow_credentials=False` + 精确 origin 列表：开 credentials + 通配 origin 时 Starlette 会**回显任意 Origin**，等于允许任意网页跨源调用。

## 7.7 `run_server.py` —— 入口的最后一块

```python
# run_server.py : 56-69（参数写回 env 的缘由）
cfg = replace(cfg, host=args.host or cfg.host, port=args.port or cfg.port, ...)
# 必须把覆盖写回环境变量：下面用 import 字符串 + factory=True，
# uvicorn（尤其 --reload）会在子进程里重新 create_app() 并从 env 读配置
os.environ["AGENT_SERVICE_HOST"] = cfg.host
os.environ["AGENT_SERVICE_PORT"] = str(cfg.port)
...
uvicorn.run("service:create_app", factory=True, host=cfg.host, port=cfg.port, ...)
```

💡 `dataclasses.replace(cfg, ...)`：frozen dataclass 的"改字段"方式——造一个新实例。
💡 **`"service:create_app"` 字符串 + `factory=True`**：uvicorn 需要能重新 import 的"可序列化目标"（--reload 子进程、多 worker 都靠它），传 app 对象实例就不行。副作用：子进程重读 env——CLI 参数不写回环境变量就会被静默丢掉（`t : 62-66` 实测过的坑）。
⚠️ 文件头 `t : 12-14`：永远不要加 `--workers`——理由同 7.1 的并发链条。

## 7.8 串起来：一次 /run/stream 的完整时序

```
① uvicorn 收到 POST → app.run_stream
② build_context:  token 比对(401?) → X-User-Id/X-Role → new_thread_id → UserContext
③ runner.stream_turn → iter_events:  run_started 帧 → 抢 Semaphore(排队60s?)
④ _pump: run_in_executor(drive)     [worker 线程开始跑 agent.stream]
   worker 内: set_current_context → (builder 图的每一步…)
   模型 token   ──messages mode──→ "token" 帧
   tool_calls   ──updates  mode──→ "tool_call" 帧
   search_docs  执行: ACLRetriever 从 ContextVar 拿 role（05 文档）→ "tool_result" 帧
   超 2000 token ──摘要中间件──→ （透明）
   调 slow_lookup ──HITL──→ "__interrupt__" update → "interrupt" 帧 → 流自然结束
⑤ 循环侧每 15s 无事件 → keep-alive 注释帧
⑥ final 帧（answer/tools_used/sources/turn_count）→ done 帧 → finally 放闸
⑦ 若中断：客户端 POST /resume + decisions → Command(resume=...) → 回到 ④
```

同一件事的 **UML 时序图**版本（能清楚看到 HITL 中断时“流自然结束 → 客户端回来 /resume”这条回路）：

```mermaid
sequenceDiagram
    autonumber
    participant C as 浏览器
    participant A as app.py
    participant R as runner.iter_events
    participant P as runner._pump
    participant W as 🧵 worker 线程
    participant G as agent 图

    C->>A: POST /run/stream
    A->>A: build_context (token比对→UserContext)
    A->>R: stream_turn(ctx)
    R-->>C: run_started 帧
    R->>R: 抢 Semaphore (排队超时60s?)
    R->>P: 进入 _pump
    P->>W: run_in_executor(drive)
    W->>W: set_current_context(ctx)
    W->>G: agent.stream(...)
    loop 每个图事件
        G-->>W: messages/updates/custom
        W-->>P: push(item) via call_soon_threadsafe
        P-->>R: 队列取出
        R-->>C: token / tool_call / tool_result 帧
    end
    Note over G,W: 超 2000 token → 摘要中间件（透明）
    alt 命中 HITL (slow_lookup)
        G-->>W: __interrupt__ update
        R-->>C: interrupt 帧，流自然结束
        C->>A: POST /resume + decisions
        A->>R: Command(resume=...) → 回到 stream
    end
    R-->>C: final 帧（answer/sources/turn_count）
    R-->>C: done 帧
    R->>R: finally 放闸（shield 等 worker 真停）
```

## 自测问题

1. 客户端中途关掉浏览器，从 `request.is_disconnected()` 到 worker 真正停下，代码走了哪几步？如果跳过"等 worker"会破坏什么不变量？
2. 为什么 `tool_call` 事件的 args 取自 updates 模式而不是 messages 模式？
3. 把 `agent.stream` 的 ContextVar set 挪到 FastAPI 依赖里，症状是什么？为什么不报错？
4. `/run`（非流式）失败为什么坚决返回 500 而不是 200+error 字段？历史上栽过什么跟头？
5. 部署时 `/health` 一直 503，detail 说"agent 构建失败（RuntimeError）"，按本系列的知识你会按什么顺序排查？

---
上一篇：[[06 结构化输出与 ReAct 模式]]｜回到：[[00 项目地图与阅读指南]]
