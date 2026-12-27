"""一次 run 的生命周期：把同步的 agent.stream() 驱动成异步事件流。

四件不显眼但做错就出事的事：

1. **ContextVar 设在哪个线程。** agent.stream() 是同步生成器，必须在 worker 线程跑；
   ACL 读的是 ContextVar（agent/context/identity.py）。所以 set/reset 都发生在 worker
   内 —— 放进 FastAPI 依赖里就设到事件循环线程去了，worker 取不到 → ACL fail-closed →
   search_docs 永远 0 命中且**不报错**。tests/test_service.py 有回归断言。

2. **串行化 + 真取消。** 同步 SqliteSaver 不能并发跑事务，用信号量限住。但「放闸」必须
   发生在「worker 真的停了」之后：客户端断开时 starlette 只会关掉 async generator，
   若 finally 里只 release 而不通知 worker，就会出现「槽已让出、旧 run 还在跑」——
   实测过两个 agent.stream 同时压在一条 sqlite 连接上（正是 max_concurrency=1 想避免的）。
   所以现在用 threading.Event 通知 worker 在事件之间 break，并 await 到有界宽限期为止。

3. **队列跨线程只能走 call_soon_threadsafe。** asyncio.Queue 不是线程安全的；
   连结束哨兵也必须走同一条路，否则等待中的 getter 可能永远不被唤醒
   （消费者 hang 死 + 闸门不释放 = 并发 1 时整个服务卡住）。

4. **run 结束回读一次 checkpoint。** 只看 token 流不能证明短期记忆真的落库了 ——
   装配层的问题在流里是看不见的（单元测试尤其照不到）。

事件在内部一律是 ``(name, dict)``，SSE 文本只在 stream_turn 里序列化一次；
run_once 复用同一套事件做聚合，不再回解析 SSE 文本。
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from langgraph.types import Command

from agent.context import UserContext, reset_current_context, set_current_context

from .config import ServiceConfig
from .events import (
    KEEPALIVE,
    clip,
    extract_text,
    extract_thinking,
    keepalive_frame,
    serialize_message,
    sse_frame,
)

if TYPE_CHECKING:
    from .monitor import SessionLogStore

logger = logging.getLogger(__name__)

#: 基础订阅模式。"values"（每节点全量快照）只在 debug_stream 时才订，
#: 否则每步都要序列化整个消息列表，白烧 CPU 和带宽。
#: "events"（底层图事件）太吵、体积大，任何情况下都不下发给浏览器。
_BASE_MODES = ("messages", "custom", "updates")

#: 空闲多久推一次 keep-alive 注释帧（要小于反代的 idle timeout）
_IDLE_SECONDS = 15.0

#: 内部标记：worker 抛异常时经队列回传给事件循环
_EXC = "__exc__"


def resume_command(decisions: list[dict[str, Any]]) -> Command:
    """构造 HITL 恢复指令。

    形状与 main.py 的 ``_prompt_for_hitl`` 返回值一致：``{"decisions": [{"type": ...}]}``，
    顺序与 interrupt 事件里的 action_requests 按位置配对。
    """
    return Command(resume={"decisions": decisions})


def public_error(exc: BaseException) -> dict[str, Any]:
    """异常 → 可外发的一行文本。

    堆栈与原始 message 只进服务端日志：里面可能带 sqlite 路径、账号/额度报错、
    内部主机名。客户端拿到 ``error_type`` 足够报障，不需要细节。
    """
    return {
        "detail": "本轮执行失败，详见服务端日志",
        "error_type": type(exc).__name__,
    }


class AgentRunner:
    """持有 agent（可能仍在后台构建，见 ``bind``）+ 并发闸门，按请求驱动 stream。"""

    def __init__(
        self,
        agent: Any,
        cfg: ServiceConfig,
        *,
        log_store: "SessionLogStore | None" = None,
    ) -> None:
        self._agent = agent
        self._cfg = cfg
        self._log_store = log_store
        # Semaphore 要绑运行中的事件循环、线程池要在关停时能回收，所以都在 lifespan 里建
        self._gate: asyncio.Semaphore | None = None
        self._executor: ThreadPoolExecutor | None = None

    @property
    def is_ready(self) -> bool:
        """agent 是否已构建完成。

        app.py 用它把「正在后台构建」翻译成 503 —— 闸门与线程池可以先建好，
        但没有 agent 时任何 run 都跑不了，不如直接告诉调用方「还没就绪」。
        """
        return self._agent is not None

    def bind(self, agent: Any) -> None:
        """后台构建完成时把 agent 挂上来（会在**非事件循环线程**里被调用）。

        单次属性赋值在 GIL 下是原子的，读到旧值（None）也只是多一次 503；
        调用方保证只 bind 一次。
        """
        self._agent = agent

    # ─────────────────────────── 生命周期 ───────────────────────────

    def start(self) -> None:
        """在 lifespan 内调用（此时事件循环已在跑）。"""
        if self._gate is None:
            self._gate = asyncio.Semaphore(self._cfg.max_concurrency)
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=max(1, self._cfg.max_concurrency), thread_name_prefix="agent-runner"
            )

    def close(self) -> None:
        """关停时不等 worker（cancel.set() 已让它们自行退出），避免卡住进程退出。"""
        executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    async def run_serialized(self, fn: Callable[[], Any]) -> Any:
        """经并发闸门与 worker 线程池串行执行一个同步操作（如读取/删除 sqlite checkpoint）。

        同步 SqliteSaver 全进程共用一条连接，GET/DELETE /threads/{id} 若绕过闸门直接在
        FastAPI 线程池里读写，会与正在跑的 /run/stream 撞事务锁。
        """
        loop = asyncio.get_running_loop()
        gate = self._gate
        acquired = False
        if gate is not None:
            await asyncio.wait_for(gate.acquire(), timeout=self._cfg.queue_timeout)
            acquired = True
        try:
            return await loop.run_in_executor(self._executor, fn)
        finally:
            if acquired and gate is not None:
                gate.release()

    # ─────────────────────────── 对外两种形态 ───────────────────────────

    async def stream_turn(
        self,
        *,
        context: UserContext,
        payload: Any,
        request: Any = None,
        debug_stream: bool = False,
        kind: str = "stream",
        user_input: str = "",
    ) -> AsyncIterator[str]:
        """SSE 帧序列（供 StreamingResponse 消费）。"""
        seq = 0
        async for name, data in self.iter_events(
            context=context,
            payload=payload,
            request=request,
            debug_stream=debug_stream,
            kind=kind,
            user_input=user_input,
        ):
            if name == KEEPALIVE:
                yield keepalive_frame()
                continue
            seq += 1
            yield sse_frame(name, data, seq=seq)

    async def run_once(
        self,
        *,
        context: UserContext,
        payload: Any,
        request: Any = None,
        kind: str = "run",
        user_input: str = "",
    ) -> dict[str, Any]:
        """非流式：把同一套结构化事件聚合成 dict（给脚本 / evals / 不想解析 SSE 的调用方）。"""
        answer: list[str] = []
        thinking: list[str] = []
        sources: list[str] = []
        tools_used: list[str] = []
        action_requests: list[dict[str, Any]] = []
        final: dict[str, Any] = {}
        error: dict[str, Any] | None = None
        thread_id = context.thread_id or ""
        run_id: str | None = None

        async for name, data in self.iter_events(
            context=context,
            payload=payload,
            request=request,
            kind=kind,
            user_input=user_input,
        ):
            if name == KEEPALIVE:
                continue
            if name == "run_started":
                thread_id = data.get("thread_id") or thread_id
                run_id = data.get("run_id")
            elif name == "token":
                answer.append(data.get("text") or "")
            elif name == "reasoning_content":
                thinking.append(data.get("text") or "")
            elif name == "tool_call":
                if data.get("name"):
                    tools_used.append(data["name"])
            elif name == "tool_result":
                sources.extend(data.get("sources") or [])
            elif name == "interrupt":
                action_requests.extend(data.get("action_requests") or [])
            elif name == "error":
                error = dict(data)
            elif name == "final":
                final = dict(data)

        full_answer = "".join(answer)
        full_thinking = "".join(thinking)
        return {
            "thread_id": thread_id,
            "run_id": run_id,
            # /run 是非流式 JSON 接口，调用方期待完整答案；优先取流式累加的未截断全文，
            # 仅在整轮未产出 token 帧时回退到 final.answer（它按 clip_chars 截断过）。
            "answer": full_answer or final.get("answer") or "",
            "thinking": full_thinking or final.get("reasoning") or "",
            "turn_count": final.get("turn_count"),
            "tools_used": final.get("tools_used") or tools_used,
            "sources": sources,
            "interrupted": bool(action_requests) or bool(final.get("interrupted")),
            "action_requests": action_requests,
            # 失败必须显式带出去：曾因这里没有 error 字段，/run 把异常吞成 200 空内容
            "error": error,
        }

    # ─────────────────────────── 核心事件泵 ───────────────────────────

    async def iter_events(
        self,
        *,
        context: UserContext,
        payload: Any,
        request: Any = None,
        debug_stream: bool = False,
        kind: str = "stream",
        user_input: str = "",
    ) -> AsyncIterator[tuple[str, Any]]:
        """产出 ``(事件名, dict)``。闸门、取消、监控记录、异常兜底都集中在这一个地方。"""
        run_id = uuid.uuid4().hex
        thread_id = context.thread_id or ""
        config = {"configurable": {"thread_id": thread_id}}
        modes = list(_BASE_MODES) + (["values"] if debug_stream else [])
        flags = {"cancelled": False}
        started_at = time.time()

        # 本轮监控上下文（低开销内存累加，结束时统一落盘，不拖慢 token 流）
        trace: dict[str, Any] = {
            "started_at": started_at,
            "first_token_ms": None,
            "answer": "",
            "reasoning": "",
            "tools_used": [],
            "sources": [],
            "action_requests": [],
            "next_nodes": [],
            "turn_count": None,
            "summarized": False,
            "error_type": None,
            "error_detail": None,
            "events": [{"ts_ms": 0, "event": "run_started", "summary": f"开始执行（{kind}）"}],
        }

        def record_event(ev_name: str, summary: str, detail: dict[str, Any] | None = None) -> None:
            item: dict[str, Any] = {
                "ts_ms": max(0, int((time.time() - started_at) * 1000)),
                "event": ev_name,
                "summary": summary,
            }
            if detail is not None:
                item["detail"] = detail
            trace["events"].append(item)

        if self._log_store is not None:
            self._log_store.start_run(
                run_id=run_id,
                thread_id=thread_id,
                user_id=context.user_id,
                role=context.role,
                kind=kind,
                user_input=user_input,
                started_at=started_at,
            )

        yield "run_started", {
            "run_id": run_id,
            "thread_id": thread_id,
            "user_id": context.user_id,
            "role": context.role,
            "modes": modes,
            "debug_stream": debug_stream,
        }

        gate = self._gate
        acquired = False
        finished_logged = False

        def finalize_log() -> None:
            nonlocal finished_logged
            if finished_logged or self._log_store is None:
                return
            finished_logged = True
            if trace["error_type"] and not flags["cancelled"]:
                status = "error"
            elif flags["cancelled"]:
                status = "cancelled"
            elif trace["action_requests"]:
                status = "interrupted"
            else:
                status = "completed"
            self._log_store.finish_run(
                run_id=run_id,
                status=status,
                started_at=started_at,
                first_token_ms=trace["first_token_ms"],
                answer_preview=trace["answer"],
                reasoning_preview=trace["reasoning"],
                tools_used=trace["tools_used"],
                sources=trace["sources"],
                action_requests=trace["action_requests"],
                next_nodes=trace["next_nodes"],
                turn_count=trace["turn_count"],
                summarized=trace["summarized"],
                error_type=trace["error_type"],
                error_detail=trace["error_detail"],
                events=trace["events"],
            )

        if gate is not None:
            try:
                await asyncio.wait_for(gate.acquire(), timeout=self._cfg.queue_timeout)
                acquired = True
            except asyncio.TimeoutError:
                logger.warning(
                    "[service] 排队超时 thread=%s（并发上限 %d）", thread_id, self._cfg.max_concurrency
                )
                detail_msg = f"服务繁忙：排队超过 {self._cfg.queue_timeout}s，请重试"
                trace["error_type"] = "QueueTimeout"
                trace["error_detail"] = detail_msg
                record_event("error", f"排队超时（>{self._cfg.queue_timeout}s）")
                finalize_log()
                yield "error", {
                    "detail": detail_msg,
                    "error_type": "QueueTimeout",
                }
                yield "done", {}
                return

        try:
            async for item in self._pump(
                payload=payload,
                config=config,
                context=context,
                run_id=run_id,
                thread_id=thread_id,
                modes=modes,
                request=request,
                debug_stream=debug_stream,
                flags=flags,
                trace=trace,
                record_event=record_event,
            ):
                yield item
        except Exception as exc:  # noqa: BLE001
            logger.exception("[service] run 失败 thread=%s run=%s", thread_id, run_id)
            pub = public_error(exc)
            trace["error_type"] = pub["error_type"]
            trace["error_detail"] = pub["detail"]
            record_event("error", f"执行异常：{pub['error_type']}")
            yield "error", pub
        finally:
            # 走到这里时 _pump 的 finally 已确认 worker 停下了，才轮到放闸
            if acquired and gate is not None:
                gate.release()
            if flags["cancelled"]:
                record_event("cancelled", "客户端断开连接，本轮已取消")
            finalize_log()

        if flags["cancelled"]:
            yield "error", {
                "detail": "客户端已断开，本次 run 已取消",
                "error_type": "ClientDisconnected",
            }
        yield "done", {}

    async def _pump(
        self,
        *,
        payload: Any,
        config: dict,
        context: UserContext,
        run_id: str,
        thread_id: str,
        modes: list[str],
        request: Any,
        debug_stream: bool,
        flags: dict[str, bool],
        trace: dict[str, Any],
        record_event: Callable[[str, str, dict[str, Any] | None], None],
    ) -> AsyncIterator[tuple[str, Any]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        cancel = threading.Event()
        sentinel = object()

        tokens: list[str] = []
        reasoning: list[str] = []
        tools_used: list[str] = []
        sources: list[str] = []
        action_requests: list[dict[str, Any]] = []

        def push(item: Any) -> None:
            """worker 线程 → 事件循环。**所有**入队都走这里（asyncio.Queue 非线程安全）。"""
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:  # 循环已关（服务正在退出）：丢掉即可，别再抛进 finally
                logger.debug("[service] 事件循环已关闭，丢弃事件 run=%s", run_id)

        def drive() -> None:
            """在 worker 线程里跑同步 stream；身份 ContextVar 就在本线程设/清。"""
            token = set_current_context(context)
            try:
                for mode, event in self._agent.stream(
                    payload, config=config, context=context, stream_mode=modes
                ):
                    if cancel.is_set():
                        # break 会关掉底层 LangGraph 生成器 —— 这才是真取消。
                        # 粒度是「事件之间」：正在 sleep 的工具那一步无法抢占，会跑完。
                        logger.info("[service] 已取消，停止产事件 run=%s thread=%s", run_id, thread_id)
                        break
                    push((mode, event))
            except Exception as exc:  # noqa: BLE001
                logger.exception("[service] stream 异常 run=%s thread=%s", run_id, thread_id)
                push((_EXC, exc))
            finally:
                reset_current_context(token)
                push(sentinel)

        driver = loop.run_in_executor(self._executor, drive)

        try:
            while True:
                if request is not None and await request.is_disconnected():
                    cancel.set()
                    flags["cancelled"] = True
                    break

                try:
                    item = await asyncio.wait_for(queue.get(), timeout=_IDLE_SECONDS)
                except asyncio.TimeoutError:
                    yield KEEPALIVE, {}
                    continue

                if item is sentinel:
                    break

                mode, event = item
                if mode == _EXC:
                    raise event

                for name, data in self._translate(
                    mode,
                    event,
                    debug_stream=debug_stream,
                    clip_chars=self._cfg.clip_chars,
                    tokens=tokens,
                    reasoning=reasoning,
                    tools_used=tools_used,
                    sources=sources,
                    action_requests=action_requests,
                    trace=trace,
                    record_event=record_event,
                ):
                    if name in ("token", "reasoning_content") and trace["first_token_ms"] is None:
                        ttft = max(0, int((time.time() - trace["started_at"]) * 1000))
                        trace["first_token_ms"] = ttft
                        record_event("first_token", f"首字输出（{ttft}ms）", None)
                    elif name == "tool_call":
                        record_event(
                            "tool_call",
                            f"调用工具 {data.get('name', '?')}",
                            {"name": data.get("name"), "args": data.get("args")},
                        )
                    elif name == "tool_progress":
                        p = data.get("data") if isinstance(data, dict) else data
                        record_event("tool_progress", f"工具进度：{p}", None)
                    elif name == "tool_result":
                        srcs = data.get("sources") or []
                        record_event(
                            "tool_result",
                            f"{data.get('name', 'tool')} 返回"
                            + (f"（引用 {len(srcs)} 条）" if srcs else ""),
                            {"name": data.get("name"), "count": data.get("count"), "sources": srcs},
                        )
                    elif name == "interrupt":
                        reqs = data.get("action_requests") or []
                        record_event(
                            "interrupt",
                            f"HITL 暂停等待审批（{len(reqs)} 条）",
                            {"action_requests": reqs},
                        )
                    yield name, data

            # 收尾事件必须写在 try 内：客户端断开时消费方会 aclose() 本生成器，
            # GeneratorExit 从上面的 yield 点抛出，若把 final 放在 finally 之后再 yield，
            # 就会触发 "async generator ignored GeneratorExit"。
            state_info = self._state_summary(thread_id)
            trace["answer"] = "".join(tokens)
            trace["reasoning"] = "".join(reasoning)
            trace["tools_used"] = list(tools_used)
            trace["sources"] = list(sources)
            trace["action_requests"] = list(action_requests)
            trace["turn_count"] = state_info.get("turn_count")
            trace["next_nodes"] = list(state_info.get("next") or [])
            record_event(
                "final",
                f"本轮收尾（累计消息 {state_info.get('turn_count') or 0} 条）",
                None,
            )

            yield "final", {
                "run_id": run_id,
                "thread_id": thread_id,
                "answer": clip("".join(tokens), self._cfg.clip_chars),
                "reasoning": clip("".join(reasoning), self._cfg.clip_chars),
                "tools_used": tools_used,
                "sources": sources,
                "interrupted": bool(action_requests),
                "action_requests": action_requests,
                "cancelled": flags["cancelled"],
                **state_info,
            }
        finally:
            # 无论正常结束 / 客户端断开 / 异常，都必须确认 worker 已退出，否则它可能还挂在
            # sqlite 事务里，而闸门马上就要放给下一个请求 —— 并发不变量就是这么破的。
            cancel.set()
            if not driver.done():
                try:
                    # shield：外层任务被取消（断连）时不要顺手取消这个 await，
                    # 让我们至少有机会等到 worker 自己退出
                    await asyncio.wait_for(
                        asyncio.shield(driver), timeout=self._cfg.cancel_grace_seconds
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        "[service] worker 未在 %ss 内退出 run=%s（可能有工具卡住）",
                        self._cfg.cancel_grace_seconds, run_id,
                    )
                except asyncio.CancelledError:
                    # 断连路径：外层 cancel scope 已取消，这里再等只会立刻抛。
                    # cancel.set() 已发出，worker 会在下一个事件处自行退出；
                    # 吞掉这个新的 CancelledError 不影响原有的取消继续传播。
                    logger.info("[service] 断连取消，worker 已收到停止信号 run=%s", run_id)
                except Exception:  # noqa: BLE001
                    logger.exception("[service] worker 线程异常退出 run=%s", run_id)
            # 若因断连提前退出（未走到上面的 final），也把已收集到的部分结果同步给 trace
            if not trace["answer"] and tokens:
                trace["answer"] = "".join(tokens)
            if not trace["reasoning"] and reasoning:
                trace["reasoning"] = "".join(reasoning)
            if not trace["tools_used"] and tools_used:
                trace["tools_used"] = list(tools_used)
            if not trace["sources"] and sources:
                trace["sources"] = list(sources)
            if not trace["action_requests"] and action_requests:
                trace["action_requests"] = list(action_requests)

    def _translate(
        self,
        mode: str,
        event: Any,
        *,
        debug_stream: bool,
        clip_chars: int,
        tokens: list[str],
        reasoning: list[str],
        tools_used: list[str],
        sources: list[str],
        action_requests: list[dict[str, Any]],
        trace: dict[str, Any] | None = None,
        record_event: Callable[[str, str, dict[str, Any] | None], None] | None = None,
    ) -> list[tuple[str, Any]]:
        """一条 LangGraph 事件 → 0..n 个对外事件。"""
        if mode == "messages":
            chunk, meta = event
            # 只认 AIMessageChunk：曾见过用 hasattr(chunk, "response_metadata") 当判据，
            # 那是个代理条件，换个消息类型就可能把工具消息的正文当成助手回答推给前端。
            if getattr(chunk, "type", None) != "AIMessageChunk":
                return []
            # 已实测：SummarizationMiddleware 在 before_model 钩子里调用摘要模型，
            # LangGraph 的 stream_mode="messages" 会把摘要模型的 chunk（node 名以
            # SummarizationMiddleware 开头）广播出来，必须过滤，否则内部摘要草稿会混进回答。
            if isinstance(meta, dict) and str(meta.get("langgraph_node") or "").startswith(
                "SummarizationMiddleware"
            ):
                return []
            out: list[tuple[str, Any]] = []
            # 思考增量先于正文下发：前端按到达顺序渲染，思考框会先于回答气泡出现。
            thinking_text = extract_thinking(chunk)
            if thinking_text:
                reasoning.append(thinking_text)
                out.append(("reasoning_content", {"text": thinking_text}))
            text = extract_text(getattr(chunk, "content", ""))
            if not text:
                return out
            tokens.append(text)
            data: dict[str, Any] = {"text": text}
            if debug_stream and isinstance(meta, dict):
                # 排查用：SummarizationMiddleware 的摘要模型调用是否也混进了 token 流，
                # 看这个字段就能判（摘要走 build_summary_llm，模型名与主模型不同）。
                # 这条目前**未验证**，所以只暴露证据、不擅自按模型名过滤（误杀更糟）。
                data["model"] = meta.get("ls_model_name")
                data["node"] = meta.get("langgraph_node")
            out.append(("token", data))
            return out

        if mode == "custom":
            # 目前只有 slow_lookup 用 get_stream_writer 推进度（agent/tools.py），
            # 载荷形如 {"event": "progress", "step": 1, "total": 5, "query": ...}
            data = event if isinstance(event, dict) else {"value": event}
            return [("tool_progress", {"data": data})]

        if mode == "updates" and isinstance(event, dict):
            out: list[tuple[str, Any]] = []
            for node, update in event.items():
                if node == "__interrupt__":
                    # LangGraph 不抛异常，而是把中断当 update 事件 yield 出来；
                    # stream 到此正常结束，等客户端 POST /resume 带 Command(resume=...)
                    for intr in update or ():
                        value = getattr(intr, "value", None)
                        if not isinstance(value, dict):
                            continue
                        requests = list(value.get("action_requests") or [])
                        action_requests.extend(requests)
                        out.append(("interrupt", {
                            "action_requests": requests,
                            "review_configs": value.get("review_configs"),
                        }))
                    continue

                if str(node).startswith("SummarizationMiddleware"):
                    # 记录摘要中间件真实触发（update 非空表示发生了压缩），供监控页可视化
                    if update and trace is not None:
                        trace["summarized"] = True
                        if record_event is not None:
                            record_event("summarization", "SummarizationMiddleware 压缩了历史消息", None)

                if debug_stream:
                    out.append((
                        "state_update", {"node": node, "keys": list((update or {}).keys())}
                    ))

                for msg in (update or {}).get("messages") or []:
                    data = serialize_message(msg, clip_chars=clip_chars)
                    # 工具调用以 updates 里的 AIMessage 为准：这里 args 是完整的，
                    # 而 messages 模式的 tool_call_chunks 是增量 JSON 片段（可能半截）
                    for call in data.get("tool_calls") or []:
                        if call.get("name") and call["name"] not in tools_used:
                            tools_used.append(call["name"])
                        out.append(("tool_call", call))
                    if data["role"] == "tool":
                        if data.get("sources"):
                            sources.extend(data["sources"])
                        out.append(("tool_result", {
                            "name": data.get("name"),
                            "sources": data.get("sources") or [],
                            "count": data.get("count"),
                            "text": data.get("text"),
                        }))
            return out

        if mode == "values" and debug_stream:
            msgs = (event or {}).get("messages", []) if isinstance(event, dict) else []
            return [("state_update", {"node": "values", "message_count": len(msgs)})]

        return []

    def _state_summary(self, thread_id: str) -> dict[str, Any]:
        """run 结束后回读 checkpoint —— 证明短期记忆真的落库了（装配层的照妖镜）。"""
        if not thread_id:
            return {"turn_count": None, "next": []}
        try:
            state = self._agent.get_state({"configurable": {"thread_id": thread_id}})
        except Exception:  # noqa: BLE001
            logger.warning("[service] get_state 失败 thread=%s", thread_id, exc_info=True)
            return {"turn_count": None, "next": []}
        values = getattr(state, "values", None)
        messages = values.get("messages") if isinstance(values, dict) else None
        return {
            "turn_count": len(messages) if messages is not None else None,
            "next": list(getattr(state, "next", None) or ()),
        }
