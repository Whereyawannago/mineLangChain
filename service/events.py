"""SSE 事件词汇表与序列化 —— 前端与本服务的唯一契约。

对外事件（名字用小写下划线，见 README 服务层一节）：

  run_started    {run_id, thread_id, user_id, role, modes, debug_stream}
  token          {text}                      LLM 逐 token（debug_stream 时附 model）
  reasoning_content {text}                   模型思考过程逐增量（与回答正文分开下发）；
                                               模型未开思考模式时此事件不会出现
  tool_call      {name, args}                模型发起工具调用（args 是增量片段，可能半截）
  tool_progress  {data}                      工具内 get_stream_writer() 推的 custom 事件
  tool_result    {name, sources, count, text} 工具返回；search_docs 会带 artifact.sources
  state_update   {node, ...}                 仅 debug_stream=true（节点增量 / 消息数）
  interrupt      {action_requests, review_configs}  HITL 暂停，等 POST /resume
  final          {answer, reasoning, tools_used, sources, interrupted, action_requests, cancelled,
                  turn_count, next, thread_id, run_id}
  error          {detail, error_type}        detail 是脱敏后的一行文本，堆栈只在服务端日志
  done           {}                          流的最后一条（正常 / 出错都会有）

设计约束：
  * 结构化事件 (name, dict) 在 runner 内部流转，**SSE 文本只在这里序列化一次**。
    曾因非流式端点把自己产出的 SSE 文本再解析回来，导致 error 帧被忽略、
    失败静默返回 200（见 tests/test_service.py 的回归断言）。
  * 正文一律 clip：search_docs 的 ToolMessage.content 是整块 XML 检索结果（几千字），
    逐条推给浏览器既慢又没意义 —— 引用清单走 sources，全量正文走 GET /threads/{id}。
"""
from __future__ import annotations

import json
from typing import Any

#: 内部哨兵，不是对外事件名（stream_turn 会把它翻成注释帧）
KEEPALIVE = "_keepalive"

#: 对外事件名清单（文档与测试都以此为准）
EVENT_TYPES: tuple[str, ...] = (
    "run_started",
    "token",
    "reasoning_content",
    "tool_call",
    "tool_progress",
    "tool_result",
    "state_update",
    "interrupt",
    "final",
    "error",
    "done",
)

_ROLE_BY_TYPE = {"human": "user", "ai": "assistant", "tool": "tool", "system": "system"}


def sse_frame(event: str, data: Any, *, seq: int | None = None) -> str:
    """一条 SSE 帧。seq 会写成 ``id:`` —— 断线重连时浏览器能带 Last-Event-ID 回来。"""
    lines = [f"event: {event}"]
    if seq is not None:
        lines.append(f"id: {seq}")
    lines.append("data: " + json.dumps(data, ensure_ascii=False, default=str))
    return "\n".join(lines) + "\n\n"


def keepalive_frame() -> str:
    """空闲时推注释帧。

    slow_lookup 会连 sleep 5 轮（agent/tools.py），加上模型首 token 延迟，
    反代常见的 60s idle timeout 会静默掐掉连接 —— 客户端只会看到「流断了」。
    """
    return ": keep-alive\n\n"


def extract_text(content: Any) -> str:
    """content 可能是 str，也可能是 list[dict] 多模态块。

    与 main.py 的 ``_extract_text`` 同源；两份实现对 content-block 的处理迟早静默分叉，
    后续应让 main.py 直接 re-export 这一份。
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def clip(text: str, limit: int) -> str:
    """按字符数截断，并把「截掉了多少」写在尾巴上（不然调用方以为拿到了全文）。"""
    if limit <= 0 or len(text) <= limit:
        return text
    return text[:limit] + f"…(+{len(text) - limit})"


def extract_thinking(msg: Any) -> str:
    """AIMessageChunk → 思考过程增量文本；没有则 ''。

    兼容三种实际存在过的形状（都是流式 chunk 上的增量，不是全量）：

    1. content 块 ``{"type": "thinking", "thinking": "…"}`` —— langchain-anthropic
       对 Anthropic thinking block 的原生表示（含流式 partial）；
    2. content 块 ``{"type": "reasoning", "reasoning": "…"}`` —— 部分社区适配层；
    3. ``additional_kwargs["reasoning_content"]`` —— ChatDeepSeek 及一堆 OpenAI
       兼容代理把思考文本放这里（字符串）。

    与 extract_text 同理：流式场景下每个 chunk 只带一小段，调用方自己累加。
    """
    parts: list[str] = []
    content = getattr(msg, "content", None)
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "thinking":
                text = block.get("thinking")
            elif btype == "reasoning":
                text = block.get("reasoning")
            else:
                continue
            if isinstance(text, str) and text:
                parts.append(text)
    extra = getattr(msg, "additional_kwargs", None)
    if isinstance(extra, dict):
        rc = extra.get("reasoning_content")
        if isinstance(rc, str) and rc:
            parts.append(rc)
    return "".join(parts)


def serialize_message(msg: Any, *, clip_chars: int = 2000) -> dict[str, Any]:
    """LangChain 消息 → JSON 友好的 dict（thread 状态查询与 tool_result 共用）。

    artifact 是 search_docs 的双通道产物（agent/rag/search_tool.py 的 build_artifact）：
    它不进模型上下文，但正是 UI 该显示的引用来源，也是 structured.py 里
    ``verify_rag_sources`` 的事实基线 —— 服务层把它丢掉，前端就无法做接地校验。
    """
    msg_type = getattr(msg, "type", None) or "unknown"
    out: dict[str, Any] = {
        "id": getattr(msg, "id", None),
        "role": _ROLE_BY_TYPE.get(msg_type, msg_type),
        "text": clip(extract_text(getattr(msg, "content", "")), clip_chars),
    }
    name = getattr(msg, "name", None)
    if name:
        out["name"] = name
    tool_calls = getattr(msg, "tool_calls", None) or []
    if tool_calls:
        out["tool_calls"] = [
            {"id": tc.get("id"), "name": tc.get("name"), "args": tc.get("args")}
            for tc in tool_calls
        ]
    artifact = getattr(msg, "artifact", None)
    if isinstance(artifact, dict) and "sources" in artifact:
        out["sources"] = list(artifact.get("sources") or [])
        out["count"] = artifact.get("count")
    return out
