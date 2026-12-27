"""多轮对话入口

五种 stream_mode 同时启用，把 LangChain 内部的数据流实时打到终端：

    1) "messages" —— LLM 逐 token 输出（打字机效果）
    2) "custom"   —— 工具内部用 get_stream_writer() 推送的任意数据
    3) "updates"  —— 每个节点执行完后 state 的增量（diff）
    4) "values"   —— 每个节点执行完后 state 的完整快照
    5) "events"   —— 底层图事件（start / end / token / on_tool_start ...）

启动方式：uv run python main.py
调试模式：uv run python main.py --debug   （额外打印 updates / values / events）
HITL 模式：HumanInTheLoopMiddleware 会在 slow_lookup 调用前暂停并询问用户

记忆持久化：默认写 data/memory/（checkpoints.sqlite + store.sqlite），进程重启不丢。用同一
--user/--session 启动即可恢复这段对话；AGENT_MEMORY_BACKEND=memory 可退回内存态。

⚠️ 入口脚本必须先调 ``bootstrap()``：``agent`` 包 import 时不再偷偷 load_dotenv / 改环境
   （见 agent/bootstrap.py），所以 .env 里的 ANTHROPIC_API_KEY 靠这一句才进得去。
"""

import argparse
import json
import logging
import sys

# Windows 终端默认 GBK，改成 UTF-8 才能正常打印 emoji / 中文
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from langgraph.types import Command

from agent import MAX_CONTEXT_TOKENS, UserContext, bootstrap, build_agent, build_text_react_agent, new_thread_id
from agent.context import (
    DEFAULT_USER_ID,
    ROLE_ADMIN,
    ROLE_USER,
    VALID_ROLES,
    reset_current_context,
    set_current_context,
)

logger = logging.getLogger(__name__)

_ALL_MODES = ("messages", "custom", "updates", "values", "events")


def _extract_text(chunk_content) -> str:
    """从 AIMessageChunk.content 里抽出可打印文本。

    content 可能是 str（已组装好的文本）或 list[dict]（多模态块流）。
    """
    if isinstance(chunk_content, str):
        return chunk_content
    if isinstance(chunk_content, list):
        parts: list[str] = []
        for block in chunk_content:
            if isinstance(block, dict):
                if block.get("type") == "text" and "text" in block:
                    parts.append(block["text"])
                elif "text" in block:
                    parts.append(block["text"])
        return "".join(parts)
    return ""


def _format_update(name: str, payload) -> str:
    """把 update 事件格式化成一行可读文本。"""
    if payload is None:
        return f"  ↳ [{name}] (no payload)"
    if not isinstance(payload, dict):
        return f"  ↳ [{name}] {type(payload).__name__}"
    msgs = payload.get("messages") or []
    if msgs:
        last = msgs[-1]
        last_type = type(last).__name__
        content_preview = _extract_text(getattr(last, "content", ""))
        tool_calls = getattr(last, "tool_calls", []) or []
        if tool_calls:
            tool_names = ",".join(tc.get("name", "?") for tc in tool_calls)
            return f"  ↳ [{name}] {last_type} → tool_call({tool_names})"
        if content_preview:
            preview = content_preview[:60].replace("\n", " ")
            return f"  ↳ [{name}] {last_type}: {preview}{'…' if len(content_preview) > 60 else ''}"
        return f"  ↳ [{name}] {last_type}"
    return f"  ↳ [{name}] {list(payload.keys())}"


def _prompt_for_hitl(action_requests: list[dict]) -> dict | None:
    """HITL 中断时打印待确认的工具调用，让用户决定 approve/edit/reject。

    返回 LangGraph 的 resume payload —— None 表示用户拒绝整个交互。
    """
    print("\n" + "─" * 60)
    print("⚠️  工具调用需要你的确认（Human-in-the-Loop）：")
    print("─" * 60)

    decisions: list[dict] = []
    for i, req in enumerate(action_requests, 1):
        tool_name = req.get("name", "?")
        tool_args = req.get("args", {})
        desc = req.get("description", "")
        print(f"\n[{i}] 工具名: {tool_name}")
        if desc:
            print(f"    描述:   {desc}")
        print(f"    参数:   {json.dumps(tool_args, ensure_ascii=False, indent=8)}")
        while True:
            choice = input("    决策 → (a)pprove / (e)dit / (r)eject: ").strip().lower()
            if choice in ("a", "approve", "是", "y"):
                decisions.append({"type": "approve"})
                print("    ✓ 已批准")
                break
            if choice in ("r", "reject", "否", "n"):
                decisions.append({"type": "reject"})
                print("    ✗ 已拒绝")
                break
            if choice in ("e", "edit", "改"):
                edited_args_str = input(
                    f"    请输入新的参数（JSON 格式，例: {json.dumps(tool_args, ensure_ascii=False)}）: "
                ).strip()
                try:
                    edited_args = json.loads(edited_args_str)
                    if not isinstance(edited_args, dict):
                        print("    ✗ 参数必须是 JSON object（如 {\"query\": \"...\"}），请重新选择决策")
                        continue
                    # LangChain 1.x HumanInTheLoopMiddleware 要求 edit 决策携带
                    # edited_action={"name": ..., "args": ...}，直接传 args 会抛 KeyError。
                    decisions.append({
                        "type": "edit",
                        "edited_action": {"name": tool_name, "args": edited_args},
                    })
                    print("    ✓ 已编辑并批准")
                    break
                except json.JSONDecodeError:
                    print("    ✗ JSON 解析失败，请重新选择决策")

    print("─" * 60)
    return {"decisions": decisions}


def _drain_stream(
    agent, payload, config: dict, *, show_updates: bool, context=None,
    agent_type: str = "tool-calling",
) -> list:
    """执行一次 agent.stream，分发五种 mode 事件，返回所有 (mode, event) 列表。

    不抛 GraphInterrupt —— LangGraph 在 stream 模式下把中断作为
    `__interrupt__` update 事件 yield 出来，stream 自身会正常结束。

    Args:
        agent_type: ``"tool-calling"`` 用 ``<<<`` 前缀；``"react"`` 用 ``★ [react]``
            前缀（让审计日志一眼能区分两种模式）。

    context: UserContext（身份）；会被 preference 工具经 ToolRuntime 读取。
    """
    in_token_run = False
    chunks: list[tuple[str, object]] = []
    msg_prefix = "★ [react] " if agent_type == "react" else "<<< "

    for mode, event in agent.stream(
        payload, config=config, context=context, stream_mode=list(_ALL_MODES)
    ):
        chunks.append((mode, event))

        # ───── messages: LLM 逐 token ─────
        if mode == "messages":
            chunk, meta = event
            # 过滤 SummarizationMiddleware 内部的摘要模型输出，避免压缩草稿混进终端回答
            if isinstance(meta, dict) and str(meta.get("langgraph_node") or "").startswith("SummarizationMiddleware"):
                continue
            text = _extract_text(chunk.content)
            if text:
                if not in_token_run:
                    sys.stdout.write("\n" + msg_prefix)
                    in_token_run = True
                sys.stdout.write(text)
                sys.stdout.flush()

        # ───── custom: 工具内 get_stream_writer() ─────
        elif mode == "custom":
            if in_token_run:
                sys.stdout.write("\n")
                in_token_run = False
            sys.stdout.write(f"  ⚙ [custom] {event}\n")
            sys.stdout.flush()

        # ───── updates: 每节点 state 增量（含 __interrupt__） ─────
        elif mode == "updates":
            if not show_updates:
                continue
            if in_token_run:
                sys.stdout.write("\n")
                in_token_run = False
            if isinstance(event, dict):
                for name, p in event.items():
                    sys.stdout.write(_format_update(name, p) + "\n")
            sys.stdout.flush()

        # ───── values: 每节点 state 完整快照 ─────
        elif mode == "values":
            if not show_updates:
                continue
            if in_token_run:
                sys.stdout.write("\n")
                in_token_run = False
            msgs = (event or {}).get("messages", []) if isinstance(event, dict) else []
            sys.stdout.write(f"  ◇ [values] 当前消息数：{len(msgs)}\n")
            sys.stdout.flush()

        # ───── events: 底层图事件 ─────
        elif mode == "events":
            if not show_updates:
                continue
            if in_token_run:
                sys.stdout.write("\n")
                in_token_run = False
            if hasattr(event, "name"):
                name = event.name
            elif isinstance(event, dict):
                name = event.get("name", "?")
            else:
                name = "?"
            sys.stdout.write(f"  ◆ [events] {name}\n")
            sys.stdout.flush()

    if in_token_run:
        sys.stdout.write("\n")

    return chunks


def _detect_interrupt(chunks: list[tuple[str, object]]) -> list[dict]:
    """从 stream chunks 中提取 HITL 中断产生的 action_requests。

    LangGraph 在 updates stream 里 yield 一个 `__interrupt__` 键，
    它的值是 (Interrupt, ...) 元组，每个 Interrupt.value 是：
        {"action_requests": [...], "review_configs": [...]}
    """
    action_requests: list[dict] = []
    for mode, event in chunks:
        if mode != "updates":
            continue
        if not isinstance(event, dict) or "__interrupt__" not in event:
            continue
        interrupts_tuple = event["__interrupt__"]
        if not interrupts_tuple:
            continue
        for intr in interrupts_tuple:
            v = getattr(intr, "value", None)
            if isinstance(v, dict) and "action_requests" in v:
                action_requests.extend(v["action_requests"])
    return action_requests


def stream_turn(agent, user_input: str, config: dict, *, show_updates: bool, context=None,
               agent_type: str = "tool-calling") -> None:
    """调用一次 agent.stream，分发五种 stream_mode 事件，并处理 HITL 中断。

    流式调用 LangGraph 时，HumanInTheLoopMiddleware 触发的中断会被框架
    作为 `__interrupt__` update 事件 yield 出来 —— 我们用 _detect_interrupt
    检测到后，提示用户决策，再用 Command(resume=...) 恢复 stream。

    ``agent_type="react"`` 时走 ReAct 模式（v1 不挂 HITL，interrupt 不会触发）。
    """
    payload = {"messages": [{"role": "user", "content": user_input}]}

    # 第一次 stream
    chunks = _drain_stream(agent, payload, config, show_updates=show_updates,
                           context=context, agent_type=agent_type)

    # 检查是否触发 HITL 中断
    action_requests = _detect_interrupt(chunks)
    if not action_requests:
        return

    # 提示用户做决策
    resume_value = _prompt_for_hitl(action_requests)
    if resume_value is None:
        return

    # 用 Command(resume=...) 恢复 stream
    sys.stdout.write("\n>>> 已恢复 stream（resume={...})\n")
    chunks2 = _drain_stream(
        agent,
        Command(resume=resume_value),
        config,
        show_updates=show_updates,
        context=context,
    )

    # 二次中断（理论上罕见）：提示但不无限循环
    if _detect_interrupt(chunks2):
        print("\n  ✗ 恢复后又触发 HITL 中断，请手动检查。\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="LangChain 流式对话演示")
    parser.add_argument("--debug", action="store_true", help="额外打印每步 state 增量")
    parser.add_argument("--user", default=None, help="用户 ID（默认 local-dev）")
    parser.add_argument("--session", default=None,
                        help="会话 ID（缺省随机）。同一 user+session 复用同一段短期记忆")
    parser.add_argument("--role", default=None, choices=list(VALID_ROLES),
                        help="角色：admin 见所有 RAG 数据；user 仅白名单目录（见 identity.py）")
    parser.add_argument("--log-level", default=None,
                        help="日志级别（DEBUG/INFO/WARNING/ERROR），缺省读 AGENT_LOG_LEVEL")
    parser.add_argument("--react", action="store_true",
                        help="使用经典文本式 ReAct (Yao 2022) 模式：每步 Thought/Action 显式输出，"
                             "适合审计/合规场景。慢、贵，但推理过程可见。")
    args = parser.parse_args()

    # 入口引导：.env → HF 缓存 → 日志。必须早于 build_agent()（它要读 ANTHROPIC_API_KEY）。
    bootstrap(log_level=args.log_level or ("DEBUG" if args.debug else None))

    # agent 选择：--react 走文本式 ReAct（审计模式），否则默认 tool-calling
    if args.react:
        agent = build_text_react_agent()
        agent_type = "react"
    else:
        agent = build_agent()
        agent_type = "tool-calling"

    # 身份：user_id 决定长期记忆命名空间；thread_id=<user>:<session> 决定短期记忆；
    # role 决定 RAG 检索时的可见文档集合。
    user_id = args.user or DEFAULT_USER_ID
    thread_id = new_thread_id(user_id, args.session)
    context = UserContext(user_id=user_id, thread_id=thread_id,
                          role=args.role or ROLE_USER)
    config = {"configurable": {"thread_id": thread_id}}

    # ContextVar 是请求维度的：设一次，retriever/工具每次 invoke 自动读。
    # 必须配 try/finally reset —— CLI 单用户场景不 reset 看不出问题，但这个模式一旦被
    # 复制到服务端（每请求 set），不 reset 就是 ContextVar 泄漏 + 身份串台。
    ctx_token = set_current_context(context)
    try:
        _repl(agent, config, context, show_updates=args.debug, agent_type=agent_type)
    finally:
        reset_current_context(ctx_token)


def _repl(agent, config: dict, context: UserContext, *, show_updates: bool,
          agent_type: str = "tool-calling") -> None:
    """交互式对话循环（从 main() 拆出来，好让 ContextVar 的 set/reset 能用 try/finally 包住）。"""
    print(f"=== 用户：{context.user_id} | 角色：{context.role} | 会话 ID：{context.thread_id} ===")
    if agent_type == "react":
        print("=== 模式：经典文本式 ReAct (Yao 2022) — 审计 / 合规模式 ===")
        print("  - 推理链显式：每步 Thought/Action/Observation 都打到终端")
        print("  - 不挂 HITL / Summarization 中间件（v1 限制）")
        print("  - 步数上限：MAX_REACT_STEPS=15（langgraph.managed.RemainingSteps）")
    else:
        print("=== 短期/长期记忆 + RAG + 内置中间件三件套 + 五种 stream_mode ===")
        print("  中间件已启用:")
        print("    1) ModelCallLimitMiddleware  — run_limit=10, thread_limit=100")
        print("    2) HumanInTheLoopMiddleware  — slow_lookup 调用前询问")
        print(f"    3) SummarizationMiddleware   — 超 {MAX_CONTEXT_TOKENS} token 自动摘要老消息")
    scope = "全集（admin）" if context.role == ROLE_ADMIN else "user 白名单目录"
    print(f"  RAG 可见范围：{scope}")
    print("  数据流（stream_mode）:")
    print('    1) "messages" —— LLM 逐 token 输出')
    print('    2) "custom"   —— 工具内 get_stream_writer 推送')
    print('    3) "updates"  —— 每步 state 增量（--debug 开启时打印）')
    print('    4) "values"   —— 每步 state 完整快照（--debug 开启时打印）')
    print('    5) "events"   —— 底层图事件（--debug 开启时打印）')
    print()
    print("试试：")
    print('  - 跟我说 "你好"  （看 token 流）')
    if agent_type != "react":
        print('  - 跟我说 "请用 slow_lookup 查一下北京天气"  （看 custom 流 + HITL 弹窗）')
    else:
        print('  - 跟我说 "LangChain 1.x create_agent 跟 ReAct 有什么区别"  （看 Thought/Action/Observation）')
    print('  - 用 --debug 启动，看每步 state 变化')
    print("  - 输入 quit / exit / 退出 结束")
    print()

    while True:
        try:
            user_input = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if user_input.lower() in {"quit", "exit", "退出"}:
            print("再见！")
            break
        if not user_input:
            continue

        try:
            stream_turn(agent, user_input, config, show_updates=show_updates,
                        context=context, agent_type=agent_type)
        except Exception as e:
            # 堆栈进日志（可接 ELK / CloudWatch），终端只给用户一行可读提示
            logger.exception("[main] 本轮对话失败")
            print(f"\n  ✗ 出错了：{e}\n")


if __name__ == "__main__":
    main()