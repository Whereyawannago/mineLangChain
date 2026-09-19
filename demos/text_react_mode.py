"""ReAct 模式对比 demo —— 同一组问题在 tool-calling vs 文本式 ReAct 下各跑一遍。

目的：
    让「推理可见性 / 慢 / 贵 / 不能并行」这些 ReAct 副作用在数字上看得到。
    不评分，不存结果到 evals/（那是 evals/text_react_mode.py 的事，本 demo 只做体感对比）。

启动：
    uv run python demos/text_react_mode.py [--limit N]   # 默认跑前 4 条

观察：
    - 每轮打印：模式 / 步数 / 用时 / final answer 长度
    - 末尾打 ASCII 对比表（总步数 / 总用时 / 总答案字符数）
    - ReAct 模式的 messages 流会显示 ``★ [react] Thought: ...Action: ...`` 完整文本
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# 把项目根目录加到 sys.path，便于 demos/ 子目录 import 上层的 agent 包
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Windows 终端 UTF-8（与 long_conversation.py 一致）
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from agent import (  # noqa: E402
    ROLE_ADMIN,
    UserContext,
    bootstrap,
    build_agent,
    build_text_react_agent,
)
from agent.context import new_thread_id  # noqa: E402
from agent.context.identity import (  # noqa: E402
    reset_current_context,
    set_current_context,
)

#: 脚本化的问题清单 —— 覆盖"内置知识能答 / 需要 RAG / 涉及记忆"三种典型场景。
SCRIPT: list[str] = [
    "你好，我叫 Bob，是一名后端工程师。",                  # 记忆：保存偏好
    "请用一句话介绍你自己。",                            # 内置知识：直答
    "LangChain 1.x 的 create_agent 和 ReAct 的主要区别是什么？",  # 内置知识：直答（成本低）
    "LangChainNote/langChain.md 里讲了哪些关键内容？",        # RAG：需 search_docs
    "刚才我告诉你我叫什么？",                              # 记忆：跨轮读偏好
]

DEFAULT_LIMIT: int = 4   # 默认只跑前 4 条（"我叫什么"留给读完 RAG 那条再触发，更像真实对话）


def main() -> None:
    # argparse：可选限制条数（demo 跑全 5 条要 1~2 分钟，限制更友好）
    args = sys.argv[1:]
    limit = DEFAULT_LIMIT
    if "--limit" in args:
        i = args.index("--limit")
        if i + 1 < len(args):
            try:
                limit = int(args[i + 1])
            except ValueError:
                pass

    # 入口引导（与 long_conversation.py / main.py 一致）
    bootstrap()

    print("=" * 72)
    print("ReAct 模式对比 demo —— tool-calling vs 文本式 ReAct (Yao 2022)")
    print("=" * 72)
    print(f"  脚本问题数：{min(limit, len(SCRIPT))} / {len(SCRIPT)}")
    print(f"  模式 1: build_agent()            —— 默认 tool-calling，推理在模型内部")
    print(f"  模式 2: build_text_react_agent() —— 文本式 ReAct，每步 Thought/Action 显式")
    print()
    print("  ⚠  ReAct 模式每个问题会多花 1~2 次 LLM 调用（每步都要先想再做），")
    print("     整体慢、贵，但 messages 流里能看到完整推理链。")
    print()

    # 构造两个 agent
    tool_agent = build_agent()
    react_agent = build_text_react_agent()

    # 两个 agent 各用独立 thread（避免互相覆盖 checkpointer）
    tool_thread = new_thread_id("demo-react", "tool")
    react_thread = new_thread_id("demo-react", "react")
    tool_config = {"configurable": {"thread_id": tool_thread}}
    react_config = {"configurable": {"thread_id": react_thread}}
    # role=admin 让 RAG 看全库（不挡 ACL）；eval 场景外用户要白名单目录
    tool_ctx = UserContext(user_id="demo-react-tool", thread_id=tool_thread, role=ROLE_ADMIN)
    react_ctx = UserContext(user_id="demo-react-react", thread_id=react_thread, role=ROLE_ADMIN)

    # 累计指标
    rows: list[dict] = []  # 每条 {"q", "mode", "turns", "elapsed", "answer_len", "answer"}

    for idx, question in enumerate(SCRIPT[:limit], start=1):
        print(f"\n━━━ 问题 {idx:02d} ─── {question[:60]}{'…' if len(question) > 60 else ''}")

        # ── tool-calling 模式 ──
        ctx_token = set_current_context(tool_ctx)
        try:
            t0 = time.time()
            result = tool_agent.invoke(
                {"messages": [{"role": "user", "content": question}]},
                config=tool_config,
                context=tool_ctx,
            )
            dt = time.time() - t0
        finally:
            reset_current_context(ctx_token)
        msgs = result["messages"]
        answer = _extract_final_text(msgs)
        rows.append({
            "q": question, "mode": "tool", "turns": len(msgs),
            "elapsed": dt, "answer_len": len(answer), "answer": answer,
        })
        print(f"  [tool]  步数={len(msgs):>3}  用时={dt:>5.2f}s  答案={len(answer)}字  \"{answer[:50]}{'…' if len(answer) > 50 else ''}\"")

        # ── ReAct 模式 ──
        ctx_token = set_current_context(react_ctx)
        try:
            t0 = time.time()
            result = react_agent.invoke(
                {"messages": [{"role": "user", "content": question}]},
                config=react_config,
                context=react_ctx,
            )
            dt = time.time() - t0
        finally:
            reset_current_context(ctx_token)
        msgs = result["messages"]
        answer = _extract_final_text(msgs)
        # 统计 Thought/Action/Observation 出现次数（审计可见性指标）
        react_events = sum(1 for m in msgs if isinstance(m.content, str) and ("Thought:" in m.content or "Action:" in m.content))
        rows.append({
            "q": question, "mode": "react", "turns": len(msgs),
            "elapsed": dt, "answer_len": len(answer), "answer": answer,
        })
        print(f"  [react] 步数={len(msgs):>3}  用时={dt:>5.2f}s  答案={len(answer)}字  "
              f"Thought/Action 显式事件={react_events}")

    # ── 汇总表 ──
    print("\n" + "=" * 72)
    print("对比汇总")
    print("=" * 72)
    print(f"  {'问题':<30}  {'模式':<6}  {'步数':>4}  {'用时':>7}  {'答案':>5}")
    print("  " + "-" * 70)
    for r in rows:
        q_short = r["q"][:28] + "…" if len(r["q"]) > 30 else r["q"]
        print(f"  {q_short:<30}  {r['mode']:<6}  {r['turns']:>4}  {r['elapsed']:>6.2f}s  {r['answer_len']:>5}")

    # 模式维度聚合
    tool_rows = [r for r in rows if r["mode"] == "tool"]
    react_rows = [r for r in rows if r["mode"] == "react"]
    print("\n  模式聚合:")
    print(f"    tool-calling :  {sum(r['turns'] for r in tool_rows):>3} 步 / "
          f"{sum(r['elapsed'] for r in tool_rows):>5.2f}s / "
          f"{sum(r['answer_len'] for r in tool_rows):>4} 字符答案")
    print(f"    ReAct       :  {sum(r['turns'] for r in react_rows):>3} 步 / "
          f"{sum(r['elapsed'] for r in react_rows):>5.2f}s / "
          f"{sum(r['answer_len'] for r in react_rows):>4} 字符答案")

    if react_rows and tool_rows:
        turns_ratio = sum(r['turns'] for r in react_rows) / max(1, sum(r['turns'] for r in tool_rows))
        time_ratio = sum(r['elapsed'] for r in react_rows) / max(0.01, sum(r['elapsed'] for r in tool_rows))
        print(f"\n  相对开销: ReAct 步数 ≈ {turns_ratio:.1f}× tool-calling, "
              f"用时 ≈ {time_ratio:.1f}× tool-calling")
    print()


def _extract_final_text(messages: list) -> str:
    """从 messages 列表里抓最后一条 AI 的纯文本回答（去掉 Thought/Action 段）。"""
    # 反向找最后一条 AIMessage
    for m in reversed(messages):
        # AIMessage 在 tool-calling 模式可能没 tool_calls；在 ReAct 模式 content 里有 Thought/Action
        if getattr(m, "type", None) == "ai" or hasattr(m, "tool_calls"):
            content = m.content if isinstance(m.content, str) else str(m.content)
            # ReAct 模式下从 "Action: Finish[answer]" 里抽 answer
            import re
            m_finish = re.search(r"Action\s*:\s*Finish\[(.+?)\]\s*$", content, re.DOTALL)
            if m_finish:
                return m_finish.group(1).strip()
            # 普通 AIMessage：直接返回 content（tool-calling 模式没有 Thought/Action 段）
            if "Thought:" not in content and "Action:" not in content:
                return content.strip()
            # ReAct 模式但不是 Finish 收尾：取最后 Thought 之后的"摘要"——这里简化取全文
            return content.strip()
    return ""


if __name__ == "__main__":
    main()
