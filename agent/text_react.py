"""经典文本式 ReAct (Yao et al. 2022) —— 审计 / 合规模式。

为什么自建一个 LangGraph ``StateGraph`` 而不是用 ``langchain_classic.AgentExecutor``：

  - 复用项目已有 LangGraph 基础设施
    （SqliteSaver / SqliteStore / UserContext / 5 种 stream_mode），
    不用为 ReAct 单独搭一套记忆/序列化/cancellation。
  - 走官方 ``ToolNode`` 而不是 ``AgentExecutor._perform_agent_action`` 的 ``tool.run()``：
    ``ToolNode._func`` 构造的 ``ToolRuntime`` 会注入 ``store`` / ``context`` / ``stream_writer``，
    所以 ``preference_tools``（依赖 ``ToolRuntime``）和 ``slow_lookup``（依赖
    ``get_stream_writer()``）都不用包装。
  - ``ToolNode`` 走 ``BaseTool._run`` 走 ``content_and_artifact`` 分支，
    ``search_docs`` 的 ``artifact.sources`` 仍带在 ``ToolMessage`` 上，
    ``verify_rag_sources()`` 在 ReAct 路径下继续可用。
  - 文本式解析是「明文 Thought」而不是「隐式 tool_call」—— 推理过程落在 ``AIMessage.content``，
    审计日志直接可见（terminal / SSE / checkpoint 都能看到）。

图形状：

    [START] → agent (LLM 调 + ReAct 文本解析) ──should_continue──→ tools (官方 ToolNode)
                                    │                                       │
                                    │ Action: Finish[...]                   │
                                    ↓                                       ↓
                                  [END]                                  [END]

中间件 / 中间件不挂：
  - ``ModelCallLimitMiddleware`` 是 ``langchain.agents.middleware``，只对 ``create_agent`` 生效。
    改用 LangGraph 内建的 ``RemainingSteps``（默认 25，本模块默认 15）。
  - ``HumanInTheLoopMiddleware`` 同原因；ReAct 路径 v1 不挂 HITL。
  - ``SummarizationMiddleware`` 不挂：审计场景下保留完整历史反而是 feature。

入口：
    from agent.text_react import build_text_react_agent
    agent = build_text_react_agent()         # 与 build_agent() 同样的 invoke / stream 接口
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass
from typing import Annotated, Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, render_text_description_and_args
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.managed import RemainingSteps
from langgraph.prebuilt import ToolNode
from typing_extensions import NotRequired

from .builder import _assemble_rag_tool, _get_checkpointer, _get_store
from .context import ROLE_USER, UserContext, preference_tools
from .llm import build_llm
from .prompts import REACT_FORMAT_INSTRUCTIONS
from .tools import demo_tools

logger = logging.getLogger(__name__)

# ────────────────────────────── 常量 ──────────────────────────────

#: ReAct 模式下允许的最大迭代步数（每步 = 一次 agent 节点 + 至多一次 tools 节点）。
#: 走 ``RemainingSteps`` 实现，``agent`` 节点入口处检查 < 1 就抛错终止。
#: 设为 15 与 ``ModelCallLimitMiddleware.thread_limit=15`` 保持一致语义。
MAX_REACT_STEPS: int = 15

#: ReAct 协议里的「我收尾」动作名。模型写 ``Action: Finish[answer]`` 时识别。
FINISH_ACTION_NAME: str = "Finish"

#: LLM 调用的 stop sequence——告诉模型在 ``\nObservation:`` 前停下，避免幻觉 observation。
#: 注意：我们这里 stop 是字面量，因为 LLM 是 chat 模式，SDK 会把它当 stop 序列处理。
_REACT_STOP_SEQUENCES: tuple[str, ...] = ("\nObservation:",)

#: 字符串化 chat history 的最大字符数（避免 prompt 过长）。
#: 截断时优先保留最近的内容（前缀丢弃）。
_CHAT_HISTORY_MAX_CHARS: int = 4000

# 注：H3（用户输入/工具返回/笔记里的 ``{`` ``}`` 炸 prompt.format）的正确修法是
# **只转义模板本身**——见 ``agent/prompts.py::REACT_FORMAT_INSTRUCTIONS`` 里 JSON 例子
# 用了 ``{{{{`` ``}}}}``（f-string + str.format 双重转义）。
#
# ``str.format`` **不会**再扫描 substituted value 里的花括号（已用 probe 验证），所以
# 对 ``partial_variables["tools"]`` 和 ``format(input=..., chat_history=..., agent_scratchpad=...)``
# 的运行时值都**不需要**转义。如果强行转义反而会让最终 prompt 里出现字面 ``{{`` ``}}``
# 干扰模型。

#: 解析 ``Action: name[args]`` 的正则（匹配从最后一个 Action: 起的整段文本，支持多行 Finish/JSON）：
#:   - name 必须是合法的 Python 标识符，且 ``[`` 与 name 同行（避免误吞 Yao 原版下一行的 Action Input）
#:   - args 可以跨行（``re.DOTALL``），贪婪匹配到最后一个 ``]``
_ACTION_LINE_RE = re.compile(
    r"\A\s*Action[ \t]*:[ \t]*(?P<name>[A-Za-z_][A-Za-z0-9_]*)[ \t]*\[(?P<args>.*)\]\s*\Z",
    re.DOTALL,
)

#: 定位每一处行首 ``Action:``，用于截取最后一次动作及其后续多行内容。
_ACTION_START_RE = re.compile(r"(?m)^[ \t]*Action[ \t]*:")

#: 解析 ``Thought: ...`` 的正则（找最后一段 Thought——模型可能写多段）。
_THOUGHT_RE = re.compile(
    r"Thought\s*:\s*(?P<thought>.+?)(?=\n(?:Action|Thought|Final Answer|$))",
    re.DOTALL,
)

# ────────────────────────────── 状态 ──────────────────────────────

#: ReAct 模式专用的 LangGraph 状态。
#:
#: - ``messages``：用 ``add_messages`` reducer 累积（AIMessage / HumanMessage / ToolMessage 混存）
#: - ``remaining_steps``：LangGraph 内建的剩余步数，从 init 时递减；< 1 时强制停止
class ReactState(MessagesState):
    remaining_steps: NotRequired[RemainingSteps]


# ────────────────────────────── 解析结果 ──────────────────────────────


@dataclass(frozen=True)
class ReActStep:
    """agent 节点从 LLM 输出里解析出的"下一步指令"。

    Attributes:
        is_finish: True 表示模型走 ``Action: Finish[...]`` 收尾；此时 ``final_answer`` 有效。
        thought: 解析出的 Thought 文本（审计可见）。失败时为原文。
        action_name: 工具名（``is_finish=False`` 时有效）。None 表示解析失败。
        action_input: 工具入参（解析自 ``[args]``；JSON 解析失败时为 ``None``）。
        final_answer: 收尾时的最终答案（``is_finish=True`` 时有效）。
        raw_text: 总是填 LLM 原始输出（无论解析成功与否），便于审计回溯。
    """

    is_finish: bool
    thought: str
    action_name: str | None
    action_input: dict[str, Any] | None
    final_answer: str | None
    raw_text: str


class ReActStepParseError(ValueError):
    """LLM 输出不符合 ``Action: name[args]`` / ``Action: Finish[answer]`` 协议时抛出。

    我们不宽容重试：审计场景下，"修复过的 Thought" 反而污染日志，宁可终止。
    """


def _parse_react_step(content: str) -> ReActStep:
    """从 LLM 的 content 里解析下一步动作。

    协议（Yao 2022）：

        Thought: <推理>
        Action: <name>[<args_json>]

    收尾时：

        Thought: 我现在知道最终答案了
        Action: Finish[<final_answer>]

    Args:
        content: AIMessage.content 文本

    Returns:
        ``ReActStep`` 不可变实例。

    Raises:
        ReActStepParseError: 解析失败（缺 Action 行 / JSON 不合法 / 名字不合法）。
    """
    raw = content or ""
    # 抓最后一段 Thought（模型可能写多段，但收尾时应只有一段）
    thoughts = _THOUGHT_RE.findall(raw)
    thought = thoughts[-1].strip() if thoughts else ""
    if not thought:
        # L2：审计链不完整——模型没写 Thought 就直接给 Action，日志里看不到推理过程。
        logger.warning("[text_react] 模型未写 Thought，审计链不完整（raw=%r）", raw[:200])

    # 找最后一个行首 ``Action:`` 及其后面的完整段落（支持多行 Finish[...] 与多行 JSON 入参）。
    # 旧实现用 splitlines() 只取单行，导致换行输出的 Finish[...] 或多行 JSON 必然匹配失败。
    action_matches = list(_ACTION_START_RE.finditer(raw))
    if not action_matches:
        raise ReActStepParseError(
            f"LLM output missing 'Action:' line. Got:\n---\n{raw}\n---"
        )

    action_tail = raw[action_matches[-1].start():]
    action_first_line = action_tail.splitlines()[0].strip()

    m = _ACTION_LINE_RE.search(action_tail)
    if m:
        name = m.group("name")
        raw_args = m.group("args").strip()
    else:
        # Fallback：Yao 2022 原版格式（Action: name 单独一行 + Action Input: json 下一行）。
        # 模型被原版训练过，会周期性退化到这种写法；不支持的话就会静默报
        # "does not match 'name[args]' pattern" 然后终止 run。见修复项 H2。
        m_legacy = re.search(
            r"Action\s*:\s*(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*\n"
            r"\s*Action\s+Input\s*:\s*(?P<args>.+?)"
            r"(?=\n\s*(?:Thought|Action|Observation)\s*:|$)",
            action_tail, re.DOTALL,
        )
        if not m_legacy:
            raise ReActStepParseError(
                f"Action line does not match 'name[args]' nor 'Action:/Action Input:' pattern: "
                f"{action_first_line!r}\nFull output:\n{raw}"
            )
        name = m_legacy.group("name")
        raw_args = m_legacy.group("args").strip()
        logger.info("[text_react] 用了 Yao 2022 fallback 解析（Action Input: 独立行）")

    if name == FINISH_ACTION_NAME:
        return ReActStep(
            is_finish=True,
            thought=thought,
            action_name=None,
            action_input=None,
            final_answer=raw_args,   # Finish 的"args"就是最终答案文本
            raw_text=raw,
        )

    # 普通工具：args 必须是合法 JSON object（空字符串视作 {} 以兼容无参数工具）。
    # 见修复项 M3：旧实现对 `Action: some_tool[]` 会报 JSONDecodeError，其实该视为 {}。
    if not raw_args:
        parsed_args: dict[str, Any] = {}
    else:
        try:
            loaded = json.loads(raw_args)
        except json.JSONDecodeError as e:
            raise ReActStepParseError(
                f"Tool action args are not valid JSON: {raw_args!r} ({e})"
            ) from e
        if not isinstance(loaded, dict):
            raise ReActStepParseError(
                f"Tool action args must be a JSON object, got {type(loaded).__name__}: {raw_args!r}"
            )
        parsed_args = loaded

    return ReActStep(
        is_finish=False,
        thought=thought,
        action_name=name,
        action_input=parsed_args,
        final_answer=None,
        raw_text=raw,
    )


# ────────────────────────────── Prompt 构造 ──────────────────────────────


def _build_react_prompt(tools: list[BaseTool]) -> PromptTemplate:
    """构造 ReAct 专用 PromptTemplate。

    ``tools`` / ``tool_names`` 用 ``.partial(...)`` 预填，避免每轮都重渲染工具描述。
    运行时三个变量由 ``_agent_node`` 在每轮填：
      - ``input``：本轮用户输入
      - ``chat_history``：从 checkpointer 恢复的字符串化历史
      - ``agent_scratchpad``：本轮已发生过的 ``Thought/Action/Observation`` 块

    工具描述走 ``render_text_description_and_args``（而不是只渲染 name+description），
    否则模型在文本 ReAct 模式下拿不到 args schema，会自己猜参数名（把 ``query``
    写成 ``q`` 或 ``question``），ToolNode 接到后 Pydantic 校验失败 → run 终止。见修复项 H4。
    """
    tools_text = render_text_description_and_args(tools)
    # 工具名清单 + 一个虚拟的 "Finish" 名字——告诉模型收尾时怎么写
    tool_names = ", ".join([t.name for t in tools] + [FINISH_ACTION_NAME])

    # 注：tools_text 里的 args schema 含裸花括号（``{'query': {...}}``），但作为 partial value
    # 会被 ``str.format`` 原样插入到输出，不会再被解析成占位符（probe 验证过）。
    # 所以这里**不需要**转义。见修复项 H3 的正确修法（转义在模板层，不在 substituted value 层）。

    template = (
        REACT_FORMAT_INSTRUCTIONS
        + "\n# 上一轮对话（来自 checkpointer；tool 消息不序列化进 ReAct 上下文）\n"
        "{chat_history}\n\n"
        "# 当前轮\nQuestion: {input}\n"
        "{agent_scratchpad}"
    )

    return PromptTemplate(
        input_variables=["input", "chat_history", "agent_scratchpad"],
        template=template,
        partial_variables={"tools": tools_text, "tool_names": tool_names},
    )


#: 抽取 ``Action: Finish[answer]`` 里 answer 段的正则（贪婪匹配到最后一个 ``]``）。
#: 用于把 ReAct AIMessage 的完整协议文本压缩成用户可见的最终答案，避免 chat_history 里
#: 泄漏 ``Thought:/Action:`` 段（否则下一轮模型会照抄协议格式，token 也翻倍）。
_FINISH_ANSWER_RE = re.compile(
    rf"Action\s*:\s*{FINISH_ACTION_NAME}\s*\[(?P<answer>.*)\]\s*$",
    re.DOTALL,
)


def _extract_react_final(content: str) -> str:
    """从 ReAct AIMessage.content 里抽 ``Action: Finish[answer]`` 的 answer 段。

    不是 Finish（比如中间步骤的 AIMessage、tool-calling 模式的自然语言答复）
    → 原样返回（去首尾空白）。这样同一个函数对两种模式都安全，可以无条件用在
    ``_stringify_chat_history`` 里。
    """
    m = _FINISH_ANSWER_RE.search(content or "")
    return m.group("answer").strip() if m else (content or "").strip()


def _stringify_chat_history(messages: list[BaseMessage]) -> str:
    """把过去的 messages 列表字符串化为 ReAct 期望的 ``Human: ...\nAI: ...`` 形式。

    重要：tool 消息**不**进 chat_history——它们已经在本轮的 ``agent_scratchpad`` 里
    （以 ``Observation:`` 行出现）。这点与 langchain_classic 的 ``format_log_to_str``
    行为一致：scratchpad 是一轮的滚动上下文，chat_history 是多轮累积。

    AIMessage 走 ``_extract_react_final``：ReAct 模式抽 Finish[answer] 的 answer 段，
    tool-calling 模式原样返回——避免下一轮 prompt 里出现完整协议文本。

    Args:
        messages: ``state["messages"]`` 里"上一轮"的部分（即本轮 ``input`` 之前的）。

    Returns:
        字符串，截断到 ``_CHAT_HISTORY_MAX_CHARS`` 字符。
    """
    parts: list[str] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            content = m.content if isinstance(m.content, str) else str(m.content)
            parts.append(f"Human: {content.strip()}")
        elif isinstance(m, AIMessage):
            content = m.content if isinstance(m.content, str) else str(m.content)
            # ReAct 模式：content 是 "Thought:...\nAction: Finish[answer]"，只把 answer 段进历史。
            # tool-calling 模式：content 就是自然语言，_extract_react_final 会原样返回。
            parts.append(f"AI: {_extract_react_final(content)}")
        # ToolMessage 跳过（已经在 scratchpad 里）
    full = "\n".join(parts)
    if len(full) > _CHAT_HISTORY_MAX_CHARS:
        # 截断时保留尾部（最近的内容更相关）
        full = "...（已截断）\n" + full[-_CHAT_HISTORY_MAX_CHARS:]
    return full or "(no prior conversation)"


def _build_agent_scratchpad(messages: list[BaseMessage]) -> str:
    """从本轮的 messages 构建 ``Thought/Action/Observation`` 块。

    输入：本轮已经有的人类提问 + 上一对 ``AIMessage(带 tool_calls)`` / ``ToolMessage``。
    我们要"还原"成 ReAct 的协议文本：

        Thought: <从 AIMessage 的 thought 段>
        Action: <tool_name>[<args_json>]
        Observation: <tool result text>
        Thought: <下一轮的 thought>  ← 末尾不闭合，让 LLM 续写
    """
    parts: list[str] = []
    # 入参已经是"本轮除 H 之外"的消息（C3 修复后由 _agent_node 保证），
    # 但保留过滤以兼容直接调用此函数的场景（如测试）。
    rest = [m for m in messages if not isinstance(m, HumanMessage)]
    for m in rest:
        if isinstance(m, AIMessage):
            content = m.content if isinstance(m.content, str) else ""
            # M6 简化：单层 re.search 判定 Finish，不再先检查字符串包含再正则。
            if re.search(rf"Action\s*:\s*{FINISH_ACTION_NAME}\s*\[", content):
                break  # Finish 收尾，不再放进 scratchpad
            if content.strip():
                parts.append(content.rstrip())
        elif isinstance(m, ToolMessage):
            # 取 ToolMessage.content 作为 Observation
            content = m.content if isinstance(m.content, str) else str(m.content)
            parts.append(f"Observation: {content.strip()}")
    return "\n".join(parts)


# ────────────────────────────── 节点 ──────────────────────────────


def _agent_node(
    state: ReactState,
    config: RunnableConfig,
    *,
    prompt: PromptTemplate,
    llm,
    tool_name_set: set[str],
) -> dict[str, Any]:
    """``agent`` 节点：渲染 prompt → 调 LLM → 解析 → 写回 messages。

    返回 ``{"messages": [AIMessage(...)]}``，由 ``add_messages`` reducer 累积进 state。
    解析失败时直接抛 ``ReActStepParseError``，让 LangGraph 终止本次 run（errors 走 SSE）。

    实现为**同步**节点（不用 async）：LangGraph 在事件循环线程里调同步节点时自动用
    executor 包一层，行为等价。token-level streaming 需要改 astream（后续可加）。
    """
    # M7：config 当前未使用，但保留签名以兼容 LangGraph 节点协议。
    # 未来可用 config.get("configurable", {}).get("thread_id") 打审计日志。
    _ = config

    # step 1: 划分"本轮 vs 历史"—— 关键是 scratchpad 只处理**本轮**（最后一条 HumanMessage 之后），
    # 否则多轮场景下上一轮的 AIMessage 会同时出现在 chat_history 和 scratchpad 里（重复渲染，
    # 模型会误以为本轮已经调过工具，直接跳到 Finish）。见修复项 C3。
    messages = state.get("messages") or []
    if not messages:
        raise ValueError("agent 节点拿到空 messages——invoke 时必须传 messages")

    # 从后往前找最后一条 HumanMessage：它是"本轮起点"
    last_human_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            last_human_idx = i
            break

    if last_human_idx >= 0:
        user_input_text = messages[last_human_idx].content
        if not isinstance(user_input_text, str):
            user_input_text = str(user_input_text)
        history = messages[:last_human_idx]          # 严格"本轮之前"
        this_turn = messages[last_human_idx + 1:]    # 严格"本轮之内"（不含 H 本身）
    else:
        # 兼容：从 checkpoint 恢复但最后是 Tool/AI（HITL resume 等未来场景）
        logger.warning("[text_react] 找不到 HumanMessage，本轮 question 为空")
        user_input_text = ""
        history = messages
        this_turn = []

    # step 1.5: 步数守卫 —— 数本轮已产生的 AIMessage 条数（每次 agent 节点运行追加 1 条），
    # 与 MAX_REACT_STEPS 直接比较。为什么不用 LangGraph managed RemainingSteps：
    #   RemainingSteps = recursion_limit - super_step，到达 0 时 LangGraph **不会**再调节点，
    #   而是直接抛 GraphRecursionError；所以 `< 1` 的守卫永远触发不了。
    #   计数方案是确定性的、可单测的，且与文档承诺的 MAX_REACT_STEPS=15 语义严格一致。
    # 见修复项 C1。
    steps_this_turn = sum(1 for m in this_turn if isinstance(m, AIMessage))
    if steps_this_turn >= MAX_REACT_STEPS:
        raise ReActStepParseError(
            f"ReAct 步数超过上限 {MAX_REACT_STEPS}，强制终止（本轮已跑 {steps_this_turn} 步仍未 Finish）。"
        )

    # step 2: 渲染 prompt
    # 注：runtime substituted value 里的 ``{`` ``}`` **不需要**转义——str.format 不会再扫描
    # 被替换进来的字符串（probe 验证过）。真正需要转义的是模板本身，已在 REACT_FORMAT_INSTRUCTIONS
    # 里用 ``{{{{`` ``}}}}`` 双重转义处理。见修复项 H3 的正确修法。
    chat_history = _stringify_chat_history(history)
    scratchpad = _build_agent_scratchpad(this_turn)   # ← 关键：传 this_turn 不是 messages
    prompt_text = prompt.format(
        input=user_input_text,
        chat_history=chat_history,
        agent_scratchpad=scratchpad,
    )

    # step 3: 调 LLM
    # stop=_REACT_STOP_SEQUENCES 是**必须的**：Yao 2022 训练数据里模型接完 Action 后下一行
    # 就是 Observation，不 stop 的话模型会自己幻觉工具结果然后接着 Finish，解析器只找最后
    # 一个 Action，会直接吃到基于幻觉的 Finish，跳过真实工具调用。见修复项 C2。
    ai_msg = llm.invoke(prompt_text, stop=list(_REACT_STOP_SEQUENCES))
    # 兼容：LLM 可能返回 str（text completion）或 AIMessage（chat completion）
    if isinstance(ai_msg, str):
        ai_msg = AIMessage(content=ai_msg)
    elif not isinstance(ai_msg, AIMessage):
        ai_msg = AIMessage(content=str(getattr(ai_msg, "content", ai_msg)))

    raw_text = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)

    # L9 短路：某些 chat 模型即便在文本 ReAct prompt 下仍会走 structured tool_calls。
    # 这时直接透传，不做文本解析——两条路径互斥，避免冲突。
    if getattr(ai_msg, "tool_calls", None):
        logger.info("[text_react] LLM 直接返回 tool_calls，跳过文本解析")
        for tc in ai_msg.tool_calls:
            tc_name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
            if tc_name not in tool_name_set and tc_name != FINISH_ACTION_NAME:
                raise ReActStepParseError(
                    f"LLM called unknown tool {tc_name!r}; available: {sorted(tool_name_set)}"
                )
        return {"messages": [ai_msg]}

    # step 4: 解析（原文本 ReAct 路径）
    try:
        step = _parse_react_step(raw_text)
    except ReActStepParseError as e:
        logger.warning("[text_react] parse failed: %s", e)
        raise  # 让 LangGraph 终止（runner.py 会把它转成 error 事件）

    # step 5: 改写 AIMessage——保留原 content（审计）但补 tool_calls（让 ToolNode 识别）
    if step.is_finish:
        # M1：Finish 时打标签，下游（SSE / demos）可直接读 additional_kwargs 而不用正则。
        return {"messages": [AIMessage(
            content=raw_text,
            id=ai_msg.id,
            additional_kwargs={
                "react_finish": True,
                "react_final_answer": step.final_answer or "",
            },
        )]}

    # 普通 action：构造 tool_calls 列表
    # M2：assert 改 raise——生产代码不应依赖 assert（-O 模式下会被跳过）。
    if step.action_name is None or step.action_input is None:
        raise RuntimeError(
            f"非 Finish 步骤必须有 action_name/action_input，got step={step}"
        )
    if step.action_name not in tool_name_set:
        # 模型写了一个不存在的工具名——是幻觉。终止并暴露给 caller。
        raise ReActStepParseError(
            f"LLM called unknown tool {step.action_name!r}; "
            f"available: {sorted(tool_name_set)}"
        )

    tool_call_id = f"call_{uuid.uuid4().hex[:12]}"
    parsed_msg = AIMessage(
        content=raw_text,                      # 保留 Thought/Action 文本（审计）
        tool_calls=[
            {
                "id": tool_call_id,
                "name": step.action_name,
                "args": step.action_input,
            }
        ],
        id=ai_msg.id,
    )
    return {"messages": [parsed_msg]}


def _should_continue(state: ReactState) -> str:
    """条件边：看最后一条 message 决定下一步。

    - 最后一条是 AIMessage 且带 ``tool_calls`` → 路由到 ``tools``
    - 否则（含 Finish / 解析失败导致没 tool_calls）→ END
    """
    messages = state.get("messages") or []
    if not messages:
        return END
    last = messages[-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END


# ────────────────────────────── Public Factory ──────────────────────────────


def build_text_react_agent() -> CompiledStateGraph:
    """构造 ReAct 模式的 LangGraph compiled graph。

    与 ``build_agent()`` 共享：
      - LLM（``build_llm()``）
      - checkpointer（``_get_checkpointer()``，默认 SqliteSaver）
      - store（``_get_store()``，默认 SqliteStore）
      - 工具集（preference_tools + search_docs + slow_lookup）
      - ACLRetriever（通过 ``_assemble_rag_tool()``）

    与 ``build_agent()`` 差异：
      - 走 ``StateGraph`` + 文本解析（不是 tool-calling 中间件）
      - 中间件：只挂 ``RemainingSteps``（LangGraph 内建），不挂 ModelCallLimit /
        HumanInTheLoop / Summarization（这三件是 ``create_agent`` 专用）
      - HITL 不挂（v1）：模型经解析后"硬调"工具；后续可加 ``interrupt_before=["tools"]``

    调用方式与 ``build_agent()`` 一致：

        agent = build_text_react_agent()
        result = agent.invoke(
            {"messages": [{"role": "user", "content": "..."}]},
            config={"configurable": {"thread_id": "..."}},
            context=UserContext(user_id="alice", role=ROLE_USER),
        )
    """
    # 1. 工具：preference + RAG search_docs + slow_lookup（与 build_agent 完全一致）
    rag_tool = _assemble_rag_tool()
    tools: list[BaseTool] = list(preference_tools) + demo_tools + [rag_tool]
    tool_name_set = {t.name for t in tools}

    # 2. LLM
    llm = build_llm()

    # 3. Prompt
    prompt = _build_react_prompt(tools)

    # 4. 构造图（context_schema 在 StateGraph 构造时传入，不是 compile 时）
    workflow = StateGraph(ReactState, context_schema=UserContext)

    # agent 节点：用闭包把 prompt / llm / tool_name_set 绑进去
    def agent_node(state: ReactState, config: RunnableConfig) -> dict[str, Any]:
        return _agent_node(
            state, config, prompt=prompt, llm=llm, tool_name_set=tool_name_set,
        )

    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools))

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        _should_continue,
        {"tools": "tools", END: END},
    )
    workflow.add_edge("tools", "agent")

    # 5. 编译：checkpointer / store（context_schema 已在 StateGraph 构造时传入；
    #    remaining_steps 由 LangGraph 在 state_schema 检测到 RemainingSteps 字段时自动注入 manager）
    graph = workflow.compile(
        checkpointer=_get_checkpointer(),
        store=_get_store(),
    )
    # recursion_limit 作为**兜底**（万一 AIMessage 计数守卫失效）：留 MAX_REACT_STEPS * 2 + 5
    # 的余量，让 ReAct 守卫先触发；每步 agent 消耗 1 super-step，tools 消耗 1，所以 2× 是
    # 每 ReAct 步的实际消耗。+5 是安全垫。
    # 见修复项 C1：真正的步数上限由 _agent_node 里的 AIMessage 计数守卫负责，recursion_limit
    # 只是最后一道防线（避免 LangGraph 默认 25 与 MAX_REACT_STEPS=15 不一致）。
    return graph.with_config(recursion_limit=MAX_REACT_STEPS * 2 + 5)


__all__ = [
    "MAX_REACT_STEPS",
    "FINISH_ACTION_NAME",
    "ReactState",
    "ReActStep",
    "ReActStepParseError",
    "_parse_react_step",
    "_build_react_prompt",
    "_stringify_chat_history",
    "_build_agent_scratchpad",
    "_extract_react_final",
    "build_text_react_agent",
]
