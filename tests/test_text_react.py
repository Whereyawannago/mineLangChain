"""text_react 模式单元测试。

覆盖：
  - 解析器：Action / Finish / Malformed / 未知工具名
  - scratchpad 序列化
  - chat_history 字符串化（含截断）
  - PromptTemplate 渲染（工具 / tool_names 预填）
  - build_text_react_agent 返回 CompiledStateGraph
  - ReAct 端到端循环（mock LLM + 假 search_docs）：3 轮 → Final Answer
  - 剩余步数上限（RemainingSteps 触发时 raise）
  - search_docs 的 artifact 在 ToolNode 路径下仍可被 verify_rag_sources 读

策略：
  - 全部 mock 掉网络 / Chroma / bge（patch _assemble_rag_tool、build_llm）
  - 离线可跑，CI 不需要下 93MB 模型
"""

from __future__ import annotations

import json
import re
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph.state import CompiledStateGraph

from agent.context import ROLE_USER, UserContext
from agent.text_react import (
    FINISH_ACTION_NAME,
    MAX_REACT_STEPS,
    ReActStepParseError,
    _build_agent_scratchpad,
    _build_react_prompt,
    _extract_react_final,
    _parse_react_step,
    _stringify_chat_history,
    build_text_react_agent,
)


# ────────────────────────────── 解析器 ──────────────────────────────


def test_parse_action_with_single_tool() -> None:
    """标准 Action 行 → 解析为单条 tool_call。"""
    content = (
        "Thought: 用户问天气，我应该查本地知识库。\n"
        "Action: search_docs[{\"q\": \"北京天气\"}]"
    )
    step = _parse_react_step(content)
    assert step.is_finish is False
    assert step.action_name == "search_docs"
    assert step.action_input == {"q": "北京天气"}
    assert step.final_answer is None
    assert "用户问天气" in step.thought


def test_parse_finish_extracts_answer() -> None:
    """``Action: Finish[answer]`` → is_finish=True, final_answer 提取。"""
    content = (
        "Thought: 我现在知道最终答案了。\n"
        "Action: Finish[北京今天晴，气温 15-22°C]"
    )
    step = _parse_react_step(content)
    assert step.is_finish is True
    assert step.action_name is None
    assert step.action_input is None
    assert step.final_answer is not None
    assert "北京今天晴" in step.final_answer
    assert "我现在知道" in step.thought


def test_parse_malformed_no_action_raises() -> None:
    """没有 Action 行 → ReActStepParseError。"""
    with pytest.raises(ReActStepParseError, match="missing 'Action:'"):
        _parse_react_step("Thought: 我不知道该做什么。")


def test_parse_malformed_bad_json_raises() -> None:
    """Action 行有但 args 不是合法 JSON → ReActStepParseError。"""
    content = 'Thought: x\nAction: search_docs[{not valid json}]'
    with pytest.raises(ReActStepParseError, match="not valid JSON"):
        _parse_react_step(content)


def test_parse_malformed_args_not_object_raises() -> None:
    """args 是合法 JSON 但不是 object（dict） → ReActStepParseError。"""
    content = 'Thought: x\nAction: search_docs["just a string"]'
    with pytest.raises(ReActStepParseError, match="must be a JSON object"):
        _parse_react_step(content)


def test_parse_unknown_action_name_returns_step() -> None:
    """解析器本身不校验名字是否在 tool 集合里 —— 那由 agent 节点负责。"""
    # 这里只测解析器，agent_node 的未知名校验在另一个测试里
    content = 'Thought: x\nAction: nonexitent_tool[{"a": 1}]'
    step = _parse_react_step(content)
    assert step.action_name == "nonexitent_tool"


def test_parse_thought_picks_last_segment() -> None:
    """多段 Thought 时取最后一段（多次思考后的最终想法）。"""
    content = (
        "Thought: 第一次想\n"
        "Action: foo[{}]\n"
        "Observation: bar\n"
        "Thought: 第二次想\n"
        "Action: Finish[done]"
    )
    step = _parse_react_step(content)
    assert step.is_finish is True
    assert "第二次想" in step.thought
    assert "第一次想" not in step.thought


# ────────────────────────────── scratchpad / chat_history ──────────────────────────────


def test_stringify_chat_history_human_and_ai() -> None:
    msgs = [
        HumanMessage(content="我叫 Alice"),
        AIMessage(content="你好 Alice"),
        HumanMessage(content="我叫什么？"),
    ]
    out = _stringify_chat_history(msgs)
    assert "Human: 我叫 Alice" in out
    assert "AI: 你好 Alice" in out
    assert "Human: 我叫什么？" in out


def test_stringify_chat_history_skips_tool_messages() -> None:
    """ToolMessage 不进 chat_history（它们在 scratchpad 里）。"""
    msgs = [
        HumanMessage(content="hi"),
        AIMessage(content="thought\nAction: x[{}]"),
        ToolMessage(content="tool-result", tool_call_id="c1"),
        HumanMessage(content="next"),
    ]
    out = _stringify_chat_history(msgs)
    assert "tool-result" not in out
    assert "next" in out


def test_stringify_chat_history_truncates_long_history() -> None:
    """超长历史按 _CHAT_HISTORY_MAX_CHARS 截断（保留尾部）。"""
    big = "x" * 6000
    msgs = [HumanMessage(content=big)]
    out = _stringify_chat_history(msgs)
    assert len(out) < len(big) + 100
    assert "已截断" in out  # 提示用户有截断


def test_build_agent_scratchpad_emits_thought_action_observation() -> None:
    """scratchpad 把 ``AIMessage(带 tool_calls) + ToolMessage`` 序列化为 ReAct 块。"""
    msgs = [
        HumanMessage(content="hi"),
        AIMessage(
            content="Thought: 我想搜\nAction: search_docs[{\"q\": \"x\"}]",
            tool_calls=[{"id": "c1", "name": "search_docs", "args": {"q": "x"}}],
        ),
        ToolMessage(content="found 3 docs", tool_call_id="c1"),
    ]
    out = _build_agent_scratchpad(msgs)
    assert "Thought: 我想搜" in out
    assert "Observation: found 3 docs" in out


# ────────────────────────────── Prompt 构造 ──────────────────────────────


def _fake_tool(name: str = "search_docs", desc: str = "search local docs") -> object:
    """构造一个指定名字的假工具。``@tool`` 不接受 ``name=`` 参数，所以用 ``tool(name, ...)`` 形式。"""
    @tool(name, description=desc)
    def t(query: str) -> str:
        """fake tool"""
        return "fake result"

    return t


def test_build_react_prompt_renders_with_partials() -> None:
    """tools / tool_names 通过 .partial 预填，运行时只填 input/chat_history/agent_scratchpad。"""
    tools = [_fake_tool("search_docs"), _fake_tool("save_user_preference")]
    prompt = _build_react_prompt(tools)
    # partial: 模板里 {tools} / {tool_names} 已填好
    assert "search_docs" in prompt.template
    assert "{input}" in prompt.template
    assert "{chat_history}" in prompt.template
    assert "{agent_scratchpad}" in prompt.template
    # 渲染时不传 partial 变量
    rendered = prompt.format(
        input="q", chat_history="(no prior)", agent_scratchpad="",
    )
    # 工具描述 + 工具名清单 + Finish 都应出现
    assert "search_docs" in rendered
    assert "save_user_preference" in rendered
    assert FINISH_ACTION_NAME in rendered
    assert "Question: q" in rendered


# ────────────────────────────── build_text_react_agent ──────────────────────────────


def _fake_rag_tool_factory():
    """一个不依赖 Chroma/embedding 的假 search_docs 工具。"""
    @tool("search_docs", response_format="content_and_artifact")
    def fake_search_docs(query: str) -> tuple[str, dict]:
        """fake search that returns canned content + artifact sources."""
        return (
            f"<retrieved_documents count=\"1\"><document index=\"1\" "
            f"source=\"fake/path.md\">content-for-{query}</document></retrieved_documents>",
            {"schema_version": 1, "count": 1, "sources": ["fake/path.md"], "documents": []},
        )

    return fake_search_docs


def test_build_text_react_agent_returns_compiled_graph() -> None:
    """build_text_react_agent() 返回 CompiledStateGraph，含 agent / tools 节点。"""
    fake_rag = _fake_rag_tool_factory()

    with (
        patch("agent.text_react._assemble_rag_tool", return_value=fake_rag),
        patch("agent.text_react.build_llm", return_value=_FakeLLM()),
    ):
        agent = build_text_react_agent()
    assert isinstance(agent, CompiledStateGraph)
    nodes = list(agent.get_graph().nodes.keys())
    assert "agent" in nodes
    assert "tools" in nodes
    assert "__start__" in nodes


# ────────────────────────────── 端到端循环（mock LLM） ──────────────────────────────


class _FakeLLM:
    """最小可用的 chat model：返回预设的 ReAct 文本（按调用顺序循环）。

    LangGraph 的 ainvoke 期待 coroutine；这里我们让它返回字符串，
    让 _agent_node 把它 wrap 成 AIMessage。模型要有 ``ainvoke`` 异步接口。
    """

    def __init__(self, responses: list[str] | None = None) -> None:
        self.responses = responses or []
        self.calls: list[str] = []

    def _next(self, prompt: str) -> str:
        self.calls.append(prompt)
        if self.calls:
            idx = len(self.calls) - 1
            if idx < len(self.responses):
                return self.responses[idx]
        # 默认 fallback
        return self.responses[-1] if self.responses else "Action: Finish[no more responses]"

    async def ainvoke(self, prompt: str, **kwargs) -> AIMessage:
        return AIMessage(content=self._next(prompt))

    def invoke(self, prompt: str, **kwargs) -> AIMessage:
        return AIMessage(content=self._next(prompt))


def test_loop_terminates_after_finish() -> None:
    """端到端：模型两轮工具 + 一次 Finish，graph 应在 Finish 后走 END。"""
    fake_rag = _fake_rag_tool_factory()
    responses = [
        # 第一轮：调 search_docs
        'Thought: 让我查一下\nAction: search_docs[{"query": "x"}]',
        # 第二轮：再调一次
        'Thought: 再查另一个\nAction: search_docs[{"query": "y"}]',
        # 第三轮：收尾
        'Thought: 够了\nAction: Finish[已完成]',
    ]
    llm = _FakeLLM(responses=responses)

    with (
        patch("agent.text_react._assemble_rag_tool", return_value=fake_rag),
        patch("agent.text_react.build_llm", return_value=llm),
    ):
        agent = build_text_react_agent()
        result = agent.invoke(
            {"messages": [HumanMessage(content="hi")]},
            config={"configurable": {"thread_id": "test-1"}},
            context=UserContext(user_id="alice", role=ROLE_USER),
        )

    msgs = result["messages"]
    # 期望：Human, AIMessage(search_docs), ToolMessage, AIMessage(search_docs), ToolMessage, AIMessage(Finish)
    # 实际：每次 agent 节点产出 1 条 AIMessage，tools 节点产出 1 条 ToolMessage
    # 最后一轮 Finish 没有 tool_call，不再走 tools
    assert any(isinstance(m, ToolMessage) for m in msgs)
    # 最后一条是收尾的 AIMessage（content 含 "Finish"）
    last = msgs[-1]
    assert isinstance(last, AIMessage)
    assert "Finish" in last.content
    # 验证 LLM 被调了 3 次
    assert len(llm.calls) == 3


def test_loop_respects_remaining_steps() -> None:
    """C1 回归（取代旧的"只断言常量"的假测试）：永不 Finish 的 LLM 必须在
    MAX_REACT_STEPS 内被 ReActStepParseError 拦下，而不是拖到 LangGraph 默认
    recursion_limit=25 才抛 GraphRecursionError。

    旧版本只在常量层断言 MAX_REACT_STEPS == 15，**根本没测行为**——
    _agent_node 里的 remaining_steps 守卫未接线时，该测试也照样绿。
    """
    assert isinstance(MAX_REACT_STEPS, int) and MAX_REACT_STEPS > 0

    # 造一个"永远调工具、永不 Finish"的 FakeLLM：_FakeLLM._next 耗尽 responses 后会
    # 一直返回最后一条，所以我们只给一条"调工具"的响应就行。
    llm = _FakeLLM(responses=['Thought: 再查一次\nAction: search_docs[{"query": "x"}]'])

    with (
        patch("agent.text_react._assemble_rag_tool", return_value=_fake_rag_tool_factory()),
        patch("agent.text_react.build_llm", return_value=llm),
    ):
        agent = build_text_react_agent()
        with pytest.raises(ReActStepParseError, match="步数超过上限"):
            agent.invoke(
                {"messages": [HumanMessage(content="hi")]},
                config={"configurable": {"thread_id": "test-max-steps"}},
                context=UserContext(user_id="alice", role=ROLE_USER),
            )

    # LLM 调用次数不能失控：MAX_REACT_STEPS + 2 的余量足够（防拖到 recursion_limit=30）。
    # 不接线时这里会是 ~25（LangGraph 默认 recursion_limit），接线后 <=17。
    assert len(llm.calls) <= MAX_REACT_STEPS + 2, (
        f"LLM 被调了 {len(llm.calls)} 次，超过 MAX_REACT_STEPS+2={MAX_REACT_STEPS + 2}；"
        f"说明 RemainingSteps 守卫没生效。"
    )


def test_search_docs_artifact_preserved_in_toolnode_path() -> None:
    """``content_and_artifact`` 工具经 ToolNode 走完后，artifact 仍挂在 ToolMessage 上。

    这是 verify_rag_sources 在 ReAct 路径下仍能工作的根本条件。
    """
    fake_rag = _fake_rag_tool_factory()
    responses = [
        'Thought: 查\nAction: search_docs[{"query": "x"}]',
        'Thought: ok\nAction: Finish[done]',
    ]
    llm = _FakeLLM(responses=responses)

    with (
        patch("agent.text_react._assemble_rag_tool", return_value=fake_rag),
        patch("agent.text_react.build_llm", return_value=llm),
    ):
        agent = build_text_react_agent()
        result = agent.invoke(
            {"messages": [HumanMessage(content="hi")]},
            config={"configurable": {"thread_id": "test-2"}},
            context=UserContext(user_id="alice", role=ROLE_USER),
        )

    # 找 search_docs 返回的 ToolMessage，验证 artifact 完整
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert tool_messages, "应该有 ToolMessage"
    tm = tool_messages[0]
    assert tm.artifact is not None
    assert "sources" in tm.artifact
    assert "fake/path.md" in tm.artifact["sources"]

    # 进一步：调 verify_rag_sources 验证它能跑通（虽然 ReAct 没结构化输出，函数本身应 no-op）
    from agent import verify_rag_sources
    # ReAct 模式下 result 没有 structured_response 键；verify_rag_sources 应直接返回 (None, [])
    verified, fabricated = verify_rag_sources(result)
    assert verified is None
    assert fabricated == []


# ───────────────────────── P0 回归（C1/C2/C3/C4） ─────────────────────────


def test_llm_receives_stop_sequences() -> None:
    """C2 回归：LLM.invoke 必须收到 stop=['\\nObservation:']，防止模型幻觉 Observation。

    Yao 2022 训练数据里模型接完 ``Action: name[args]`` 后下一行就是 ``Observation:``；
    不 stop 的话模型会自己编工具结果然后直接 Finish，解析器只找最后一个 Action 会
    静默地吃到幻觉 Finish。这是 ReAct 实现里最经典的坑。
    """
    class StopRecordingLLM(_FakeLLM):
        def __init__(self, *a, **kw) -> None:
            super().__init__(*a, **kw)
            self.stops: list = []

        def invoke(self, prompt: str, **kwargs) -> AIMessage:
            self.stops.append(kwargs.get("stop"))
            return super().invoke(prompt, **kwargs)

    llm = StopRecordingLLM(responses=['Thought: ok\nAction: Finish[done]'])
    with (
        patch("agent.text_react._assemble_rag_tool", return_value=_fake_rag_tool_factory()),
        patch("agent.text_react.build_llm", return_value=llm),
    ):
        agent = build_text_react_agent()
        agent.invoke(
            {"messages": [HumanMessage(content="hi")]},
            config={"configurable": {"thread_id": "test-stop"}},
            context=UserContext(user_id="alice", role=ROLE_USER),
        )

    assert llm.stops, "LLM.invoke 没收到 stop 参数"
    assert llm.stops[0] == ["\nObservation:"], (
        f"stop 序列不对：{llm.stops[0]!r}；预期 ['\\nObservation:']"
    )


def test_multi_turn_scratchpad_does_not_duplicate_history() -> None:
    """C3 回归：多轮对话时，上一轮的 AIMessage 只能在 chat_history 出现一次，
    不能再出现在本轮 scratchpad 里。

    旧实现把全量 messages 传给 _build_agent_scratchpad，内部只过滤 HumanMessage，
    于是历史 AI 会重复渲染。本轮重写后：scratchpad 只看"最后一条 H 之后"的消息。
    """
    class PromptRecordingLLM(_FakeLLM):
        def __init__(self, *a, **kw) -> None:
            super().__init__(*a, **kw)
            self.prompts: list[str] = []

        def invoke(self, prompt: str, **kwargs) -> AIMessage:
            self.prompts.append(prompt)
            return super().invoke(prompt, **kwargs)

    llm = PromptRecordingLLM(responses=[
        # 第一轮：一次工具 + Finish
        'Thought: 查一下\nAction: search_docs[{"query": "x"}]',
        'Thought: 够了\nAction: Finish[第一轮答案]',
        # 第二轮：直接 Finish（不再调工具）
        'Thought: 直接答\nAction: Finish[第二轮答案]',
    ])
    with (
        patch("agent.text_react._assemble_rag_tool", return_value=_fake_rag_tool_factory()),
        patch("agent.text_react.build_llm", return_value=llm),
    ):
        agent = build_text_react_agent()
        cfg = {"configurable": {"thread_id": "test-multi-turn"}}
        ctx = UserContext(user_id="alice", role=ROLE_USER)
        agent.invoke({"messages": [HumanMessage(content="第一轮问题")]}, config=cfg, context=ctx)
        agent.invoke({"messages": [HumanMessage(content="第二轮问题")]}, config=cfg, context=ctx)

    # llm.prompts 序列：[第一轮 agent#1, 第一轮 agent#2, 第二轮 agent#1]
    assert len(llm.prompts) >= 3, f"预期的三次 LLM 调用，实际 {len(llm.prompts)}"
    second_turn_prompt = llm.prompts[2]

    # 关键断言：上一轮的 "Action: search_docs" 只能在 chat_history 里出现 1 次（抽成 answer 后
    # 甚至应该为 0 次，因为 C4 会抽掉协议文本）；绝不能重复出现在本轮 scratchpad。
    # 保守断言：总共 <= 1 次。
    occurrences = second_turn_prompt.count("Action: search_docs")
    assert occurrences <= 1, (
        f"第二轮 prompt 里 'Action: search_docs' 出现了 {occurrences} 次，"
        f"预期 <=1（chat_history 一处）。重复渲染会让模型误以为本轮已调过工具。\n"
        f"--- prompt ---\n{second_turn_prompt}\n---"
    )


def test_chat_history_extracts_finish_answer_only() -> None:
    """C4 回归：历史里的 ReAct AIMessage 只保留 Finish[answer] 的 answer 段，不泄漏协议文本。

    旧实现把 "AI: Thought:...\\nAction: Finish[answer]" 整段吐进 chat_history，
    下一轮模型看到会照抄协议格式（甚至直接写 Action: Finish 而不管本轮问题）。
    """
    msgs = [
        HumanMessage(content="北京天气？"),
        AIMessage(content="Thought: 我现在知道最终答案了\nAction: Finish[北京今天晴，气温 15-22°C]"),
    ]
    out = _stringify_chat_history(msgs)

    # 用户可见的答案在
    assert "北京今天晴" in out
    # 协议文本不能泄漏
    assert "Thought:" not in out, f"chat_history 里泄漏了 'Thought:' 段:\n{out}"
    assert "Action: Finish" not in out, f"chat_history 里泄漏了 'Action: Finish' 段:\n{out}"


def test_extract_react_final_handles_both_modes() -> None:
    """C4 辅助回归：_extract_react_final 对 ReAct 协议文本和 tool-calling 自然语言都安全。"""
    # ReAct Finish → 抽 answer 段
    react = "Thought: ok\nAction: Finish[最终答案文本]"
    assert _extract_react_final(react) == "最终答案文本"

    # ReAct 中间步（非 Finish） → 原样返回
    mid = "Thought: 查一下\nAction: search_docs[{\"query\": \"x\"}]"
    assert _extract_react_final(mid) == mid

    # tool-calling 模式自然语言 → 原样返回
    plain = "你好，很高兴认识你。"
    assert _extract_react_final(plain) == plain

    # 空 / None 兼容
    assert _extract_react_final("") == ""
    assert _extract_react_final(None) == ""  # type: ignore[arg-type]

    # answer 里嵌 ] → 贪婪匹配到最后一个 ]，不会截断
    nested = "Thought: ok\nAction: Finish[答案是 [foo] 和 [bar]]"
    assert _extract_react_final(nested) == "答案是 [foo] 和 [bar]"


# ───────────────────────── P1 回归（H4/H2/M3） ─────────────────────────


def test_prompt_renders_args_schema() -> None:
    """H4 回归：prompt 里必须能看到工具的 args schema（字段名），否则模型会自己猜
    参数名（把 ``query`` 写成 ``q`` 或 ``question``），ToolNode 接到后 Pydantic 校验失败。

    旧实现用 ``render_text_description``，只输出 name+description；现在用
    ``render_text_description_and_args``，额外带上 args_schema。
    """
    tools = [_fake_tool("search_docs")]
    prompt = _build_react_prompt(tools)
    rendered = prompt.format(input="q", chat_history="(no prior)", agent_scratchpad="")
    # render_text_description_and_args 会输出字段名（query）或 args_schema 关键字
    assert "query" in rendered or "args_schema" in rendered, (
        f"prompt 里没看到 args schema，模型会猜参数名。\n--- rendered ---\n{rendered[:800]}"
    )


def test_parse_action_input_legacy_format() -> None:
    """H2 回归：Yao 2022 原版格式（Action: name 单独一行 + Action Input: json 下一行）也能解析。

    本项目主推合并式 ``Action: name[args]``，但模型被 Yao 原版训练过，会周期性退化。
    不支持 fallback 时，退化一次 run 就终止一次（无法自愈）。
    """
    content = (
        "Thought: 查一下\n"
        "Action: search_docs\n"
        "Action Input: {\"query\": \"北京天气\"}"
    )
    step = _parse_react_step(content)
    assert step.action_name == "search_docs"
    assert step.action_input == {"query": "北京天气"}
    assert step.is_finish is False


def test_parse_action_input_legacy_with_trailing_block() -> None:
    """H2 边界回归：Action Input 后面还有其它行（模型多写）时，fallback 仍能正确截取 JSON。"""
    content = (
        "Thought: 查一下\n"
        "Action: search_docs\n"
        "Action Input: {\"query\": \"x\"}\n"
        "Observation: 幻觉内容"    # stop 没拦住的幻觉行（只作构造用例用）
    )
    step = _parse_react_step(content)
    assert step.action_name == "search_docs"
    assert step.action_input == {"query": "x"}


def test_parse_empty_args_as_dict() -> None:
    """M3 回归：``Action: some_tool[]`` 应视作 ``{}`` 而不是抛 JSONDecodeError。

    无参数工具在 ReAct 下很常见（比如 list_user_preferences），旧实现会直接终止 run。
    """
    step = _parse_react_step("Thought: x\nAction: some_tool[]")
    assert step.action_name == "some_tool"
    assert step.action_input == {}
    assert step.is_finish is False


# ───────────────────────── P2 回归（H3/M1/L9） ─────────────────────────


def test_user_input_with_braces_does_not_crash() -> None:
    """H3 回归：用户输入含 ``{`` ``}`` 时 prompt.format 不炸。

    正确修法是在模板层转义（REACT_FORMAT_INSTRUCTIONS 里用 ``{{{{`` ``}}}}``），
    而不是对 substituted value 转义（str.format 不会再扫描被替换进来的字符串）。
    """
    llm = _FakeLLM(responses=['Thought: ok\nAction: Finish[done]'])
    with (
        patch("agent.text_react._assemble_rag_tool", return_value=_fake_rag_tool_factory()),
        patch("agent.text_react.build_llm", return_value=llm),
    ):
        agent = build_text_react_agent()
        result = agent.invoke(
            {"messages": [HumanMessage(content="请解释 Python 的 {**kwargs} 和 {key: value}")]},
            config={"configurable": {"thread_id": "test-braces"}},
            context=UserContext(user_id="alice", role=ROLE_USER),
        )
    assert any(
        "Finish" in (m.content or "")
        for m in result["messages"]
        if isinstance(m, AIMessage)
    )


def test_finish_message_has_react_labels() -> None:
    """M1 回归：Finish 时 AIMessage.additional_kwargs 带 react_finish / react_final_answer 标签。

    下游（SSE / demos）可直接读标签而不用正则解析 content。
    """
    llm = _FakeLLM(responses=['Thought: 够了\nAction: Finish[最终答案文本]'])
    with (
        patch("agent.text_react._assemble_rag_tool", return_value=_fake_rag_tool_factory()),
        patch("agent.text_react.build_llm", return_value=llm),
    ):
        agent = build_text_react_agent()
        result = agent.invoke(
            {"messages": [HumanMessage(content="hi")]},
            config={"configurable": {"thread_id": "test-m1-labels"}},
            context=UserContext(user_id="alice", role=ROLE_USER),
        )
    finish_msgs = [
        m for m in result["messages"]
        if isinstance(m, AIMessage) and m.additional_kwargs.get("react_finish")
    ]
    assert finish_msgs, "Finish AIMessage 没带 react_finish 标签"
    assert finish_msgs[-1].additional_kwargs["react_final_answer"] == "最终答案文本"


def test_llm_native_tool_calls_shortcircuit() -> None:
    """L9 回归：LLM 直接返回 tool_calls（非文本 ReAct）时，跳过文本解析、透传消息。

    某些 chat 模型即便在文本 prompt 下仍会走 structured tool_calls；
    两条路径互斥，不能同时解析。
    """
    class NativeToolCallLLM(_FakeLLM):
        def __init__(self, *a, **kw) -> None:
            super().__init__(*a, **kw)
            self._call_count = 0

        def invoke(self, prompt: str, **kwargs) -> AIMessage:
            self.calls.append(prompt)
            self._call_count += 1
            if self._call_count == 1:
                # 第一次：直接返回带 tool_calls 的 AIMessage，不走文本协议
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "c1", "name": "search_docs", "args": {"query": "x"}}],
                )
            # 第二次：正常文本 Finish 收尾
            return AIMessage(content="Thought: 够了\nAction: Finish[done]")

    llm = NativeToolCallLLM(responses=[])
    with (
        patch("agent.text_react._assemble_rag_tool", return_value=_fake_rag_tool_factory()),
        patch("agent.text_react.build_llm", return_value=llm),
    ):
        agent = build_text_react_agent()
        # 不应抛 ReActStepParseError（文本解析被跳过）
        result = agent.invoke(
            {"messages": [HumanMessage(content="hi")]},
            config={"configurable": {"thread_id": "test-l9-native"}},
            context=UserContext(user_id="alice", role=ROLE_USER),
        )
    # tool_calls 被透传，ToolNode 会执行工具
    assert any(isinstance(m, ToolMessage) for m in result["messages"])


def test_parse_multiline_finish_answer() -> None:
    """回归（P0）：多行 Finish[...]（结论 + 要点列表）必须正确解析，不能只截单行导致报 parse error。"""
    content = (
        "Thought: 我已经整理好要点。\n"
        "Action: Finish[一句话结论：LangGraph 用于编排有状态 Agent。\n"
        "- 要点一：支持检查点持久化\n"
        "- 要点二：支持 HITL 中断恢复]"
    )
    step = _parse_react_step(content)
    assert step.is_finish is True
    assert step.final_answer is not None
    assert "要点一：支持检查点持久化" in step.final_answer
    assert "要点二：支持 HITL 中断恢复" in step.final_answer


def test_parse_multiline_json_action_args() -> None:
    """回归（P0）：多行格式化的 JSON 工具入参也能正确解析。"""
    content = (
        "Thought: 查一下文档\n"
        "Action: search_docs[\n"
        '  {\n'
        '    "query": "SummarizationMiddleware"\n'
        '  }\n'
        "]"
    )
    step = _parse_react_step(content)
    assert step.is_finish is False
    assert step.action_name == "search_docs"
    assert step.action_input == {"query": "SummarizationMiddleware"}
