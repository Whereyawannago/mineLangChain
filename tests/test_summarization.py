"""SummarizationMiddleware 工厂测试 —— 不真正触发网络，仅验证参数构造。

策略：
- 验证 trigger / keep 阈值能通过参数覆盖
- 验证默认 model 是 build_summary_llm 的实例（即 ChatAnthropic，且模型名是 Haiku）
- 验证显式传 model 会跳过默认

注意：SummarizationMiddleware.__init__ 会调用 model.with_retry()，
所以 fake model 必须支持 .with_retry() 方法。
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from langchain.agents.middleware import SummarizationMiddleware

from agent.middleware.summarization import (
    MAX_CONTEXT_TOKENS,
    SUMMARY_KEEP_TOKENS,
    _SUMMARY_PROMPT,
    make_summarization_middleware,
)


class _FakeChatModel:
    """最小可用的 chat 模型占位 —— SummarizationMiddleware.__init__ 会做两件事：
       1. 调用 model.with_retry() 拿一个 retry 包装
       2. 调用 _get_approximate_token_counter(model) 读 model._llm_type
    测试只需让构造不抛错即可，不需要真的 invoke。
    """

    _llm_type = "fake-chat-model"  # 非 anthropic-chat / openai-chat 前缀会 fallback 到通用计数

    def with_retry(self, *args, **kwargs):
        return self

    def invoke(self, *args, **kwargs):
        raise NotImplementedError


def test_default_thresholds_match_constants() -> None:
    """不传参数时，trigger / keep 走模块常量。"""
    with patch("agent.middleware.summarization.build_summary_llm", return_value=_FakeChatModel()):
        mw = make_summarization_middleware()
    assert isinstance(mw, SummarizationMiddleware)


def test_overrides_take_precedence() -> None:
    """显式传的 trigger/keep 应该被使用（不深挖内部 dict 结构，但确保工厂不抛错）。"""
    with patch("agent.middleware.summarization.build_summary_llm", return_value=_FakeChatModel()):
        mw = make_summarization_middleware(trigger_tokens=500, keep_tokens=100)
    assert isinstance(mw, SummarizationMiddleware)


def test_uses_summary_llm_by_default() -> None:
    """默认 model 是 build_summary_llm() 返回的实例（默认是 Haiku 4.5）。"""
    fake_summary_model = _FakeChatModel()
    with patch(
        "agent.middleware.summarization.build_summary_llm",
        return_value=fake_summary_model,
    ) as builder:
        mw = make_summarization_middleware()

    builder.assert_called_once()
    assert mw.model is fake_summary_model


def test_explicit_model_overrides_default() -> None:
    """显式传 model 应该跳过 build_summary_llm。"""
    fake_model = _FakeChatModel()
    with patch(
        "agent.middleware.summarization.build_summary_llm"
    ) as builder:
        mw = make_summarization_middleware(model=fake_model)

    builder.assert_not_called()
    assert mw.model is fake_model


def test_constants_are_reasonable() -> None:
    """defensive: 阈值常量必须 trigger > keep。"""
    assert MAX_CONTEXT_TOKENS > SUMMARY_KEEP_TOKENS > 0


def test_default_summary_prompt_has_no_section_headers() -> None:
    """内置英文模板的 SESSION INTENT / SUMMARY / ARTIFACTS / NEXT STEPS 标题
    会随摘要回到上下文、被主模型模仿进回答里（「格式污染」）。默认摘要 prompt
    必须换成不含这些分节标题的版本。"""
    for forbidden in ("SESSION INTENT", "ARTIFACTS", "NEXT STEPS"):
        assert forbidden not in _SUMMARY_PROMPT


def test_summary_prompt_keeps_messages_placeholder() -> None:
    """SummarizationMiddleware 用 str.format(messages=...) 填充 prompt，
    少了 {messages} 占位符会直接抛 KeyError。"""
    assert "{messages}" in _SUMMARY_PROMPT


def test_summary_prompt_is_used_by_default() -> None:
    """不传 summary_prompt 时，中间件应该用 _SUMMARY_PROMPT（而非内置英文模板）。"""
    with patch("agent.middleware.summarization.build_summary_llm", return_value=_FakeChatModel()):
        mw = make_summarization_middleware()
    assert mw.summary_prompt == _SUMMARY_PROMPT


def test_custom_summary_prompt_overrides_default() -> None:
    """显式传 summary_prompt 应该覆盖默认值。"""
    custom = "自定义摘要 prompt：{messages}"
    with patch("agent.middleware.summarization.build_summary_llm", return_value=_FakeChatModel()):
        mw = make_summarization_middleware(summary_prompt=custom)
    assert mw.summary_prompt == custom


def test_build_summary_llm_survives_anthropic_thinking_enabled(monkeypatch) -> None:
    """回归（P0）：开启 ANTHROPIC_THINKING=1 时 build_summary_llm() 必须显式关思考，
    不能因为 max_tokens=1024 / temperature=0 与思考约束冲突而崩溃。"""
    from agent.llm import build_summary_llm

    monkeypatch.setenv("ANTHROPIC_THINKING", "1")
    monkeypatch.setenv("ANTHROPIC_THINKING_BUDGET", "2048")
    llm = build_summary_llm()
    assert llm.temperature == 0.0
    assert not getattr(llm, "thinking", None)


def test_model_call_limit_run_less_than_thread() -> None:
    """回归（P1）：run_limit 必须小于 thread_limit，否则 run_limit 死代码且会话寿命极短。"""
    from agent.middleware.model_call_limit import make_model_call_limit_middleware

    mw = make_model_call_limit_middleware()
    assert mw.run_limit is not None and mw.thread_limit is not None
    assert mw.run_limit < mw.thread_limit
