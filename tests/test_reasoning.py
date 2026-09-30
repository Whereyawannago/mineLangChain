"""思考过程（reasoning_content）链路的协议测试 —— events.extract_thinking + runner 翻译 + SSE 端到端。

背景：此前 _translate 只提取 text 块，思考内容要么被静默丢弃、要么被代理端点混进
回答正文（用户视角：思考和回答同一气泡同一字体，无法区分）。这组用例钉住新契约：

  * 三种思考形状（thinking 块 / reasoning 块 / additional_kwargs.reasoning_content）
    都能被 extract_thinking 提取；
  * SSE 流里思考走独立事件 reasoning_content，**不污染 token/final.answer**；
  * final 带 reasoning 全量（前端节流丢帧时的兜底）。
"""
from __future__ import annotations

from contextlib import contextmanager

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk

from service import create_app
from service.events import extract_thinking
from tests.test_service import FakeAgent, make_cfg, parse_sse, payload_of


class ThinkingAgent(FakeAgent):
    """先吐思考块、再吐正文，最后一段思考藏在 additional_kwargs 里。"""

    def __init__(self) -> None:
        super().__init__(tokens=(), tool=False)

    def stream(self, payload, *, config=None, context=None, stream_mode=None):
        self.calls.append({"payload": payload, "config": config, "context": context})
        self.seen_contexts.append(None)
        yield ("messages", (AIMessageChunk(
            content=[{"type": "thinking", "thinking": "先分析：用户问的是…"}]
        ), {"ls_model_name": "fake-model"}))
        yield ("messages", (AIMessageChunk(
            content=[{"type": "reasoning", "reasoning": "换个适配层的形状…"}]
        ), {"ls_model_name": "fake-model"}))
        yield ("messages", (AIMessageChunk(content="答案是 42"), {"ls_model_name": "fake-model"}))
        yield ("messages", (AIMessageChunk(
            content="再补一句", additional_kwargs={"reasoning_content": "复核：42 无误"},
        ), {"ls_model_name": "fake-model"}))


# ────────────────────────────── extract_thinking 纯函数 ──────────────────────────────


def test_extract_thinking_three_shapes():
    c1 = AIMessageChunk(content=[{"type": "thinking", "thinking": "甲"}])
    c2 = AIMessageChunk(content=[{"type": "reasoning", "reasoning": "乙"}])
    c3 = AIMessageChunk(content="正文", additional_kwargs={"reasoning_content": "丙"})
    assert extract_thinking(c1) == "甲"
    assert extract_thinking(c2) == "乙"
    assert extract_thinking(c3) == "丙"


def test_extract_thinking_empty_on_plain_text():
    # 普通回答 chunk 不该产出任何思考（否则会凭空多出空思考框）
    assert extract_thinking(AIMessageChunk(content="正常回答")) == ""
    assert extract_thinking(AIMessageChunk(
        content=[{"type": "text", "text": "正常回答"}])) == ""


# ────────────────────────────── SSE 端到端 ──────────────────────────────


@contextmanager
def thinking_client():
    fake = ThinkingAgent()
    app = create_app(make_cfg(), agent=fake)
    with TestClient(app) as client:
        yield client


def test_run_stream_separates_reasoning_from_answer():
    with thinking_client() as client:
        resp = client.post("/run/stream", json={"message": "hi", "session_id": "s1"})
        assert resp.status_code == 200, resp.text
        events = parse_sse(resp.text)

    # 思考全部走 reasoning_content，拼起来是三段思考的顺串
    reasoning = "".join(d["text"] for n, d in events if n == "reasoning_content")
    assert reasoning == "先分析：用户问的是…换个适配层的形状…复核：42 无误"
    # 正文通道干净：token 流拼起来只有回答，不含任何思考文本
    tokens = "".join(d["text"] for n, d in events if n == "token")
    assert tokens == "答案是 42再补一句"
    final = payload_of(events, "final")
    assert final["answer"] == "答案是 42再补一句"
    assert final["reasoning"] == "先分析：用户问的是…换个适配层的形状…复核：42 无误"
