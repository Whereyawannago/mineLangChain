"""消息摘要中间件（Summarization）

用 LangChain 内置的 SummarizationMiddleware 自动压缩老消息。

工作原理（来自官方文档 oss/python/langchain/middleware/built-in）：
    当 token 数超过 trigger 阈值时：
      1. 用一个小模型（或同一个模型）对老消息生成结构化摘要
      2. 把老消息永久替换为摘要消息（persistent 写入 state）
      3. 保留最近 keep 阈值的原始消息不动

为什么不用 trim_messages 了？
    - trim 是丢弃式：超过阈值后直接砍掉前面的消息，不可逆，信息会丢
    - summarization 是压缩式：老消息被压缩成摘要保留在 state 里，未来轮还能看到要点

trigger / keep 条件类型（ContextSize 或 TriggerClause）：
    - tokens:    绝对 token 数（如 {"tokens": 2000}）
    - messages:  消息条数（如 {"messages": 20}）
    - fraction:  模型上下文窗口的比例（如 {"fraction": 0.85}），需要 langchain>=1.1 且模型有 profile 数据

官方文档：
    https://docs.langchain.com/oss/python/langchain/middleware/built-in#summarization
"""

import os

from langchain.agents.middleware import SummarizationMiddleware

from ..llm import build_llm, build_summary_llm

# 超过这个 token 数就触发摘要（带 4 段 RAG 片段时单轮即可达 ~2000 token，6000 避免每轮误触发）
MAX_CONTEXT_TOKENS = 6000

# 摘要后保留最近多少 token 的原始消息不动
SUMMARY_KEEP_TOKENS = 1200

# 覆盖内置英文四段式模板（SESSION INTENT / SUMMARY / ARTIFACTS / NEXT STEPS）。
# 内置模板会强制摘要模型输出带分节标题的摘要，这些标题随摘要被塞回对话上下文后，
# 主模型看到就开始模仿这种格式，导致回答里冒出那些标题（「格式污染」）。
# 这里换成中文、无标题的紧凑要点，更贴合中文对话，也避免污染输出格式。
#
# ⚠️ 必须保留 {messages} 占位符 —— SummarizationMiddleware 内部用
#    str.format(messages=...) 填充，少了它会抛 KeyError。
_SUMMARY_PROMPT = (
    "请用中文把下面这段对话压缩成一段简洁的要点总结，作为后续对话的上下文。\n"
    "需要保留：用户的目标和偏好、已经确定的结论或决策、以及尚未完成的事项。\n"
    "要求：直接输出一段自然语言文字，不要使用任何标题、分节、序号或 Markdown 列表。\n\n"
    "对话历史：\n{messages}"
)


def make_summarization_middleware(
    *,
    trigger_tokens: int | None = None,
    keep_tokens: int | None = None,
    model=None,
    summary_prompt: str = _SUMMARY_PROMPT,
) -> SummarizationMiddleware:
    """构造一个内置 SummarizationMiddleware 实例。

    - model:         用于生成摘要的模型。默认走 `build_summary_llm()`，
                     默认是 Haiku 4.5——摘要任务对推理深度要求低，
                     用便宜/快的模型能省一半成本。传 `None` 用默认；显式传模型可覆盖。
                     传 `build_llm()` 可以强制用主模型（debug 用）。
    - trigger:       当 token 数 >= trigger_tokens 时触发摘要。
                     用绝对 tokens 而非 fraction，避免依赖模型 profile 数据
                     （minimax 代理上的 MiniMax-M3 没有标准 profile）。
    - keep:          摘要后保留最近 keep_tokens 个 token 的原始消息。
    - token_counter: 默认用 count_tokens_approximately（启发式估算），
                     不依赖具体模型的 count_tokens API。
    - summary_prompt: 生成摘要用的 prompt。默认用 _SUMMARY_PROMPT（中文、无分节标题），
                      避免内置英文模板的 SESSION INTENT / SUMMARY / ARTIFACTS / NEXT STEPS
                      标题随摘要回到上下文、被主模型模仿进回答里。

    四个参数都可选，便于演示 / 测试时动态调整阈值。
    """
    resolved_trigger = (
        trigger_tokens
        if trigger_tokens is not None
        else int(os.getenv("AGENT_SUMMARY_TRIGGER_TOKENS", str(MAX_CONTEXT_TOKENS)))
    )
    resolved_keep = (
        keep_tokens
        if keep_tokens is not None
        else int(os.getenv("AGENT_SUMMARY_KEEP_TOKENS", str(SUMMARY_KEEP_TOKENS)))
    )
    return SummarizationMiddleware(
        model=model if model is not None else build_summary_llm(),
        trigger=("tokens", resolved_trigger),
        keep=("tokens", resolved_keep),
        summary_prompt=summary_prompt,
    )