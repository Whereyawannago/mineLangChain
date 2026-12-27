# 04 中间件（middleware）

> 覆盖文件：`agent/middleware/` 全部 4 个文件 —— `__init__.py`(24行)、`model_call_limit.py`(24行)、`human_in_the_loop.py`(30行)、`summarization.py`(79行)
> 中间件 = **在"模型调用/工具调用"前后插钩子**的机制。本项目三个全用 LangChain 内置实现，自己只写"构造工厂"。

## 4.0 什么是中间件（心智模型）

`create_agent(middleware=[A, B, C])` 时，一次"模型节点"执行被包成洋葱结构：

```
A.before → B.before → C.before → 【真正的 LLM 调用】 → C.after → B.after → A.after
                                                              ↓ 若返回 tool_calls
                                              工具节点执行前，中间件还能再拦一道
```

三个内置中间件各管一件事：

| 中间件 | 拦截时机 | 防什么 |
|---|---|---|
| `ModelCallLimitMiddleware` | 每次模型调用前计数 | 死循环 / 单轮烧钱 |
| `HumanInTheLoopMiddleware` | 敏感**工具调用前**暂停 | 危险操作无人批准 |
| `SummarizationMiddleware` | 每次模型调用前量 token | 上下文窗口爆掉 |

🦜 三者都来自 **`langchain.agents.middleware`**（LangChain 1.x 内置中间件包），官方文档：`docs.langchain.com/oss/python/langchain/middleware/built-in`。

💡 三个文件都是同一个模式——**工厂函数返回实例**（`make_xxx_middleware()`），而不是直接暴露对象。原因：实例持有配置（阈值、模型），每次 `build_agent()` 时按需新建，测试还能传参调小阈值。

## 4.1 `model_call_limit.py` —— 全文只有构造语句

```python
# agent/middleware/model_call_limit.py : 9-24
from langchain.agents.middleware import ModelCallLimitMiddleware

def make_model_call_limit_middleware() -> ModelCallLimitMiddleware:
    return ModelCallLimitMiddleware(
        thread_limit=15,     # 同一 thread_id 累计允许的模型调用次数
        run_limit=20,        # 一次 invoke/stream 内允许的调用次数
        exit_behavior="end", # 超限"温和结束"：给一条提示然后收尾，不抛异常
    )
```

🦜 **`ModelCallLimitMiddleware`**：每次进模型节点就 +1，两个维度分别计数。为什么 agent 会死循环？典型场景：工具总返回"没找到"，模型不死心反复换关键词重查——没有上限就是一晚上烧掉几百块。
💡 `exit_behavior="end"` vs 默认抛异常：学习项目选温和结束；计费严格的业务可以反过来选"抛异常让运维报警"。

- `thread_limit=15`：跨请求的会话总量（一个长对话慢慢也会到顶）；
- `run_limit=20`：单轮问答内的调用数（模型→工具→模型→工具…每一步都算一次）。

## 4.2 `human_in_the_loop.py` —— 声明式审批策略

```python
# agent/middleware/human_in_the_loop.py : 9-30
from langchain.agents.middleware import HumanInTheLoopMiddleware

def make_human_in_the_loop_middleware() -> HumanInTheLoopMiddleware:
    return HumanInTheLoopMiddleware(
        interrupt_on={
            "slow_lookup": {                       # key = 工具名
                "allowed_decisions": ["approve", "edit", "reject"],
                "description": (                   # 给审批人看的说明
                    "slow_lookup 是一个演示用的慢速查询，"
                    "会 sleep 5 次并推送进度。请确认是否执行。"
                ),
            },
        },
        description_prefix="⚠️ 工具调用需要确认",
    )
```

🦜 **`HumanInTheLoopMiddleware`**：模型只要敢调 `interrupt_on` 里登记的工具，图就**暂停在那里**——LangGraph 的 `interrupt` 机制把待审信息作为 `__interrupt__` update 事件吐出来，`invoke` 正常返回（不是报错！），状态由 checkpointer 存好，等服务端收到 `Command(resume=...)` 才继续。

三种决策的语义：
- `approve`：照原样执行；
- `edit`：审批人替换工具入参再执行（`{"type": "edit", "args": {...}}`）；
- `reject`：不执行，把拒绝理由作为 ToolMessage 塞回给模型，模型可以改道。

本项目只有演示工具 `slow_lookup` 在名单上；真实业务里该登记的是"写文件、发邮件、下单"这类工具。完整闭环链路看 [[07 服务层（FastAPI + SSE）]]：`interrupt` SSE 事件 → 前端弹审批框 → `POST /resume` → `Command(resume={"decisions": [...]})`。

## 4.3 `summarization.py` —— 最接近"生产调优"的一份

### 工作原理

模块 docstring（`agent/middleware/summarization.py : 5-13`）：

> 当 token 数超过 trigger 阈值时：
> 1. 用一个小模型对老消息生成结构化摘要
> 2. 把老消息**永久替换**为摘要消息（persistent 写入 state）
> 3. 保留最近 keep 阈值的原始消息不动

为什么不用更简单的 `trim_messages`（直接砍旧的）？`t : 11-13`：trim 是**丢弃式**不可逆；summarization 是**压缩式**，老对话变成一段摘要还留在上下文里。

### 阈值与模型

```python
# agent/middleware/summarization.py : 29-32
MAX_CONTEXT_TOKENS = 2000    # 超过就触发摘要（演示用的小阈值，真实 Claude 是 200k）
SUMMARY_KEEP_TOKENS = 400    # 摘要后保留最近 400 token 的原始消息
```

```python
# agent/middleware/summarization.py : 24-26
from langchain.agents.middleware import SummarizationMiddleware
from ..llm import build_llm, build_summary_llm
```

🦜 **`SummarizationMiddleware`**：内置摘要中间件。关键参数（见 `t : 74-78` 构造处）：
- `model=`：干摘要活的模型 → 用 [[02 Agent 核心（llm、tools、builder）]] 的 `build_summary_llm()`（Haiku，便宜快、temperature=0）；
- `trigger=("tokens", 2000)`：触发条件。`t : 15-18` 注释列了三种条件形态——`tokens` 绝对值 / `messages` 条数 / `fraction` 窗口比例（fraction 需要 langchain>=1.1 且模型有 profile 数据，**MiniMax 代理上的模型没有标准 profile，所以本项目刻意用绝对 tokens**，`t : 62-64`）；
- `keep=("tokens", 400)`：保留量；
- `token_counter`：默认 `count_tokens_approximately` 启发式估算，不依赖具体模型的 count_tokens API。

### 实战坑：格式污染（值得精读）

```python
# agent/middleware/summarization.py : 34-46
# 覆盖内置英文四段式模板（SESSION INTENT / SUMMARY / ARTIFACTS / NEXT STEPS）。
# 内置模板会强制摘要模型输出带分节标题的摘要，这些标题随摘要被塞回对话上下文后，
# 主模型看到就开始模仿这种格式，导致回答里冒出那些标题（「格式污染」）。
_SUMMARY_PROMPT = (
    "请用中文把下面这段对话压缩成一段简洁的要点总结，作为后续对话的上下文。\n"
    "需要保留：用户的目标和偏好、已经确定的结论或决策、以及尚未完成的事项。\n"
    "要求：直接输出一段自然语言文字，不要使用任何标题、分节、序号或 Markdown 列表。\n\n"
    "对话历史：\n{messages}"
)
# ⚠️ 必须保留 {messages} 占位符 —— SummarizationMiddleware 内部用
#    str.format(messages=...) 填充，少了它会抛 KeyError。
```

💡 **`{messages}` 是 `str.format` 占位符**，不是 f-string——f-string 在定义处求值，模板字符串要在**使用处**被 `.format(messages=...)` 填充。"模型模仿摘要标题"这个 bug 非常典型：**上下文的格式会泄漏进输出**，LLM 应用里凡是"往消息列表里注入机器生成的文本"都要审视它的格式副作用。

### 工厂签名

```python
# agent/middleware/summarization.py : 49-79（骨架）
def make_summarization_middleware(
    *,
    trigger_tokens: int | None = None,
    keep_tokens: int | None = None,
    model=None,
    summary_prompt: str = _SUMMARY_PROMPT,
) -> SummarizationMiddleware:
    return SummarizationMiddleware(
        model=model if model is not None else build_summary_llm(),
        trigger=("tokens", trigger_tokens if trigger_tokens is not None else MAX_CONTEXT_TOKENS),
        keep=("tokens", keep_tokens if keep_tokens is not None else SUMMARY_KEEP_TOKENS),
        summary_prompt=summary_prompt,
    )
```

💡 元组 `("tokens", 2000)` 就是"条件类型 + 值"的结构化表达；`None` 哨兵区分"没传参"和"传了 0"——和 [[02 Agent 核心（llm、tools、builder）]] 里 temperature 的处理是同一思想。

## 4.4 `__init__.py` —— 出口约定

```python
# agent/middleware/__init__.py : 10-16
from .human_in_the_loop import make_human_in_the_loop_middleware
from .model_call_limit import make_model_call_limit_middleware
from .summarization import (
    MAX_CONTEXT_TOKENS,
    SUMMARY_KEEP_TOKENS,
    make_summarization_middleware,
)
```

builder 与 evals 都从这里统一导入；`MAX_CONTEXT_TOKENS` 被 re-export 是因为 `demos/long_conversation.py` 拿它算"说多少轮必触发摘要"。

> [!warning] 中间件的适用边界
> 这三个中间件**只对 `create_agent` 造的图生效**。手搓的 `StateGraph`（[[06 结构化输出与 ReAct 模式]] 的 ReAct 模式）挂不上它们——所以 text_react.py 用 LangGraph 内建的 `RemainingSteps` + 自己数 AIMessage 来实现步数上限。"框架便利 vs 手工控制"的取舍在两个 build 入口的对比里体现得很充分。

## 自测问题

1. HITL 中断发生时 `invoke()` 返回了，怎么判断"这轮是被中断的而不是正常回答完的"？（提示：`__interrupt__` / final 事件的 interrupted 字段）
2. `thread_limit` 和 `run_limit` 各防谁？举一个只有其中一个会触发的场景。
3. 摘要中间件把老消息压缩成一条摘要后，`GET /threads/{id}/history` 里能看到什么征兆？
4. 为什么本项目不用 `fraction` 触发条件？

---
上一篇：[[03 上下文管理（记忆与身份）]]｜下一篇：[[05 RAG 子系统]]
