# 02 Agent 核心（llm、tools、builder）

> 覆盖文件：`agent/llm.py`（164 行）、`agent/tools.py`（31 行）、`agent/builder.py`（203 行）
> 这三份是"把一个裸模型组装成能干活的 agent"的主链路：**工厂 → 工具 → 总装**。

## 2.1 `llm.py` —— ChatAnthropic 工厂

🦜 **`from langchain_anthropic import ChatAnthropic`**（`agent/llm.py : 27`）
LangChain 对 **Anthropic 协议**聊天模型的客户端。只要端点说 Anthropic 话就能用（本机的 `ANTHROPIC_BASE_URL` 就指向 MiniMax 的 Anthropic 兼容代理）。它实现的是 LangChain 的 **Runnable 接口**：`.invoke()` 单轮调用、`.stream()` 逐 token、`.batch()` 批量。

### 为什么参数要全部显式给

`agent/llm.py : 3-9` 的 docstring 列了"只给 model/api_key/base_url"的四个生产坑：**没有 max_tokens** 成本失控、**没有 timeout** 慢端点拖死 worker、**没有 max_retries** 网络抖动直接裸报错、**没有 temperature** 升级 SDK 后回答风格悄悄漂移。于是有了这一组默认常量：

```python
# agent/llm.py : 31-41
DEFAULT_MODEL = "claude-sonnet-4-5"
DEFAULT_SUMMARY_MODEL = "claude-haiku-4-5-20251001"
DEFAULT_MAX_TOKENS = 4096            # 单次回复上限，成本可预测
DEFAULT_SUMMARY_MAX_TOKENS = 1024    # 摘要更短
DEFAULT_TIMEOUT = 60.0               # 没有它，挂住的端点长期占用线程
DEFAULT_MAX_RETRIES = 2              # SDK 层重试（429/5xx/连接错误）
```

### 三层优先级解析

`build_llm()` 的参数优先级是 **显式入参 > 环境变量 > 文件默认值**：

```python
# agent/llm.py : 66-136（骨架）
def build_llm(model=None, *, max_tokens=None, temperature=None,
              timeout=None, max_retries=None) -> ChatAnthropic:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    base_url = os.getenv("ANTHROPIC_BASE_URL")
    model_name = model or os.getenv("ANTHROPIC_MODEL") or DEFAULT_MODEL
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY 未设置，请检查项目根目录的 .env 文件")

    resolved_max_tokens = (max_tokens if max_tokens is not None
                           else _env_int("ANTHROPIC_MAX_TOKENS", DEFAULT_MAX_TOKENS))
    ...
    kwargs: dict = {"model": model_name, "api_key": api_key, ...}
    if base_url:
        kwargs["base_url"] = base_url
    if resolved_temperature is not None:
        kwargs["temperature"] = resolved_temperature
    return ChatAnthropic(**kwargs)
```

💡 **`x or y or z` 链**：取第一个"真值"。注意 `0 or 5` 会得到 5——所以对可能为 0 的参数（温度！）代码用的是 `if ... is not None` 而不是 `or`。
💡 **`ChatAnthropic(**kwargs)`**：把 dict 展开成关键字参数。"是否传 temperature"通过**往 dict 里放不放这个键**表达——不传 ≠ 传 None，不传是让 SDK 用它自己的默认。
`t : 116-117` 注释说明了理由："SDK 默认值随版本变化，但不传至少保持与升级前一致"。

### `build_summary_llm()` —— 摘要专用模型

```python
# agent/llm.py : 139-163（节选）
def build_summary_llm() -> ChatAnthropic:
    """构造用于摘要的 LLM，默认是更便宜/更快的 Haiku 4.5。"""
    override = os.getenv("ANTHROPIC_SUMMARY_MODEL")
    if override is not None and override.strip() == "":
        return build_llm()          # 显式清空 → 回退主模型（debug 用）
    return build_llm(
        model=override or DEFAULT_SUMMARY_MODEL,
        max_tokens=_env_int("ANTHROPIC_SUMMARY_MAX_TOKENS", DEFAULT_SUMMARY_MAX_TOKENS),
        temperature=0.0,            # 摘要是确定性任务
    )
```

区分 `override is not None`（设了但设为空串）与 `override or 默认`（压根没设）——两种情况要做不同的事，这是 `t : 154-157` 那几行存在的意义。它被 [[04 中间件（middleware）]] 的摘要中间件消费。

## 2.2 `tools.py` —— 最小 @tool 示范

整个文件只有 31 行，但把"工具"概念的三要素都齐了：

```python
# agent/tools.py : 9-27
from langchain.tools import tool
from langgraph.config import get_stream_writer

@tool
def slow_lookup(query: str) -> str:
    """模拟一次慢速查询，分 5 次推送进度。用于演示 stream_mode='custom'。

    Args:
        query: 要查询的内容（演示用，无实际含义）。
    """
    writer = get_stream_writer()
    for step in range(1, 6):
        time.sleep(0.3)
        writer({"event": "progress", "step": step, "total": 5, "query": query})
    return f"已完成 '{query}' 的查询（5/5）"

demo_tools = [slow_lookup]
```

🦜 **`@tool`（`langchain.tools`）**：装饰器，把普通 Python 函数变成 `BaseTool` 对象。它从三处提取"工具说明书"给模型看：
1. **函数名** → 工具名（`slow_lookup`）；
2. **docstring 第一段** → 工具描述（模型靠它决定何时调用——所以描述是 prompt 的一部分，要当提示词工程来写）；
3. **类型标注 `query: str`** → 自动生成参数 JSON Schema。

💡 **装饰器**：`@tool` 等价于 `slow_lookup = tool(slow_lookup)`，替换了函数本身为工具对象。

🦜 **`get_stream_writer()`（`langgraph.config`）**：LangGraph 提供的小函数，让**工具内部**向 `agent.stream(stream_mode=["custom"])` 的消费方推自定义数据。调用方在 [[07 服务层（FastAPI + SSE）]] 的 `runner.py`（custom 模式 → `tool_progress` 事件）。

## 2.3 `builder.py` —— 总装车间

### 单例与双检锁

checkpointer / store 各持一条 sqlite 连接，进程内必须只建一次：

```python
# agent/builder.py : 61-83
_CHECKPOINTER: Any = None
_STORE: Any = None
_SINGLETON_LOCK = threading.Lock()

def _get_checkpointer():
    global _CHECKPOINTER
    if _CHECKPOINTER is None:                # 外层无锁快路径：热零开销
        with _SINGLETON_LOCK:                # 拿锁
            if _CHECKPOINTER is None:        # 内层再查一次（可能别人已建好）
                _CHECKPOINTER = create_checkpointer()
    return _CHECKPOINTER
```

💡 **双检锁（double-checked locking）**：如果只有一个 `if is None`，两个线程同时通过检查就会建两条连接（sqlite 上还会撞 `database is locked`）；如果直接上锁，每次调用都要抢锁浪费。先无锁查、进锁后再查一遍，两头都占。
💡 **`with lock:`**：上下文管理器自动加锁/解锁，异常也不会死锁。
`t : 86-95` 的 `reset_singletons()` 是给测试留的后门——切了环境变量后必须能丢弃旧单例。

### RAG 工具装配线

```python
# agent/builder.py : 102-121
def _assemble_rag_tool():
    """构造 search_docs 工具：混合检索（向量 + BM25）→ RRF 融合 → ACL 过滤。"""
    embeddings = build_embeddings()                       # 本地 bge 模型
    vectorstore = load_vectorstore(embeddings)            # 打开 Chroma
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": _RETRIEVER_K})  # dense 路
    bm25_retriever = load_or_build_bm25_retriever(vectorstore, k=_RETRIEVER_K)      # sparse 路
    base = HybridRetriever(retrievers=[vector_retriever, bm25_retriever])           # RRF 融合
    retriever = ACLRetriever(base)                                                  # 按角色过滤
    return make_search_docs_tool(retriever)                                          # 包成 @tool
```

每一层的细节在 [[05 RAG 子系统]]。注意注释里的警告（`t : 111-112`）：**这里绝不做"预检 invoke"**——预检时没有请求上下文，ACL 是 fail-closed 的会返回空集，让人误以为"库是空的"。

### `create_agent` —— 全项目最核心的一次调用

```python
# agent/builder.py : 140-153
return create_agent(
    model=build_llm(),                     # 🦜 ChatAnthropic 实例（Runnable）
    system_prompt=SYSTEM_PROMPT,           # 见 prompts.py（[[06 结构化输出与 ReAct 模式]]）
    tools=preference_tools + demo_tools + [rag_tool],   # 9 个工具
    middleware=[                            # 按列表顺序串联，见 [[04 中间件（middleware）]]
        make_model_call_limit_middleware(),
        make_human_in_the_loop_middleware(),
        make_summarization_middleware(),
    ],
    checkpointer=_get_checkpointer(),      # 🦜 LangGraph 短期记忆
    store=_get_store(),                    # 🦜 LangGraph 长期记忆
    context_schema=UserContext,            # 声明"身份"类型，invoke(context=...) 时用
)
```

🦜 **`create_agent`（`langchain.agents`）**：LangChain 1.x 的 agent 工厂。参数含义：

| 参数 | 给它的东西 | 在图里的角色 |
|---|---|---|
| `model` | ChatAnthropic | 每步调 LLM 的节点 |
| `system_prompt` | str | 拼在最前的系统指令 |
| `tools` | `list[BaseTool]` | 模型可自主调用的动作清单 |
| `middleware` | 中间件列表 | 在"模型调用前后/工具调用前后"插入钩子 |
| `checkpointer` | LangGraph Saver | 按 thread_id 自动存/取对话状态 |
| `store` | LangGraph Store | 工具读写长期记忆的通道 |
| `context_schema` | dataclass 类型 | 请求级身份（非状态），见 [[03 上下文管理（记忆与身份）]] |

返回值是一个**编译好的 LangGraph 图**（`CompiledStateGraph`），所以才有统一接口：

```python
# agent/builder.py : 8-11（docstring 中的标准调用形状）
agent = build_agent()
result = agent.invoke(
    {"messages": [{"role": "user", "content": "..."}]},   # 输入 = 状态增量
    config={"configurable": {"thread_id": "..."}},          # 决定读哪份短期记忆
)
```

💡 **为什么输入是个 dict**：LangGraph 的状态（State）就是字典，`{"messages": [...]}` 经过 `add_messages` reducer 合并进历史。`result["messages"]` 拿到完整消息列表。

### `build_structured_agent()` —— 结构化输出变体

```python
# agent/builder.py : 187-203（差异部分）
return create_agent(
    ...
    tools=tools,                       # 只有 preference + （可选）search_docs，不带 slow_lookup
    middleware=[
        make_model_call_limit_middleware(),
        # 结构化输出场景默认不开 HITL —— 人为审批会打断业务集成（t:193-195 注释）
        make_summarization_middleware(),
    ],
    response_format=make_response_format(schema),   # 🦜 ToolStrategy，见 [[06 结构化输出与 ReAct 模式]]
    ...
)
```

与 `build_agent()` 的唯一本质区别：返回值多一个 `result["structured_response"]` 键（pydantic 实例）。

## 2.4 中间件执行顺序心智模型

`create_agent` 的 middleware 列表按顺序"包"在模型调用外层，像洋葱：

```
请求 → [ModelCallLimit] → [HumanInTheLoop] → [Summarization] → 真正的 LLM 调用
                                                        ↓ 模型返回 tool_calls
                                              [HumanInTheLoop] 拦截敏感工具 → interrupt
```

- 先挂的 **在外层**：ModelCallLimit 最先看到每一次模型调用，才能计数；
- Summarization 挂最里层：进 LLM 前做最后一次消息压缩。

## 自测问题

1. `build_llm()` 里 temperature 为什么不能用 `temperature or float(os.getenv(...))` 这种写法？
2. `@tool` 装饰器把函数的哪三样东西翻译给了模型？
3. 为什么 `_assemble_rag_tool()` 里加一句 `retriever.invoke("test")` 做健康检查是**错误**的做法？
4. `create_agent` 返回的对象上，`config` 里的 `thread_id` 和 `context=` 传的 `UserContext` 分别管什么？

---
上一篇：[[01 引导与环境准备（bootstrap）]]｜下一篇：[[03 上下文管理（记忆与身份）]]
