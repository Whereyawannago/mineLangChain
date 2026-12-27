# 01 引导与环境准备（bootstrap）

> 覆盖文件：`agent/bootstrap.py`（224 行）、`agent/__init__.py`（97 行）
> 这是全项目**最先执行**的代码——搞清楚它，就理解了"为什么有时改了 .env 却不生效"这类玄学问题。

## 1.1 为什么需要"引导"这个概念

💡 **Python 语言点：`import` 是会执行代码的**
Python 里 `import 某个包` 并不是"登记一下名字"，而是**把这个包的 `__init__.py` 从头到尾执行一遍**。所以 `import langchain_core` 这一行代码，可能悄悄触发了几百个文件的执行、建立网络连接、读取环境变量。本项目最大的一个坑就来自这个特性（见 1.4）。

`agent/bootstrap.py : 1-18` 的模块 docstring 解释了设计动机：早期版本在 `agent/__init__.py` 顶层直接 `load_dotenv()`，导致"导入即改全局环境"，测试无法隔离。现在的约定是：

- **入口脚本**（main.py / run_server.py / demos / evals）第一件正事是显式调 `bootstrap()`；
- **库内部**只读 `os.environ`，不写；
- 唯一例外：`HF_HOME` / `HF_HUB_OFFLINE` 必须在 import 期写（原因见 1.4）。

## 1.2 路径常量

```python
# agent/bootstrap.py : 40-45
#: 项目根目录（本文件在 agent/ 下，所以 parent.parent）
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
#: HuggingFace 模型缓存目录（已在 .gitignore 里，不占 C 盘）
HF_CACHE_DIR: Path = PROJECT_ROOT / ".huggingface"
#: 默认 .env 位置
ENV_FILE: Path = PROJECT_ROOT / ".env"
```

💡 **`__file__`** 是当前源文件的路径字符串；`Path(...)` 是 pathlib 对象，`.resolve()` 转成绝对路径，`.parent` 取上一级目录，`/` 运算符拼接子路径——这是现代 Python 处理路径的标准姿势，别再手写字符串拼 `"\\"`。

## 1.3 `load_env()` —— 加载 .env

```python
# agent/bootstrap.py : 55-73
def load_env(dotenv_path: str | Path | None = None, *, override: bool = False) -> bool:
    path = Path(dotenv_path) if dotenv_path else ENV_FILE
    if not path.is_file():
        logger.debug("[bootstrap] .env 不存在，跳过：%s", path)
        return False
    load_dotenv(path, override=override)
    logger.debug("[bootstrap] 已加载 .env：%s", path)
    return True
```

逐点拆解：

- 🦜 `load_dotenv` 来自 **python-dotenv** 库（不是 LangChain），作用是把 `.env` 文件里的 `KEY=VALUE` 写进 `os.environ`，让后面所有 `os.getenv("ANTHROPIC_API_KEY")` 能读到。
- 💡 `str | Path | None` 是 **联合类型标注**（Python 3.10+ 语法），表示这个参数可以传三种类型之一。
- 💡 `*, override` 里的星号表示：**它后面的参数必须用名字传**（`load_env(override=True)`），不能按位置传——防止调用者搞混参数顺序。这叫 keyword-only 参数。
- `override=False` 是刻意的：**进程已有的环境变量 > .env 文件**。Docker 里用 `-e` / `env_file` 注入的值不应该被镜像里残留的 .env 覆盖（12-factor 应用的标准做法）。

## 1.4 全项目最硬核的知识点：import 期"固化"

`configure_hf_cache()` 的 docstring（`agent/bootstrap.py : 76-93`）解释了为什么它必须抢在一切 langchain import 之前：

```python
# agent/bootstrap.py : 76-93（节选）
def configure_hf_cache() -> str:
    """把 ``HF_HOME`` 指向项目内缓存目录；已设置则不覆盖。

    ⚠️ **时序要求**：必须在 ``huggingface_hub`` 被 import 之前调用。
    ``huggingface_hub.constants`` 在 import 期就把 ``HF_HOME`` 读成模块常量，之后再改
    环境变量对它无效 —— 表现是「模型又被下了一遍到用户目录」，不报错、很难查。
    """
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
    value = os.environ["HF_HOME"]
    _warn_if_hf_cache_already_frozen(value)
    return value
```

💡 **什么是"固化成模块常量"**：`huggingface_hub` 这个包在自己的 `constants.py` 里写了一行类似 `HF_HOME = os.getenv("HF_HOME", 默认值)` 的代码。由于 import 会执行模块代码（见 1.1），这行赋值**只在第一次 import 时跑一次**——此后你再改 `os.environ["HF_HOME"]`，它手里那个变量也不会变。所以"先设置环境变量、后 import"是硬性时序，晚一步就全程无效，而且**不报错**。

💡 `os.environ.setdefault(k, v)`：仅当 k 不存在时才写入（等价于"尊重宿主进程已经设置的值"）。

那么"什么时候 import 才算早"？答案写在 `agent/__init__.py : 45-48`：

```python
# agent/__init__.py : 45-48
# 必须先于下面任何 langchain 相关的 import 执行 —— 原因见模块 docstring。
# configure_hf_offline：模型已在缓存时默认离线，省掉每次启动的 hub 联网校验。
configure_hf_cache()
configure_hf_offline()

from .builder import build_agent, build_structured_agent  # noqa: E402  ← 这行往下才碰 langchain
```

`# noqa: E402` 是告诉 lint 工具"这里的 import 不在文件顶部是**故意的**"（E402 = module import not at top of file）。下面 1.5 的报警函数就是为"万一顺序错了"兜底的。

## 1.5 `configure_hf_offline()` —— 三级优先的离线开关

这是解决"embedding 模型明明在本地，每次启动还连 HuggingFace"问题的代码。背景：`HuggingFaceEmbeddings` 按**仓库名**（`BAAI/bge-small-zh-v1.5`）加载模型，即使缓存里有完整权重，默认每次启动仍会向 hub 发 HEAD 请求核对版本——网络不通时白等十几秒。

```python
# agent/bootstrap.py : 96-138（完整逻辑）
def configure_hf_offline() -> str:
    # 优先级 1：进程环境已显式设 HF_HUB_OFFLINE → 原样尊重
    if "HF_HUB_OFFLINE" in os.environ:
        value = os.environ["HF_HUB_OFFLINE"]
        _warn_if_hf_offline_already_frozen(value)
        return value

    # 优先级 2：AGENT_HF_OFFLINE 手动开关（1/true/yes/on vs 0/false/no/off）
    raw = os.getenv("AGENT_HF_OFFLINE", "").strip().lower()
    if raw in _TRUTHY:
        want, reason = True, "AGENT_HF_OFFLINE 手动开启"
    elif raw in _FALSY:
        want, reason = False, "AGENT_HF_OFFLINE 手动关闭"
    elif raw:   # 写了但不认识 → 退回探测，并在 reason 里留证据
        want, reason = _hf_models_cached(), f"AGENT_HF_OFFLINE 值无法识别（{raw!r}），退回自动探测"
    # 优先级 3：自动探测——缓存里已有完整模型就离线，否则保持在线（首次灌库要下载）
    else:
        want, reason = _hf_models_cached(), "自动探测"

    value = "1" if want else "0"
    os.environ["HF_HUB_OFFLINE"] = value
    logger.info("[bootstrap] HF 离线模式=%s（%s）", value, reason)
    _warn_if_hf_offline_already_frozen(value)
    return value
```

配套的探测函数用了一个漂亮的语法：

```python
# agent/bootstrap.py : 141-149
def _hf_models_cached() -> bool:
    """``HF_HOME`` 缓存下是否已有至少一个完整下载的模型快照。"""
    hub = Path(os.environ.get("HF_HOME", str(HF_CACHE_DIR))) / "hub"
    if not hub.is_dir():
        return False
    return any(
        (snapshots := model / "snapshots").is_dir() and any(snapshots.iterdir())
        for model in hub.glob("models--*")
    )
```

💡 **海象运算符 `:=`**（Python 3.8+）：在表达式内部赋值并同时取值。这里 `(snapshots := model / "snapshots")` 避免把 `model / "snapshots"` 写两遍。
💡 **生成器表达式 + `any()`**：`any(x for ...)` 会**短路**——找到第一个满足条件的就返回 True，不会把所有目录扫完。

💡 **`huggingface_hub` 的缓存目录结构**（理解上面 glob 的关键）：

```
.huggingface/hub/
└── models--BAAI--bge-small-zh-v1.5/     ← 仓库名里的 "/" 变成 "--"
    └── snapshots/
        └── <revision哈希>/               ← 里面有 config.json、model.safetensors 等
```

"存在至少一个非空 snapshots 子目录" ≈ "至少完整下载过一个模型"。

报警函数（对付"设得太晚"）：

```python
# agent/bootstrap.py : 152-166
def _warn_if_hf_offline_already_frozen(expected: str) -> None:
    """huggingface_hub 已 import 且固化的离线开关与本次期望值不一致时报警。"""
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is None:      # 还没被 import → 我们的设置一定来得及
        return
    frozen = getattr(constants, "HF_HUB_OFFLINE", None)
    ...
    if bool(frozen) != (expected == "1"):
        logger.warning("[bootstrap] HF_HUB_OFFLINE 设得太晚：...")
```

💡 **`sys.modules`** 是解释器维护的"已 import 模块登记表"（一个 dict）。`sys.modules.get("xxx")` 可以**不触发 import** 地探测某模块是否已被加载——比 `import huggingface_hub.constants` 再 try 优雅得多，因为后者本身就是我们要检测的那件事。

## 1.6 `configure_logging()` 与 `bootstrap()`

```python
# agent/bootstrap.py : 189-202
def configure_logging(level: int | str | None = None, *, force: bool = False) -> None:
    raw = level if level is not None else os.getenv("AGENT_LOG_LEVEL", _DEFAULT_LOG_LEVEL)
    logging.basicConfig(
        level=raw.upper() if isinstance(raw, str) else raw,
        format=os.getenv("AGENT_LOG_FORMAT", _DEFAULT_LOG_FORMAT),
        stream=sys.stderr,
        force=force,
    )
```

💡 Python 标准库日志的入门要点：代码里到处见的 `logger = logging.getLogger(__name__)` 只是"领一个以模块名命名的_logger_"，**级别和输出格式由 root logger 的 `basicConfig` 统一决定**；`stream=sys.stderr` 让日志走错误流，不和 stdout 的业务输出混在一起。

```python
# agent/bootstrap.py : 205-223
def bootstrap(*, with_logging=True, log_level=None, dotenv_path=None) -> None:
    load_env(dotenv_path)        # ① .env → os.environ
    configure_hf_cache()         # ② HF_HOME → 项目内 .huggingface/
    configure_hf_offline()       # ③ 有缓存就默认离线
    if with_logging:
        configure_logging(log_level)  # ④ 日志
```

顺序有讲究：**②③ 必须紧跟 ①**（`AGENT_HF_OFFLINE` 可能写在 .env 里），而整个函数必须在任何 langchain import 前被入口调用——`run_server.py : 24+49` 就是这个模式：先 `from agent import bootstrap`（注意 agent 的 `__init__` 已经抢跑过 ②③），再 `bootstrap(...)` 补上 .env 和日志。

## 1.7 本节踩过的真实坑总结

| 坑 | 症状 | 根因 | 代码里的防线 |
|---|---|---|---|
| HF_HOME 设太晚 | 模型下载到 C 盘用户目录，不报错 | import 期固化 | `agent/__init__.py` 顶部抢跑 + `_warn_if_hf_cache_already_frozen` |
| 每次启动连 HF | 启动卡 10s+ / 断网起不来 | 按仓库名加载必查 revision | `configure_hf_offline` 自动探测 |
| 换模型后一直用旧缓存 | 新模型"下了没用"，还是旧行为 | 离线 = 静默锁定缓存版本 | 临时 `AGENT_HF_OFFLINE=0` 在线拉一次再恢复 |
| .env 值顶掉容器注入值 | 服务器上改 .env 才生效，-e 无效 | load_dotenv 默认不覆盖已有 env | `override=False` 是特性不是 bug |

## 自测问题

1. 为什么 `configure_hf_cache()` 的权威调用点在 `agent/__init__.py` 顶部，而不是逻辑上更贴切的 `agent/rag/embeddings.py`？
2. `_warn_if_hf_offline_already_frozen` 为什么用 `sys.modules.get(...)` 而不是直接 `import huggingface_hub.constants`？
3. 在 `.env` 里写 `HF_HUB_OFFLINE=1` 对"import agent 之后才生效的代码"有用吗？正确做法是什么？

---
上一篇：[[00 项目地图与阅读指南]]｜下一篇：[[02 Agent 核心（llm、tools、builder）]]
