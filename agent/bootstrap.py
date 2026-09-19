"""运行时引导（bootstrap）—— 把「import 即配置」的隐式副作用收敛成显式、幂等的调用。

为什么要单独一个模块：
    早期版本在 ``agent/__init__.py`` 顶层直接 ``load_dotenv()`` + ``os.environ.setdefault(...)``，
    于是「导入 agent 包」这个动作会偷偷改全局环境：
      - 测试无法隔离环境变量（import 顺序决定结果，monkeypatch.setenv 可能被覆盖）；
      - 被别的进程当库复用时，宿主进程的 os.environ 被意外写入；
      - 配置来源不可见（HF_HOME 到底是谁设的？）。

现在的约定：
    - **入口脚本**（main.py / demos/* / evals/*）在最开头显式调用一次 :func:`bootstrap`；
    - **库内部**只读 ``os.environ``，不写；
    - 唯一例外是 :func:`configure_hf_cache` / :func:`configure_hf_offline`：``HF_HOME`` 与
      ``HF_HUB_OFFLINE`` 必须在 ``huggingface_hub`` 被 import **之前**生效（它在 import 期
      就把这两个环境变量固化成模块常量）。而
      ``langchain_core`` 会顺手把 ``transformers → huggingface_hub`` 拖进来，所以这两个
      调用被放在 ``agent/__init__.py`` 的最前面 —— 那里是本包任何 langchain import
      之前的最后一个时机。除此之外，import 期不写任何环境变量。

公开 API：
    PROJECT_ROOT, HF_CACHE_DIR, ENV_FILE   # 路径常量
    load_env()                             # 加载 .env（幂等）
    configure_hf_cache()                   # HF_HOME 指向项目内（幂等）
    configure_hf_offline()                 # 模型已有缓存时默认离线，跳过 hub 联网校验（幂等）
    configure_logging()                    # 统一日志级别 / 格式（幂等）
    bootstrap()                            # 上面四件事一把梭（幂等）
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

#: 项目根目录（本文件在 agent/ 下，所以 parent.parent）
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
#: HuggingFace 模型缓存目录（已在 .gitignore 里，不占 C 盘）
HF_CACHE_DIR: Path = PROJECT_ROOT / ".huggingface"
#: 默认 .env 位置
ENV_FILE: Path = PROJECT_ROOT / ".env"

_DEFAULT_LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s | %(message)s"
_DEFAULT_LOG_LEVEL = "INFO"

#: AGENT_HF_OFFLINE 手动开关的取值域（大小写不敏感）；不设置 = 自动探测
_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


def load_env(dotenv_path: str | Path | None = None, *, override: bool = False) -> bool:
    """把 .env 加载进 ``os.environ``。

    Args:
        dotenv_path: 显式指定 .env 路径；缺省用项目根的 ``.env``。
        override:    True 时 .env 里的值覆盖已存在的环境变量。默认 False ——
                     让「进程环境 > .env 文件」，符合 12-factor 习惯（容器里
                     用 -e 传的值不该被仓库里的 .env 悄悄改掉）。

    Returns:
        是否真的找到并加载了文件。找不到不算错误（CI / 容器里本来就没有 .env）。
    """
    path = Path(dotenv_path) if dotenv_path else ENV_FILE
    if not path.is_file():
        logger.debug("[bootstrap] .env 不存在，跳过：%s", path)
        return False
    load_dotenv(path, override=override)
    logger.debug("[bootstrap] 已加载 .env：%s", path)
    return True


def configure_hf_cache() -> str:
    """把 ``HF_HOME`` 指向项目内缓存目录；已设置则不覆盖。

    ⚠️ **时序要求**：必须在 ``huggingface_hub`` 被 import 之前调用。
    ``huggingface_hub.constants`` 在 import 期就把 ``HF_HOME`` 读成模块常量，之后再改
    环境变量对它无效 —— 表现是「模型又被下了一遍到用户目录」，不报错、很难查。

    所以本包的权威调用点在 ``agent/__init__.py`` 顶部（任何 langchain import 之前），
    而不是 ``agent/rag/embeddings.py`` —— 走到那里时 ``langchain_core`` 早已把
    ``transformers → huggingface_hub`` 拖进来了。

    Returns:
        生效的 ``HF_HOME`` 值。
    """
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
    value = os.environ["HF_HOME"]
    _warn_if_hf_cache_already_frozen(value)
    return value


def configure_hf_offline() -> str:
    """决定 ``huggingface_hub`` 是否离线运行；返回生效的 ``HF_HUB_OFFLINE`` 值。

    背景：``HuggingFaceEmbeddings`` 按**仓库名**（而非本地路径）加载模型，即使
    ``.huggingface/`` 缓存里已有完整权重，默认每次进程启动仍会向 hub 发 HEAD 请求
    核对 revision —— 网络慢/不通时白白卡十几秒。离线模式直接跳过这步。

    优先级（高 → 低）：
      1. 进程环境已显式设 ``HF_HUB_OFFLINE``  —— 原样尊重，不覆盖；
      2. ``AGENT_HF_OFFLINE=1/0``             —— 手动开关（可在 .env 里配，前提是
         入口脚本在任何 langchain import 前调用了 ``bootstrap()``，见下方时序警告）；
      3. 自动探测：项目缓存（``HF_HOME`` 下 ``hub/models--*/snapshots``）已有
         完整模型快照 → 离线；没有 → 保持在线，让首次灌库 / 新机器仍能下载模型。

    ⚠️ **时序要求与 ``HF_HOME`` 相同**：``huggingface_hub.constants`` 在 import 期就固化
    ``HF_HUB_OFFLINE``，之后再改环境变量无效。权威调用点在 ``agent/__init__.py`` 顶部。

    ⚠️ **离线 = 静默锁定缓存版本**：升级或新增 embedding 模型时，先临时设
    ``AGENT_HF_OFFLINE=0``（或进程环境 ``HF_HUB_OFFLINE=0``）在线拉一次新权重，再恢复离线。

    Returns:
        生效的 ``HF_HUB_OFFLINE`` 值（"1" / "0"）。
    """
    if "HF_HUB_OFFLINE" in os.environ:
        value = os.environ["HF_HUB_OFFLINE"]
        _warn_if_hf_offline_already_frozen(value)
        return value

    raw = os.getenv("AGENT_HF_OFFLINE", "").strip().lower()
    if raw in _TRUTHY:
        want, reason = True, "AGENT_HF_OFFLINE 手动开启"
    elif raw in _FALSY:
        want, reason = False, "AGENT_HF_OFFLINE 手动关闭"
    elif raw:
        want, reason = _hf_models_cached(), f"AGENT_HF_OFFLINE 值无法识别（{raw!r}），退回自动探测"
    else:
        want, reason = _hf_models_cached(), "自动探测"

    value = "1" if want else "0"
    os.environ["HF_HUB_OFFLINE"] = value
    logger.info("[bootstrap] HF 离线模式=%s（%s）", value, reason)
    _warn_if_hf_offline_already_frozen(value)
    return value


def _hf_models_cached() -> bool:
    """``HF_HOME`` 缓存下是否已有至少一个完整下载的模型快照。"""
    hub = Path(os.environ.get("HF_HOME", str(HF_CACHE_DIR))) / "hub"
    if not hub.is_dir():
        return False
    return any(
        (snapshots := model / "snapshots").is_dir() and any(snapshots.iterdir())
        for model in hub.glob("models--*")
    )


def _warn_if_hf_offline_already_frozen(expected: str) -> None:
    """huggingface_hub 已 import 且固化的离线开关与本次期望值不一致时报警。"""
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is None:
        return
    frozen = getattr(constants, "HF_HUB_OFFLINE", None)
    if frozen is None:
        return
    if bool(frozen) != (expected == "1"):
        logger.warning(
            "[bootstrap] HF_HUB_OFFLINE 设得太晚：huggingface_hub 已把离线模式固化为 %s，"
            "环境变量里的 %s 不会生效。请在 import agent 之前设置 HF_HUB_OFFLINE / "
            "AGENT_HF_OFFLINE。",
            frozen, expected,
        )


def _warn_if_hf_cache_already_frozen(expected: str) -> None:
    """huggingface_hub 已经 import 过、且固化下来的缓存根跟我们要的不一致时报警。"""
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is None:
        return
    raw = getattr(constants, "HF_HOME", None)
    if not raw:
        return
    try:
        if Path(raw) == Path(expected):
            return
    except (OSError, ValueError):
        return
    logger.warning(
        "[bootstrap] HF_HOME 设得太晚：huggingface_hub 已把缓存根固化为 %s，"
        "环境变量里的 %s 不会生效。请在 import agent 之前设置 HF_HOME。",
        raw, expected,
    )


def configure_logging(level: int | str | None = None, *, force: bool = False) -> None:
    """配置根 logger 的级别与格式（幂等：root 已有 handler 时默认不动）。

    Args:
        level: 显式级别；缺省读 ``AGENT_LOG_LEVEL``，再缺省 ``INFO``。
        force: True 时清掉已有 handler 重配（重复 bootstrap / 测试场景）。
    """
    raw = level if level is not None else os.getenv("AGENT_LOG_LEVEL", _DEFAULT_LOG_LEVEL)
    logging.basicConfig(
        level=raw.upper() if isinstance(raw, str) else raw,
        format=os.getenv("AGENT_LOG_FORMAT", _DEFAULT_LOG_FORMAT),
        stream=sys.stderr,
        force=force,
    )


def bootstrap(
    *,
    with_logging: bool = True,
    log_level: int | str | None = None,
    dotenv_path: str | Path | None = None,
) -> None:
    """入口脚本统一引导：.env → HF 缓存 → 日志。可重复调用，幂等。

    典型用法::

        from agent.bootstrap import bootstrap
        bootstrap()                      # main.py / demos / evals 的第一行
    """
    load_env(dotenv_path)
    configure_hf_cache()
    configure_hf_offline()
    if with_logging:
        configure_logging(log_level)
    logger.debug("[bootstrap] done (project_root=%s)", PROJECT_ROOT)
