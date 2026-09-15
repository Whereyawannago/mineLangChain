"""服务入口 —— 与 main.py（CLI REPL）并列的第二个入口脚本。

    uv run python run_server.py
    uv run python run_server.py --host 0.0.0.0 --port 8000
    uv run python run_server.py --reload            # 开发模式（改代码自动重启）
    uv run python run_server.py --log-level DEBUG

和 main.py 一样，第一件正事是 bootstrap()：agent 包 import 时不再偷偷 load_dotenv
（见 agent/bootstrap.py），ANTHROPIC_API_KEY 全靠这一步才进得去 os.environ。
（lifespan 里还会再调一次，bootstrap 是幂等的。）

⚠️ 不要加 --workers：agent 是进程内编译的（checkpointer/store 单例 + BM25 内存索引 +
   torch 模型），多 worker = 多份 sqlite 连接、每份几百 MB 内存，且并发写会撞锁。
   要横向扩容先把记忆后端换成 PostgresSaver / PostgresStore。
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import replace

from agent import bootstrap

logger = logging.getLogger(__name__)


def _force_utf8_stdio() -> None:
    """Windows 终端默认 GBK，日志里的中文和 ✓/⚠ 会变成乱码甚至抛 UnicodeEncodeError。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:  # 被重定向到某些包装对象时可能没有这个方法
            reconfigure(encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="mineLangChain HTTP/SSE 服务")
    parser.add_argument("--host", default=None, help="监听地址（默认读 AGENT_SERVICE_HOST）")
    parser.add_argument("--port", type=int, default=None, help="监听端口（默认读 AGENT_SERVICE_PORT）")
    parser.add_argument("--concurrency", type=int, default=None,
                        help="并发 run 数；后端仍是同步 sqlite 时保持 1")
    parser.add_argument("--reload", action="store_true", help="开发模式：改代码自动重启")
    parser.add_argument("--log-level", default=None,
                        help="日志级别（DEBUG/INFO/WARNING/ERROR），缺省读 AGENT_LOG_LEVEL")
    args = parser.parse_args()

    _force_utf8_stdio()
    bootstrap(log_level=args.log_level)

    import uvicorn

    from service.config import ServiceConfig

    cfg = ServiceConfig.from_env()
    cfg = replace(
        cfg,
        host=args.host or cfg.host,
        port=args.port or cfg.port,
        max_concurrency=args.concurrency or cfg.max_concurrency,
    )
    # 必须把覆盖写回环境变量：下面用的是 import 字符串 + factory=True，
    # uvicorn（尤其 --reload 时）会在子进程里重新调 create_app() 并从 env 读一遍配置，
    # 只改本地 cfg 的话 --concurrency 会被静默丢掉。
    # host/port 同理：不写回的话 create_app 里的日志会打默认值 8000，
    # 而实际监听的是 --port 指定的端口（实测过，日志与事实不一致）。
    os.environ["AGENT_SERVICE_HOST"] = cfg.host
    os.environ["AGENT_SERVICE_PORT"] = str(cfg.port)
    os.environ["AGENT_SERVICE_MAX_CONCURRENCY"] = str(cfg.max_concurrency)
    for problem in cfg.validate():
        logger.warning("[run_server] 配置提醒：%s", problem)

    logger.info(
        "[run_server] http://%s:%d auth=%s concurrency=%d reload=%s",
        cfg.host, cfg.port, cfg.auth_mode, cfg.max_concurrency, args.reload,
    )
    # 传 import 字符串 + factory=True：--reload 需要能重新 import；
    # 顺带保证「构造 app」这件事发生在 uvicorn 的事件循环里。
    uvicorn.run(
        "service:create_app",
        factory=True,
        host=cfg.host,
        port=cfg.port,
        reload=args.reload,
        log_level=(args.log_level or "info").lower(),
    )


if __name__ == "__main__":
    main()
