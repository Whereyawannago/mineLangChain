"""service —— 把 agent 包成 HTTP + SSE 服务。

与 CLI 入口（main.py / demos）的关系：两者都是**入口脚本**，都必须先 ``bootstrap()``
再 ``build_agent()``（约定见 agent/bootstrap.py）。本包不引入第二套装配逻辑，只是换一种
「谁来驱动 agent.stream」的方式，并把 main.py 里靠 ``input()`` 实现的 HITL 换成
「interrupt 事件下发 + POST /resume 回填」。

对外只需::

    from service import create_app, ServiceConfig
    app = create_app()

启动：``uv run python run_server.py``；接口文档 ``http://127.0.0.1:8000/docs``。

⚠️ import 本包会连带 import agent（经 .app），首次约几十秒（torch / langchain）。
   测试请走 ``create_app(cfg, agent=fake)`` 注入假 agent，避免真打模型。
"""

from .app import create_app
from .config import ServiceConfig

__all__ = ["create_app", "ServiceConfig"]
