"""模型调用上限中间件（Model call limit）

防止 agent 进入死循环或单轮消耗过多模型调用。

官方文档：
    https://docs.langchain.com/oss/python/langchain/middleware/built-in
"""

from langchain.agents.middleware import ModelCallLimitMiddleware


def make_model_call_limit_middleware() -> ModelCallLimitMiddleware:
    """构造一个 ModelCallLimitMiddleware 实例。

    - run_limit:      单次 invoke/stream 内允许的模型调用次数（防单轮死循环）
    - thread_limit:   同一 thread_id 跨多轮累计允许的模型调用次数（必须大于 run_limit，
                      否则 run_limit 永远无法生效、且会话很快触顶）
    - exit_behavior:  "end" 表示超过限制时温和结束（不抛异常），
                      对话会拿到一条提示信息然后退出当前轮
    """
    return ModelCallLimitMiddleware(
        run_limit=10,
        thread_limit=100,
        exit_behavior="end",
    )