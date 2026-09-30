"""HTTP 边界的数据模型 —— 对前端而言这就是协议，改字段名要走版本，别悄悄改。

一条安全约束写在这里而不是路由里：**请求体不含任何身份字段**。
曾有 ``user_id`` / ``role`` 两个字段，路由用 ``body.user_id or identity.user_id`` 合并，
结果是任何客户端都能在 body 里冒充他人（实测通过）。身份只能出自 service/auth.py。
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: HITL 决策类型，取值必须与 HumanInTheLoopMiddleware 的 allowed_decisions 一致
#: （见 agent/middleware/human_in_the_loop.py）
DecisionType = Literal["approve", "edit", "reject"]

#: 输入长度上限。agent/llm.py 只约束了输出 max_tokens；输入不设限等于把成本和
#: 上下文炸裂的风险交给客户端（实测 5 万字符照收）。
MAX_MESSAGE_CHARS = 8000


class ChatRequest(BaseModel):
    """POST /run 与 POST /run/stream 的请求体。"""

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS, description="用户消息")
    #: 客户端那侧的会话标识；缺省 = 新会话（服务端随机）。
    #: thread_id 由服务端按 `<user_id>:<session_id>` 派生，客户端无法指定别人的 thread。
    session_id: str | None = Field(default=None, max_length=128)
    #: 额外下发 state_update 事件、并在 token 事件里带上模型名（排查用）
    debug_stream: bool = False


class LoginRequest(BaseModel):
    """POST /api/login 的请求体。全服务唯一允许在 body 里带“身份相关字段”的端点
    —— 这里是**凭据**而不是身份：身份（user_id/role）只出现在响应里签好的 token 中。"""

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class LoginResponse(BaseModel):
    token: str = Field(description="HS256 签名的 JWT，后续请求放 Authorization: Bearer")
    user_id: str
    role: str = Field(description="服务端账号表给出的角色（已过 admin 白名单）")
    expires_in: int = Field(description="token 有效期秒数")


class MeResponse(BaseModel):
    """GET /api/me —— 前端刷新页面后用 token 恢复会话身份。"""

    user_id: str
    role: str
    auth_mode: str


class Decision(BaseModel):
    """对一条 action_request 的审批决策。"""

    type: DecisionType
    #: type=edit 时给出替换后的完整工具入参
    args: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _edit_needs_args(self) -> "Decision":
        # main.py 的 _prompt_for_hitl 也是这个约定：edit 必须带 args，
        # 否则中间件拿到空入参会在 worker 里炸，而客户端只看到一条脱敏错误。
        if self.type == "edit" and not self.args:
            raise ValueError("type='edit' 必须同时给出 args（替换后的完整工具入参）")
        return self


class ResumeRequest(BaseModel):
    """POST /resume 的请求体 —— 恢复被 HITL 中断的会话。"""

    thread_id: str = Field(min_length=3, max_length=256, description="被中断的 thread_id")
    #: 顺序必须与 interrupt 事件里的 action_requests 一致 —— LangGraph 按位置配对，
    #: 少给一个会抛错（这里不替它兜，宁可在 error 事件里暴露出来）
    decisions: list[Decision] = Field(min_length=1)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    memory_backend: str
    model: str
    agent_ready: Literal[True]
    auth_mode: str
    max_concurrency: int


class ThreadStateResponse(BaseModel):
    thread_id: str
    user_id: str
    role: str
    message_count: int
    next: list[str]
    pending_interrupts: list[dict[str, Any]]
    messages: list[dict[str, Any]]


class ThreadHistoryResponse(BaseModel):
    thread_id: str
    checkpoints: list[dict[str, Any]]


class RunResponse(BaseModel):
    """POST /run 的非流式响应。失败时不走这个模型 —— 直接返回 500 + JSON 体。"""

    # 内部 final 事件会多带 cancelled/next 等字段；未知键忽略而不是 500
    model_config = ConfigDict(extra="ignore")

    thread_id: str
    run_id: str | None = None
    answer: str = ""
    turn_count: int | None = None
    tools_used: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    interrupted: bool = False
    action_requests: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None
