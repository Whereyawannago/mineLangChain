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


class EditedAction(BaseModel):
    """HITL ``type='edit'`` 时提交的修改后工具调用（对齐 LangChain 1.x HumanInTheLoopMiddleware）。"""

    name: str = Field(min_length=1, max_length=128, description="工具名（与 action_request.name 一致）")
    args: dict[str, Any] = Field(description="替换后的完整工具入参")


class Decision(BaseModel):
    """对一条 action_request 的审批决策。"""

    type: DecisionType
    #: type=edit 时给出替换后的完整工具调用（name + args），与
    #: HumanInTheLoopMiddleware._process_decision 的 ``decision["edited_action"]`` 契约一致。
    edited_action: EditedAction | None = None

    @model_validator(mode="after")
    def _edit_needs_edited_action(self) -> "Decision":
        if self.type == "edit":
            if self.edited_action is None or not self.edited_action.args:
                raise ValueError(
                    "type='edit' 必须同时给出 edited_action（含 name 与非空 args）"
                )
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


# ─────────────────────────── 会话状态监控日志 ───────────────────────────


class LogEventItem(BaseModel):
    """单轮执行中的一条关键轨迹事件。"""

    ts_ms: int
    event: str
    summary: str
    detail: dict[str, Any] | None = None


class RunLogItem(BaseModel):
    """单轮（一次 /run、/run/stream 或 /resume）的完整监控记录。"""

    run_id: str
    thread_id: str
    user_id: str
    role: str
    kind: str
    status: str
    started_at: float
    finished_at: float | None = None
    duration_ms: int | None = None
    first_token_ms: int | None = None
    user_input: str = ""
    answer_preview: str = ""
    reasoning_preview: str = ""
    tools_used: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    action_requests: list[dict[str, Any]] = Field(default_factory=list)
    next: list[str] = Field(default_factory=list)
    turn_count: int | None = None
    summarized: bool = False
    error_type: str | None = None
    error_detail: str | None = None
    events: list[LogEventItem] = Field(default_factory=list)


class SessionSummaryItem(BaseModel):
    """按 thread_id 聚合的会话监控概览。"""

    thread_id: str
    user_id: str
    role: str
    status: str
    run_count: int
    error_count: int
    summarized_count: int
    last_run_id: str
    last_started_at: float
    last_finished_at: float | None = None
    last_duration_ms: int | None = None
    last_turn_count: int | None = None
    last_input: str = ""
    last_error_type: str | None = None
    has_pending_interrupt: bool = False
    tools_used: list[str] = Field(default_factory=list)


class LogsSummaryResponse(BaseModel):
    total_sessions: int
    total_runs: int
    running_runs: int
    completed_runs: int
    interrupted_runs: int
    cancelled_runs: int
    error_runs: int
    summarized_runs: int
    avg_duration_ms: int | None = None
    avg_ttft_ms: int | None = None


class SessionsListResponse(BaseModel):
    sessions: list[SessionSummaryItem]


class RunsListResponse(BaseModel):
    runs: list[RunLogItem]


class SessionCheckpointResponse(BaseModel):
    """单个会话的实时 checkpoint 状态 + 历史压缩轨迹。"""

    thread_id: str
    message_count: int
    next: list[str]
    pending_interrupts: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    checkpoints: list[dict[str, Any]]


# ─────────────────────────── 管理平台（仅 admin）───────────────────────────


AdminRole = str


class AdminRoleItem(BaseModel):
    name: str = Field(description="角色标识（小写字母/数字/_/-）")
    display_name: str = Field(description="角色显示名称")
    description: str = ""
    is_builtin: bool = Field(description="是否为系统内置角色（admin / user）")
    all_docs: bool = Field(description="是否允许检索全库 RAG 文档")
    allowed_dirs: list[str] = Field(
        default_factory=list, description="允许访问的相对子目录列表"
    )
    inherits_env_default: bool = Field(
        default=False,
        description="内置 user 角色是否当前跟随 .env 默认白名单目录",
    )
    effective_allowed_dirs: list[str] = Field(
        default_factory=list, description="当前生效的绝对目录路径列表"
    )
    user_count: int = 0
    users: list[str] = Field(default_factory=list)


class AdminRolesListResponse(BaseModel):
    roles: list[AdminRoleItem]
    obsidian_root: str
    available_dirs: list[str]
    env_user_allowed_dirs: list[str]


class AdminCreateRoleRequest(BaseModel):
    name: str = Field(min_length=1, max_length=32)
    display_name: str = Field(min_length=1, max_length=64)
    description: str = Field(default="", max_length=256)
    all_docs: bool = False
    allowed_dirs: list[str] = Field(default_factory=list)


class AdminUpdateRoleRequest(BaseModel):
    display_name: str | None = Field(default=None, min_length=1, max_length=64)
    description: str | None = Field(default=None, max_length=256)
    all_docs: bool | None = None
    allowed_dirs: list[str] | None = None
    reset_to_env_default: bool = False


class AdminUserItem(BaseModel):
    username: str
    role: AdminRole = Field(description="账号表内存储的角色")
    effective_role: AdminRole = Field(description="叠加 AGENT_SERVICE_ADMIN_USER_IDS 白名单后实际生效的角色")
    in_admin_whitelist: bool = Field(description="是否在 AGENT_SERVICE_ADMIN_USER_IDS 白名单内")
    role_display_name: str = ""
    rag_scope_summary: str = ""


class AdminUsersListResponse(BaseModel):
    users: list[AdminUserItem]
    admin_whitelist: list[str]


class AdminCreateUserRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=4, max_length=256)
    role: AdminRole = Field(default="user", min_length=1, max_length=32)


class AdminUpdateUserRequest(BaseModel):
    role: AdminRole | None = Field(default=None, min_length=1, max_length=32)
    password: str | None = Field(default=None, min_length=4, max_length=256)

    @model_validator(mode="after")
    def _need_at_least_one_field(self) -> "AdminUpdateUserRequest":
        if self.role is None and not self.password:
            raise ValueError("role 与 password 至少需要提供一个")
        return self


class AdminDocumentItem(BaseModel):
    source: str
    filename: str
    chunk_count: int
    total_chars: int
    visible_to_user: bool
    visible_roles: list[str] = Field(default_factory=list)
    preview: str = ""


class AdminDocumentsListResponse(BaseModel):
    documents: list[AdminDocumentItem]
    total_docs: int
    total_chunks: int
    obsidian_root: str
    user_allowed_dirs: list[str]


class AdminDocumentChunkItem(BaseModel):
    id: str
    index: int
    content: str
    chars: int


class AdminDocumentChunksResponse(BaseModel):
    source: str
    chunks: list[AdminDocumentChunkItem]


class AdminUpsertDocumentRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=128)
    subdir: str = Field(default="BackEndNote", max_length=256)
    content: str = Field(min_length=1, max_length=500_000)
    save_to_disk: bool = True


class AdminUpsertDocumentResponse(BaseModel):
    source: str
    filename: str
    chunk_count: int
    total_chars: int
    visible_to_user: bool
    saved_to_disk: bool


class AdminDeleteDocumentResponse(BaseModel):
    source: str
    deleted_chunks: int
