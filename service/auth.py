"""身份解析 —— HTTP 头 → UserContext。

铁律（见 agent/context/identity.py 顶部注释、README「生产化」一节）：
user_id / thread_id / role 三者都必须来自**鉴权后的请求上下文**，不能是模块级常量
（早期 ``USER_ID = "demo-user"`` 的坑：所有用户共用一份偏好），也不能每次随机 uuid
（重启即失忆）。因此：

  * 身份只从 HTTP 头解析，**请求体一律不参与** —— body 里能填 user_id 就等于把鉴权层
    交给了客户端（曾实测：header 写 alice、body 写 mallory，agent 拿到的是 mallory）。
  * admin 是特权角色（acl.py 里 admin 放行全集），必须在 AGENT_SERVICE_ADMIN_USER_IDS
    白名单内才生效，否则降为 user。越权的成本应该是「配置一个真 admin 身份」，
    而不是「在 header 里换个写法」。
  * 操作已有 thread（resume / 读状态 / 删会话）必须校验归属，否则靠猜 thread_id
    就能读写别人的短期记忆 —— 里面可能装着上一轮检索到的私有笔记。

两种模式：
  dev    身份取 X-User-Id / X-Role 头，缺省回落 AGENT_SERVICE_DEFAULT_USER_ID。
         只适合本机 / 内网调试：客户端说自己是谁就是谁。
  token  必须带 Authorization: Bearer <AGENT_SERVICE_TOKEN>。通过后 X-User-Id 表示
         「代谁办事」（网关代传终端用户），但角色仍受白名单约束。

接真实用户体系（OAuth / JWT / 网关头签名）时，只改 resolve_identity() 一处。
"""
from __future__ import annotations

import hmac
import logging

from fastapi import HTTPException, Request

from agent.context import ROLE_ADMIN, ROLE_USER, VALID_ROLES, Role, UserContext, new_thread_id

from .config import AUTH_DEV, AUTH_TOKEN, ServiceConfig

logger = logging.getLogger(__name__)


class Identity:
    """鉴权层给出的身份（不含 thread —— thread 是会话维度，另行派生）。"""

    __slots__ = ("user_id", "role")

    def __init__(self, user_id: str, role: Role) -> None:
        self.user_id = user_id
        self.role = role

    def __repr__(self) -> str:  # 便于日志与断言
        return f"Identity(user_id={self.user_id!r}, role={self.role!r})"


def assert_supported_auth_mode(cfg: ServiceConfig) -> None:
    """启动即失败：auth_mode 拼错不该等到第一个请求进来才 500。"""
    if cfg.auth_mode not in (AUTH_DEV, AUTH_TOKEN):
        raise RuntimeError(
            f"AGENT_SERVICE_AUTH_MODE={cfg.auth_mode!r} 不支持，"
            f"只能是 {AUTH_DEV!r} 或 {AUTH_TOKEN!r}"
        )


def resolve_identity(request: Request, cfg: ServiceConfig) -> Identity:
    """从请求头解析身份。鉴权失败抛 401；角色越权静默降级并记 WARNING。"""
    headers = request.headers

    if cfg.auth_mode == AUTH_TOKEN:
        auth_header = headers.get("Authorization", "")
        expected = f"Bearer {cfg.token}"
        # compare_digest：普通 != 会因短路比较泄漏 token 长度/前缀信息
        if not cfg.token or not hmac.compare_digest(auth_header, expected):
            raise HTTPException(status_code=401, detail="缺少或错误的 Authorization Bearer token")

    user_id = (headers.get("X-User-Id") or cfg.default_user_id).strip() or cfg.default_user_id
    role = (headers.get("X-Role") or "").strip().lower()

    if role not in VALID_ROLES:
        if role:
            logger.warning("[auth] 非法角色 %r 回落为 %r", role, ROLE_USER)
        role = ROLE_USER
    elif role == ROLE_ADMIN and user_id not in cfg.admin_ids():
        logger.warning("[auth] user=%s 请求 admin 但不在白名单，降为 user", user_id)
        role = ROLE_USER

    return Identity(user_id=user_id, role=role)


def build_context(request: Request, cfg: ServiceConfig, *, session_id: str | None) -> UserContext:
    """新会话 / 续会话：thread_id = ``<user_id>:<session>``，同一 user+session 稳定复用。

    客户端只给 session_id（自己那侧的会话标识），**不给 thread_id** —— thread_id 由服务端
    用鉴权后的 user_id 拼出来，这样它在结构上就不可能指向别人的会话。
    """
    identity = resolve_identity(request, cfg)
    return UserContext(
        user_id=identity.user_id,
        thread_id=new_thread_id(identity.user_id, session_id),
        role=identity.role,
    )


def context_for_thread(request: Request, cfg: ServiceConfig, *, thread_id: str) -> UserContext:
    """操作已有 thread 前校验归属：前缀必须是 ``<当前 user_id>:``，否则 403。

    不校验的话，除了能读别人的对话，还会造出「user_id 与 thread_id 不匹配」的
    UserContext：短期记忆读的是别人的 thread，长期记忆却写进自己的命名空间，
    ACL 又按自己的 role 过滤 —— 三个维度错位，静默污染两个租户的数据。
    """
    identity = resolve_identity(request, cfg)
    if not thread_id.startswith(f"{identity.user_id}:") or thread_id == f"{identity.user_id}:":
        logger.warning(
            "[auth] 拒绝跨用户访问 thread=%r（当前身份 user=%s）", thread_id, identity.user_id
        )
        raise HTTPException(status_code=403, detail="thread_id 与当前身份不匹配，拒绝访问该会话")
    return UserContext(user_id=identity.user_id, thread_id=thread_id, role=identity.role)
