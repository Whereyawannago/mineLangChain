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

三种模式：
  dev    身份取 X-User-Id / X-Role 头，缺省回落 AGENT_SERVICE_DEFAULT_USER_ID。
         只适合本机 / 内网调试：客户端说自己是谁就是谁。
  token  必须带 Authorization: Bearer <AGENT_SERVICE_TOKEN>。通过后 X-User-Id 表示
         「代谁办事」（网关代传终端用户），但角色仍受白名单约束。
  jwt    必须带 Authorization: Bearer <登录签发的 JWT>（POST /api/login 换取）。
         user_id / role 都出自**验签通过的 claims**，客户端无法自报身份；
         admin 仍叠加 AGENT_SERVICE_ADMIN_USER_IDS 白名单（token 里写 admin 不算）。

已知边界（内网学习项目的务实取舍，对外注册系统上线前必须补）：
  * /api/login 无限流 / 无失败锁定 —— 密码可被暴破，靠强密码 + 网络层收敛兑；
  * JWT 签发即不可撤回（改密码 / 删号到 exp 前仍有效），12h 短有效期是缓解。

接真实用户体系（OAuth / 第三方 JWT / 网关头签名）时，只改 resolve_identity() 一处。
"""
from __future__ import annotations

import hmac
import logging
import time
from typing import TYPE_CHECKING

import jwt as pyjwt
from fastapi import HTTPException, Request

from agent.context import ROLE_ADMIN, ROLE_USER, VALID_ROLES, Role, UserContext, new_thread_id

from .config import AUTH_DEV, AUTH_JWT, AUTH_TOKEN, ServiceConfig
from .users import resolve_role_acl

if TYPE_CHECKING:
    from .users import UserStoreBase

logger = logging.getLogger(__name__)

#: 只接受显式登记的签名算法；绝不给 HS256 以外的算法留门（alg=none 那类攻击）。
_JWT_ALGORITHMS = ["HS256"]


class Identity:
    """鉴权层给出的身份（不含 thread —— thread 是会话维度，另行派生）。"""

    __slots__ = ("user_id", "role")

    def __init__(self, user_id: str, role: Role) -> None:
        self.user_id = user_id
        self.role = role

    def __repr__(self) -> str:  # 便于日志与断言
        return f"Identity(user_id={self.user_id!r}, role={self.role!r})"


def assert_supported_auth_mode(cfg: ServiceConfig) -> None:
    """启动即失败：auth_mode 拼错 / jwt 模式缺密钥，都不该等到第一个请求进来才 500。"""
    if cfg.auth_mode not in (AUTH_DEV, AUTH_TOKEN, AUTH_JWT):
        raise RuntimeError(
            f"AGENT_SERVICE_AUTH_MODE={cfg.auth_mode!r} 不支持，"
            f"只能是 {AUTH_DEV!r} / {AUTH_TOKEN!r} / {AUTH_JWT!r}"
        )
    # jwt 模式缺密钥是「签发必错、验签必过不了」的双重故障，fail-closed 拒启。
    if cfg.auth_mode == AUTH_JWT and not cfg.jwt_secret:
        raise RuntimeError(f"auth_mode={AUTH_JWT!r} 必须配置 AGENT_SERVICE_JWT_SECRET")


def make_access_token(cfg: ServiceConfig, *, user_id: str, role: Role) -> tuple[str, int]:
    """登录成功后签发 JWT。返回 (token, 有效期秒)；role 必须是已过白名单校验的值。"""
    now = int(time.time())
    payload = {"sub": user_id, "role": role, "iat": now, "exp": now + cfg.jwt_expire_seconds}
    token = pyjwt.encode(payload, cfg.jwt_secret, algorithm="HS256")
    # pyjwt 2 返回 str，但类型标注宽容，回源码防拼接差异
    return str(token), cfg.jwt_expire_seconds


def _bearer_value(request: Request) -> str:
    auth_header = request.headers.get("Authorization", "")
    return auth_header[7:].strip() if auth_header.startswith("Bearer ") else ""


def resolve_identity(
    request: Request,
    cfg: ServiceConfig,
    *,
    user_store: "UserStoreBase | None" = None,
) -> Identity:
    """从请求解析身份。鉴权失败抛 401；角色越权静默降级并记 WARNING。"""
    headers = request.headers

    if cfg.auth_mode == AUTH_TOKEN:
        # compare_digest：普通 != 会因短路比较泄漏 token 长度/前缀信息
        if not cfg.token or not hmac.compare_digest(request.headers.get("Authorization", ""),
                                                    f"Bearer {cfg.token}"):
            raise HTTPException(status_code=401, detail="缺少或错误的 Authorization Bearer token")
        user_id = (headers.get("X-User-Id") or cfg.default_user_id).strip() or cfg.default_user_id
        role = (headers.get("X-Role") or "").strip().lower()
    elif cfg.auth_mode == AUTH_JWT:
        # 身份只出自验签通过的 claims —— X-User-Id / X-Role 头在本模式下完全不被读取。
        token = _bearer_value(request)
        if not token:
            raise HTTPException(status_code=401, detail="缺少 Authorization Bearer <jwt>")
        try:
            claims = pyjwt.decode(token, cfg.jwt_secret, algorithms=_JWT_ALGORITHMS)
        except pyjwt.PyJWTError:
            # 过期/签名错/格式非法统一 401，不回细分原因（不给探活者信息）
            raise HTTPException(status_code=401, detail="token 无效或已过期，请重新登录") from None
        user_id = str(claims.get("sub") or "").strip()
        if not user_id:
            raise HTTPException(status_code=401, detail="token 缺少 sub 声明")
        role = str(claims.get("role") or "").strip().lower()
    else:  # AUTH_DEV
        user_id = (headers.get("X-User-Id") or cfg.default_user_id).strip() or cfg.default_user_id
        role = (headers.get("X-Role") or "").strip().lower()

    valid_roles = user_store.role_names() if user_store is not None else frozenset(VALID_ROLES)
    if role not in valid_roles:
        if role:
            logger.warning("[auth] 非法角色 %r 回落为 %r", role, ROLE_USER)
        role = ROLE_USER
    elif role == ROLE_ADMIN and user_id not in cfg.admin_ids():
        logger.warning("[auth] user=%s 请求 admin 但不在白名单，降为 user", user_id)
        role = ROLE_USER

    return Identity(user_id=user_id, role=role)


def build_context(
    request: Request,
    cfg: ServiceConfig,
    *,
    session_id: str | None,
    user_store: "UserStoreBase | None" = None,
) -> UserContext:
    """新会话 / 续会话：thread_id = ``<user_id>:<session>``，同一 user+session 稳定复用。

    客户端只给 session_id（自己那侧的会话标识），**不给 thread_id** —— thread_id 由服务端
    用鉴权后的 user_id 拼出来，这样它在结构上就不可能指向别人的会话。
    jwt 模式下 user_id 出自 token claims，这个派生因此链到了登录体系上。
    """
    identity = resolve_identity(request, cfg, user_store=user_store)
    all_docs, allowed_paths = resolve_role_acl(user_store, identity.role)
    return UserContext(
        user_id=identity.user_id,
        thread_id=new_thread_id(identity.user_id, session_id),
        role=identity.role,
        role_all_docs=all_docs,
        role_allowed_paths=allowed_paths,
    )


def context_for_thread(
    request: Request,
    cfg: ServiceConfig,
    *,
    thread_id: str,
    user_store: "UserStoreBase | None" = None,
) -> UserContext:
    """操作已有 thread 前校验归属：前缀必须是 ``<当前 user_id>:``，否则 403。

    不校验的话，除了能读别人的对话，还会造出「user_id 与 thread_id 不匹配」的
    UserContext：短期记忆读的是别人的 thread，长期记忆却写进自己的命名空间，
    ACL 又按自己的 role 过滤 —— 三个维度错位，静默污染两个租户的数据。
    """
    identity = resolve_identity(request, cfg, user_store=user_store)
    if not thread_id.startswith(f"{identity.user_id}:") or thread_id == f"{identity.user_id}:":
        logger.warning(
            "[auth] 拒绝跨用户访问 thread=%r（当前身份 user=%s）", thread_id, identity.user_id
        )
        raise HTTPException(status_code=403, detail="thread_id 与当前身份不匹配，拒绝访问该会话")
    all_docs, allowed_paths = resolve_role_acl(user_store, identity.role)
    return UserContext(
        user_id=identity.user_id,
        thread_id=thread_id,
        role=identity.role,
        role_all_docs=all_docs,
        role_allowed_paths=allowed_paths,
    )
