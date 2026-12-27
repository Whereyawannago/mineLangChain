"""服务层配置 —— 全部来自环境变量，进程级读一次。

与 agent/bootstrap.py 的分工：bootstrap 管「.env → HF 缓存 → 日志」这类运行时引导，
本模块只管 HTTP 服务自己的开关。

环境变量：
  AGENT_SERVICE_HOST / AGENT_SERVICE_PORT        监听（默认 127.0.0.1:8000）
  AGENT_SERVICE_MAX_CONCURRENCY                  同时在跑的 run 数（默认 1，见下）
  AGENT_SERVICE_QUEUE_TIMEOUT                    抢闸门的排队超时秒（默认 60）
  AGENT_SERVICE_CANCEL_GRACE_SECONDS             断开后等 worker 线程收尾的上限（默认 30）
  AGENT_SERVICE_AUTH_MODE                        dev（默认）| token | jwt
  AGENT_SERVICE_TOKEN                            token 模式的 Bearer 值（必填）
  AGENT_SERVICE_JWT_SECRET                       jwt 模式 HS256 签名密钥（必填）
  AGENT_SERVICE_JWT_EXPIRE_SECONDS               jwt 有效期秒（默认 43200 = 12h）
  AGENT_SERVICE_USERS_DB                         sqlite 账号库路径（缺省 data/users/users.sqlite；配了 DSN 则忽略）
  AGENT_SERVICE_LOGS_DB                          sqlite 会话日志库路径（缺省 data/logs/session_logs.sqlite）
  AGENT_SERVICE_MYSQL_DSN                        MySQL 连接串（mysql://user:pass@host:port/db；为空则用 sqlite）
  AGENT_SERVICE_SEED_USERS                       初始账号 user:pass[:role];...（仅空表写入）
  AGENT_SERVICE_CORS_ORIGINS                     逗号分隔；缺省 *
  AGENT_SERVICE_DEFAULT_USER_ID                  dev 模式兜底 user（默认 local-dev）
  AGENT_SERVICE_ADMIN_USER_IDS                   允许持有 admin 角色的 user 白名单（逗号分隔）
  AGENT_SERVICE_CLIP_CHARS                       事件正文截断长度（默认 2000）

为什么默认并发 1：
  checkpointer / store 是同步 SqliteSaver / SqliteStore（agent/context/short_term.py），
  且全进程共用一条 sqlite 连接（backends.py 的 open_sqlite）。两个请求同时开显式事务会撞
  cannot start a transaction within a transaction —— 那个文件的注释已经记过一次同类坑。
  串行是「一定正确」的默认值。要并发，先换 AsyncSqliteSaver（aiosqlite）或 PostgresSaver，
  再把这个值调大；validate() 会在你跳步时提醒。

注意：串行化只有在「断开也能真正停掉 worker」时才成立 —— 见 runner.py 的取消逻辑。
闸门放出去而 worker 还在跑，等于没有闸门（曾实测到两个 run 同时在跑）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

#: 鉴权模式常量。auth.py 从这里取，不要在别处再写字面量 "dev"/"token"/"jwt"（会漂）。
AUTH_DEV = "dev"
AUTH_TOKEN = "token"
AUTH_JWT = "jwt"

_LOCALHOSTS = ("127.0.0.1", "localhost", "::1")


def _int_env(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


@dataclass(frozen=True)
class ServiceConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    max_concurrency: int = 1
    queue_timeout: int = 60
    cancel_grace_seconds: int = 30
    auth_mode: str = AUTH_DEV
    token: str = ""
    jwt_secret: str = ""
    jwt_expire_seconds: int = 43200
    users_db: str = ""
    logs_db: str = ""
    mysql_dsn: str = ""
    seed_users: str = ""
    cors_origins: tuple[str, ...] = field(default_factory=lambda: ("*",))
    default_user_id: str = "local-dev"
    admin_user_ids: str = ""
    clip_chars: int = 2000

    @classmethod
    def from_env(cls) -> "ServiceConfig":
        raw_origins = os.getenv("AGENT_SERVICE_CORS_ORIGINS")
        origins = (
            tuple(o.strip() for o in raw_origins.split(",") if o.strip())
            if raw_origins
            else ("*",)
        )
        return cls(
            host=(os.getenv("AGENT_SERVICE_HOST") or "127.0.0.1").strip(),
            port=_int_env("AGENT_SERVICE_PORT", 8000),
            max_concurrency=_int_env("AGENT_SERVICE_MAX_CONCURRENCY", 1),
            queue_timeout=_int_env("AGENT_SERVICE_QUEUE_TIMEOUT", 60),
            cancel_grace_seconds=_int_env("AGENT_SERVICE_CANCEL_GRACE_SECONDS", 30),
            auth_mode=(os.getenv("AGENT_SERVICE_AUTH_MODE") or AUTH_DEV).strip().lower(),
            token=(os.getenv("AGENT_SERVICE_TOKEN") or "").strip(),
            jwt_secret=(os.getenv("AGENT_SERVICE_JWT_SECRET") or "").strip(),
            jwt_expire_seconds=_int_env("AGENT_SERVICE_JWT_EXPIRE_SECONDS", 43200),
            users_db=(os.getenv("AGENT_SERVICE_USERS_DB") or "").strip(),
            logs_db=(os.getenv("AGENT_SERVICE_LOGS_DB") or "").strip(),
            mysql_dsn=(os.getenv("AGENT_SERVICE_MYSQL_DSN") or "").strip(),
            seed_users=(os.getenv("AGENT_SERVICE_SEED_USERS") or "").strip(),
            cors_origins=origins,
            default_user_id=(os.getenv("AGENT_SERVICE_DEFAULT_USER_ID") or "local-dev").strip(),
            admin_user_ids=(os.getenv("AGENT_SERVICE_ADMIN_USER_IDS") or "").strip(),
            clip_chars=_int_env("AGENT_SERVICE_CLIP_CHARS", 2000),
        )

    def admin_ids(self) -> frozenset[str]:
        """允许持有 admin 角色的 user_id 集合（空 = 没人能当 admin）。"""
        return frozenset(p.strip() for p in self.admin_user_ids.split(",") if p.strip())

    def validate(self) -> list[str]:
        """返回配置问题清单（空 = 无提醒）。启动时打 WARNING，不直接让进程起不来。"""
        problems: list[str] = []
        if self.auth_mode == AUTH_TOKEN and not self.token:
            problems.append(f"auth_mode={AUTH_TOKEN} 但没配 AGENT_SERVICE_TOKEN：所有请求都会 401。")
        if self.auth_mode == AUTH_JWT and not self.jwt_secret:
            problems.append(
                f"auth_mode={AUTH_JWT} 但没配 AGENT_SERVICE_JWT_SECRET：签发/验签都无法进行。"
                "（启动门会在 assert_supported_auth_mode 直接拒，不会带病上线。）"
            )
        if "*" in self.cors_origins and self.auth_mode == AUTH_JWT:
            problems.append(
                "CORS 为 * 且开了 jwt 鉴权：任意网页都能拿用户浏览器里的 token 跨源发请求。"
                "对外请收敛 AGENT_SERVICE_CORS_ORIGINS。"
            )
        if "*" in self.cors_origins and self.auth_mode == AUTH_TOKEN:
            problems.append(
                "CORS 为 * 且开了 token 鉴权：任意网页都能带着 token 起 run，"
                "token 会泄在浏览器历史里。"
            )
        if "*" in self.cors_origins and self.auth_mode == AUTH_DEV:
            problems.append(
                "CORS 为 * 且 auth_mode=dev：任意网页都能从用户浏览器直接调用本服务并读回内容"
                "（身份只靠 X-User-Id 头，等于没有鉴权）。对外请收敛 AGENT_SERVICE_CORS_ORIGINS。"
            )
        if self.host not in _LOCALHOSTS and self.auth_mode == AUTH_DEV:
            problems.append(
                f"监听 {self.host} 但 auth_mode={AUTH_DEV}：任何人都能靠 X-User-Id 冒充别人。"
                f"对外请设 AGENT_SERVICE_AUTH_MODE={AUTH_TOKEN}。"
            )
        if self.max_concurrency > 1:
            problems.append(
                "max_concurrency>1 而后端仍是同步 SqliteSaver：并发 run 可能撞 sqlite 事务。"
                "确认已换 AsyncSqliteSaver / PostgresSaver 再调大。"
            )
        return problems
