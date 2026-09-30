"""用户账号存储 —— sqlite / MySQL 双实现 + 标准库 scrypt 密码哈希。

选型开关：配了 ``AGENT_SERVICE_MYSQL_DSN`` 就用 MySQL（线上 AgentDataBase 库），
缺省回落本机 sqlite 文件。**两环境各自建表 + 各自 seed，不做数据同步** ——
账号表是持续写入的业务状态，整体覆盖会把本地测试账号带上线、把线上运行期
建的账号冲掉（结构与种子进 git，数据留在各环境）。

设计决策（都有理由，别顺手改）：

1. **抽象成 UserStoreBase 三原语**（``_fetch`` / ``_upsert`` / ``_count``），
   verify / set_user / seed 的语义在基类实现一次 —— 两种后端的行为矩阵
   （时间均衡化、seed 仅空表、非法角色拒绝）必须严格一致，复制两份迟早漂移。
   service/app.py 只依赖基类接口，换库不动上层。

2. **密码哈希用 hashlib.scrypt**（标准库），不引 passlib/bcrypt。
   格式 ``scrypt$N$r$p$salt_hex$hash_hex``（~113 字符），每用户随机 salt，
   验证走 hmac.compare_digest。用户不存在时也跑一次同参数假验证，抹平
   「用户名错 / 密码错」的时间差。哈希与存储引擎无关，sqlite ↔ MySQL 可直接搬。

3. **sqlite 不与 checkpoints/store 共库**（默认 ``data/users/users.sqlite``）：
   登录写在 FastAPI 线程池，对话 worker 独占主 checkpointer 连接，共库会重演
   「cannot start a transaction within a transaction」。MySQL 无此约束（外部服务，
   各连接独立），所以 MySQL 形态用**每操作短连接 + autocommit**——登录 QPS 极低，
   犯不着连接池，还天然免疫 wait_timeout 掐断空闲长连接。

4. **role 存在账号表里，登录时签进 JWT**（见 auth.make_access_token）。
   角色判定的唯一事实源在服务端；token 只是声明的载体，验签不过一切作废。

seed 约定：``AGENT_SERVICE_SEED_USERS`` 格式 ``用户名:密码:角色;用户名2:密码2``
（角色缺省 user），**仅当表为空时写入**。限制：用户名/密码不得含 ``:`` 与 ``;``。
"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import logging
import os
import secrets
import sqlite3
import threading
import urllib.parse
from abc import ABC, abstractmethod
from pathlib import Path

from agent.context import ROLE_ADMIN, ROLE_USER, Role

logger = logging.getLogger(__name__)

#: 仓库根（service/users.py → 上一级）。默认库路径基于它，与 data/memory 同惯例。
_REPO_ROOT = Path(__file__).resolve().parents[1]

#: scrypt 参数。N=2**14 → 每哈希 ~16MB 内存、本机几十毫秒，登录场景够用。
_SCRYPT_N = 2 ** 14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
#: 显式给 maxmem，否则 OpenSSL 默认值（32MB 量级）在不同发行版上行为不一致。
_SCRYPT_MAXMEM = 64 * 1024 * 1024

_DUMMY_SALT = b"\x00" * 16  # 用户名不存在时跑一次假验证，抹平时间差


def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
        maxmem=_SCRYPT_MAXMEM,
    )


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = _scrypt(password, salt)
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """恒定时间比较。格式不符（含 stored 为空）一律 False。"""
    try:
        scheme, n, r, p, salt_hex, digest_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        digest = hashlib.scrypt(
            password.encode("utf-8"),
            salt=bytes.fromhex(salt_hex),
            n=int(n), r=int(r), p=int(p),
            dklen=len(bytes.fromhex(digest_hex)),
            maxmem=_SCRYPT_MAXMEM,
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest.hex(), digest_hex)


# ────────────────────────────── 基类：语义只写一遍 ──────────────────────────────


class UserStoreBase(ABC):
    """账号存储基类。子类只需实现三个存储原语，行为矩阵在基类共享。"""

    def count(self) -> int:
        return int(self._count())

    def set_user(self, username: str, password: str, role: str = ROLE_USER) -> None:
        """创建或覆盖一个账号（测试 / 运维手动建号用）。非法角色直接拒。"""
        name = username.strip()
        if not name or ":" in name or ";" in name:
            raise ValueError(f"用户名 {username!r} 非法（不能为空或含 : ;）")
        if role not in (ROLE_USER, ROLE_ADMIN):
            raise ValueError(f"角色 {role!r} 非法，只能是 {ROLE_USER!r} 或 {ROLE_ADMIN!r}")
        self._upsert(name, hash_password(password), role)

    def verify(self, username: str, password: str) -> Role | None:
        """验证通过返回该账号的角色，失败返回 None（调用方负责回统一 401）。"""
        row = self._fetch(username.strip())
        if row is None:
            # 假验证一次：让「无此用户」与「密码错」耗时接近（时间侧信道）
            _scrypt(password or "", _DUMMY_SALT)
            return None
        stored_hash, role = row
        return role if verify_password(password, stored_hash) else None

    def seed_from_spec(self, spec: str) -> int:
        """按 ``user:pass:role;...`` 写入初始账号；**表非空直接跳过**（返回 0）。

        单条格式错误只记 WARNING 跳过，不因一条坏配置挡住整个启动。
        """
        if not spec.strip():
            return 0
        if self.count() > 0:
            logger.info("[users] 账号表非空，跳过 seed（%d 条）", len(spec.split(";")))
            return 0
        seeded = 0
        for entry in spec.split(";"):
            entry = entry.strip()
            if not entry:
                continue
            parts = entry.split(":")
            if len(parts) not in (2, 3):
                logger.warning("[users] seed 条目格式错误（需 user:pass[:role]），跳过：%r", entry)
                continue
            username, password = parts[0], parts[1]
            role = parts[2] if len(parts) == 3 else ROLE_USER
            try:
                self.set_user(username, password, role)
                seeded += 1
            except ValueError as exc:
                logger.warning("[users] seed 条目非法，跳过：%s", exc)
        if seeded:
            logger.info("[users] 已写入 %d 个 seed 账号", seeded)
        return seeded

    # ── 子类实现的原语 ──

    @abstractmethod
    def _fetch(self, username: str) -> tuple[str, str] | None:
        """返回 (password_hash, role)；无此用户返回 None。"""

    @abstractmethod
    def _upsert(self, username: str, password_hash: str, role: str) -> None:
        """插入或覆盖一条账号记录（username 为主键）。"""

    @abstractmethod
    def _count(self) -> int:
        """表内账号总数。"""


# ────────────────────────────── sqlite 实现 ──────────────────────────────


def default_users_db() -> Path:
    """sqlite 回落路径；``AGENT_SERVICE_USERS_DB`` 可覆盖（容器里挂到 data/ 下持久化）。"""
    raw = (os.getenv("AGENT_SERVICE_USERS_DB") or "").strip()
    return Path(raw).expanduser().resolve() if raw else _REPO_ROOT / "data" / "users" / "users.sqlite"


class SQLiteUserStore(UserStoreBase):
    """users 表（username PK, password_hash, role）的本地 sqlite 实现。

    线程安全：内部一把锁串行化所有读写 + 每操作短连接（理由见模块 docstring 第 3 条）。
    """

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._execute(
            "CREATE TABLE IF NOT EXISTS users ("
            "username TEXT PRIMARY KEY, password_hash TEXT NOT NULL, role TEXT NOT NULL)"
        )

    def _execute(self, sql: str, params: tuple = ()) -> list[tuple]:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            return conn.execute(sql, params).fetchall()

    def _fetch(self, username: str) -> tuple[str, str] | None:
        rows = self._execute(
            "SELECT password_hash, role FROM users WHERE username = ?", (username,)
        )
        return (rows[0][0], rows[0][1]) if rows else None

    def _upsert(self, username: str, password_hash: str, role: str) -> None:
        self._execute(
            "INSERT INTO users(username, password_hash, role) VALUES(?, ?, ?) "
            "ON CONFLICT(username) DO UPDATE SET password_hash=excluded.password_hash, "
            "role=excluded.role",
            (username, password_hash, role),
        )

    def _count(self) -> int:
        return self._execute("SELECT COUNT(*) FROM users")[0][0]


# ────────────────────────────── MySQL 实现 ──────────────────────────────


def parse_mysql_dsn(dsn: str) -> dict:
    """``mysql://user:password@host:port/database`` → pymysql.connect kwargs。

    user / password 里的特殊字符（@ : / % 等）须 percent-encode；错误消息
    **永远不回显 DSN 原文**（里面是密码）。
    """
    parsed = urllib.parse.urlparse(dsn.strip())
    if parsed.scheme != "mysql":
        raise ValueError("AGENT_SERVICE_MYSQL_DSN 必须以 mysql:// 开头")
    if not parsed.hostname or not parsed.username:
        raise ValueError("AGENT_SERVICE_MYSQL_DSN 缺 host 或 user（格式 mysql://user:pass@host:port/db）")
    database = parsed.path.lstrip("/")
    if not database:
        raise ValueError("AGENT_SERVICE_MYSQL_DSN 缺库名（例如 …/AgentDataBase）")
    return {
        "host": parsed.hostname,
        "port": parsed.port or 3306,
        "user": urllib.parse.unquote(parsed.username),
        "password": urllib.parse.unquote(parsed.password or ""),
        "database": database,
    }


class MySQLUserStore(UserStoreBase):
    """线上形态：直接连 MySQL（如服务器上的 AgentDataBase 库）。

    - 每操作短连接 + autocommit：登录 QPS 极低，连接池是负资产（还怕 wait_timeout）；
    - 建表启动时自动执行（CREATE TABLE IF NOT EXISTS），库本身和 DSN 账号要提前建好；
    - 连接失败**启动即抛**（配了 DSN 连不上是部署事故，不能静默回落 sqlite ——
      那会造成「线上两套账号表」的鬼故事）。
    """

    #: 与 sqlite 的表同名同列，data/ 卷里的 sqlite 账号随时可搬（重跑 seed 或直接导数）。
    _DDL = (
        "CREATE TABLE IF NOT EXISTS users ("
        "  username      VARCHAR(64)  NOT NULL,"
        "  password_hash VARCHAR(192) NOT NULL,"
        "  role          VARCHAR(16)  NOT NULL,"
        "  PRIMARY KEY (username)"
        ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4"
    )

    def __init__(self, dsn: str) -> None:
        try:
            import pymysql  # noqa: F401  —— 只有真用 MySQL 时才要求驱动在场
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("使用 MySQL 账号库需要 pymysql（uv sync 后即可）") from exc
        self._dsn = dsn
        self._kwargs = parse_mysql_dsn(dsn)
        with self._cursor() as cur:
            cur.execute(self._DDL)
        logger.info("[users] MySQL 账号库就绪：%s:%s/%s",
                    self._kwargs["host"], self._kwargs["port"], self._kwargs["database"])

    @contextlib.contextmanager
    def _cursor(self):
        import pymysql

        # 自己管生命周期：pymysql 的 Cursor 不提供上下文协议，且连接必须显式 close
        conn = pymysql.connect(
            charset="utf8mb4", autocommit=True, connect_timeout=5, read_timeout=10,
            **self._kwargs,
        )
        try:
            yield conn.cursor()
        finally:
            conn.close()

    def _fetch(self, username: str) -> tuple[str, str] | None:
        with self._cursor() as cur:
            cur.execute(
                "SELECT password_hash, role FROM users WHERE username = %s", (username,)
            )
            row = cur.fetchone()
        return (row[0], row[1]) if row else None

    def _upsert(self, username: str, password_hash: str, role: str) -> None:
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO users(username, password_hash, role) VALUES(%s, %s, %s) "
                "ON DUPLICATE KEY UPDATE password_hash=VALUES(password_hash), role=VALUES(role)",
                (username, password_hash, role),
            )

    def _count(self) -> int:
        with self._cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM users")
            return int(cur.fetchone()[0])


# ────────────────────────────── 工厂 ──────────────────────────────


def build_user_store(mysql_dsn: str = "", users_db: str = "") -> UserStoreBase:
    """DSN 优先：配了 → MySQL；没配 → sqlite（``users_db`` 指定路径，缺省 data/users/）。"""
    dsn = (mysql_dsn or "").strip()
    if dsn:
        return MySQLUserStore(dsn)
    path = Path(users_db).expanduser().resolve() if (users_db or "").strip() else default_users_db()
    return SQLiteUserStore(path)
