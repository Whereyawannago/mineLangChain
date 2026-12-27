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
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import urllib.parse
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from agent.context import (
    DEFAULT_OBSIDIAN_ROOT,
    ROLE_ADMIN,
    ROLE_USER,
    Role,
    is_valid_role_name,
    user_allowed_dirs,
)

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

_SAFE_DIR_SEGMENT_RE = re.compile(r"^[^\\/:*?\"<>|]+$")

#: 内置角色默认元数据（表初始化时幂等写入；运行期可编辑展示名/描述与 user 目录）
_BUILTIN_ROLE_SEEDS: tuple[tuple[str, str, str, bool, str], ...] = (
    (
        ROLE_ADMIN,
        "管理员",
        "系统内置管理员角色，拥有全库 RAG 文档访问与管理平台权限（需同时在 ADMIN 白名单中生效）",
        True,
        "[]",
    ),
    (
        ROLE_USER,
        "普通用户",
        "系统内置普通用户角色，默认仅可检索白名单目录文档",
        False,
        "",  # 空串哨兵：跟随环境变量 AGENT_USER_ALLOWED_DIRS / AGENT_USER_ALLOWED_DIRS_RELATIVE
    ),
)


class RoleInUseError(ValueError):
    """尝试删除仍有账号绑定的角色时抛出，供 HTTP 层映射为 409。"""


@dataclass(frozen=True)
class RoleRecord:
    """持久化角色定义。"""

    name: str
    display_name: str
    description: str = ""
    all_docs: bool = False
    #: None 仅用于未手动覆写的内置 user 角色，表示动态跟随 .env 默认目录；
    #: 其余情况为相对知识库根的子目录列表（空 tuple 表示无可见目录）。
    allowed_dirs: tuple[str, ...] | None = ()

    @property
    def is_builtin(self) -> bool:
        return self.name in (ROLE_ADMIN, ROLE_USER)

    @property
    def inherits_env_default(self) -> bool:
        return self.name == ROLE_USER and not self.all_docs and self.allowed_dirs is None


def _obsidian_root() -> Path:
    raw = (os.getenv("AGENT_OBSIDIAN_ROOT") or DEFAULT_OBSIDIAN_ROOT).strip()
    return Path(raw).expanduser().resolve()


def sanitize_role_dirs(dirs: Iterable[str]) -> tuple[str, ...]:
    """校验并规范化角色允许访问的相对子目录清单（禁止绝对路径与 .. 穿越）。"""
    seen: set[str] = set()
    result: list[str] = []
    for raw in dirs:
        cleaned = str(raw or "").strip().replace("\\", "/")
        if not cleaned or cleaned == ".":
            continue
        if cleaned.startswith("/") or re.match(r"^[A-Za-z]:", cleaned):
            raise ValueError(f"目录 {raw!r} 必须是相对知识库根的子目录，不能包含盘符或前导斜杠")
        parts: list[str] = []
        for seg in cleaned.split("/"):
            seg = seg.strip()
            if not seg or seg == ".":
                continue
            if seg == ".." or not _SAFE_DIR_SEGMENT_RE.match(seg):
                raise ValueError(f"目录 {raw!r} 包含非法路径段 {seg!r}")
            parts.append(seg)
        if not parts:
            continue
        norm = "/".join(parts)
        key = norm.lower() if os.name == "nt" else norm
        if key not in seen:
            seen.add(key)
            result.append(norm)
    return tuple(result)


def _decode_allowed_dirs(name: str, raw_json: str) -> tuple[str, ...] | None:
    text = (raw_json or "").strip()
    if not text:
        return None if name == ROLE_USER else ()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None if name == ROLE_USER else ()
    if not isinstance(parsed, list):
        return None if name == ROLE_USER else ()
    return tuple(str(x).strip() for x in parsed if str(x).strip())


def role_effective_paths(rec: RoleRecord) -> tuple[Path, ...]:
    """将角色定义解析为运行期绝对路径白名单（all_docs=True 时返回空 tuple，调用方按全库放行）。"""
    if rec.name == ROLE_ADMIN or rec.all_docs:
        return ()
    if rec.allowed_dirs is None:
        return user_allowed_dirs()
    root = _obsidian_root()
    return tuple((root / d).resolve() for d in rec.allowed_dirs)


def resolve_role_acl(
    store: "UserStoreBase | None", role_name: str
) -> tuple[bool, tuple[str, ...] | None]:
    """根据当前角色与存储库解析 (role_all_docs, role_allowed_paths) 供 UserContext 使用。

    返回值约定（与 agent/context/identity.py 一致）：
      - (True, None)  → 全库 RAG 放行（admin 或 all_docs=True 的角色）
      - (False, None) → 沿用环境变量默认白名单（未注入 store 的 user，或内置 user 未手动覆盖）
      - (False, (...)) → 精确使用该绝对路径白名单（空 tuple = fail-closed 拒绝全部）
    """
    if role_name == ROLE_ADMIN:
        return True, None
    if store is None:
        return (False, None) if role_name == ROLE_USER else (False, ())
    rec = store.get_role(role_name)
    if rec is None:
        return False, ()
    if rec.all_docs:
        return True, None
    if rec.allowed_dirs is None:
        return False, None
    paths = role_effective_paths(rec)
    return False, tuple(str(p) for p in paths)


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
    """账号与角色存储基类。子类实现底层原语，行为矩阵在基类共享。"""

    def _ensure_builtin_roles(self) -> None:
        """幂等写入内置角色 admin / user，已有记录不覆盖。"""
        for name, display_name, description, all_docs, allowed_json in _BUILTIN_ROLE_SEEDS:
            if self._fetch_role(name) is None:
                self._upsert_role(name, display_name, description, all_docs, allowed_json)

    # ── 角色管理 ──

    def list_roles(self) -> list[RoleRecord]:
        """返回全部角色（内置 admin / user 排在最前，自定义角色按标识升序）。"""
        rows = self._list_all_roles()
        records = [
            RoleRecord(
                name=name,
                display_name=display_name or name,
                description=description or "",
                all_docs=bool(all_docs),
                allowed_dirs=_decode_allowed_dirs(name, allowed_json),
            )
            for name, display_name, description, all_docs, allowed_json in rows
        ]
        order = {ROLE_ADMIN: 0, ROLE_USER: 1}
        records.sort(key=lambda r: (order.get(r.name, 2), r.name))
        return records

    def get_role(self, name: str) -> RoleRecord | None:
        key = (name or "").strip().lower()
        if not key:
            return None
        row = self._fetch_role(key)
        if row is None:
            return None
        r_name, display_name, description, all_docs, allowed_json = row
        return RoleRecord(
            name=r_name,
            display_name=display_name or r_name,
            description=description or "",
            all_docs=bool(all_docs),
            allowed_dirs=_decode_allowed_dirs(r_name, allowed_json),
        )

    def role_exists(self, name: str) -> bool:
        return self.get_role(name) is not None

    def role_names(self) -> frozenset[str]:
        return frozenset(r.name for r in self.list_roles())

    def create_role(
        self,
        name: str,
        *,
        display_name: str,
        description: str = "",
        all_docs: bool = False,
        allowed_dirs: Iterable[str] = (),
    ) -> RoleRecord:
        key = (name or "").strip().lower()
        if not is_valid_role_name(key):
            raise ValueError(
                f"角色标识 {name!r} 非法（须以小写字母开头，仅含小写字母/数字/_/-，最长 32 字符）"
            )
        label = (display_name or "").strip()
        if not label:
            raise ValueError("角色显示名称不能为空")
        desc = (description or "").strip()
        clean_dirs = () if all_docs else sanitize_role_dirs(allowed_dirs)
        self._upsert_role(key, label, desc, bool(all_docs), json.dumps(list(clean_dirs), ensure_ascii=False))
        rec = self.get_role(key)
        assert rec is not None
        return rec

    def update_role_def(
        self,
        name: str,
        *,
        display_name: str | None = None,
        description: str | None = None,
        all_docs: bool | None = None,
        allowed_dirs: Iterable[str] | None = None,
        reset_to_env_default: bool = False,
    ) -> RoleRecord | None:
        key = (name or "").strip().lower()
        existing = self.get_role(key)
        if existing is None:
            return None

        next_label = existing.display_name if display_name is None else display_name.strip()
        if not next_label:
            raise ValueError("角色显示名称不能为空")
        next_desc = existing.description if description is None else description.strip()
        next_all_docs = existing.all_docs if all_docs is None else bool(all_docs)

        if key == ROLE_ADMIN and not next_all_docs:
            raise ValueError("内置 admin 角色必须保持全库文档可见")

        if reset_to_env_default:
            if key != ROLE_USER:
                raise ValueError("仅内置 user 角色支持恢复跟随环境变量默认目录")
            next_all_docs = False
            next_json = ""
        elif next_all_docs:
            next_json = "[]"
        elif allowed_dirs is not None:
            clean_dirs = sanitize_role_dirs(allowed_dirs)
            next_json = json.dumps(list(clean_dirs), ensure_ascii=False)
        elif existing.allowed_dirs is None:
            next_json = ""
        else:
            next_json = json.dumps(list(existing.allowed_dirs), ensure_ascii=False)

        self._upsert_role(key, next_label, next_desc, next_all_docs, next_json)
        return self.get_role(key)

    def delete_role(self, name: str) -> bool:
        key = (name or "").strip().lower()
        if not key:
            return False
        if key in (ROLE_ADMIN, ROLE_USER):
            raise ValueError(f"系统内置角色 {key!r} 不可删除")
        if not self.role_exists(key):
            return False
        in_use = self._count_users_by_role(key)
        if in_use > 0:
            raise RoleInUseError(
                f"仍有 {in_use} 个账号正在使用角色 {key!r}，请先在「账号管理」修改这些账号的角色后再删除"
            )
        return self._delete_role(key)

    def users_by_role(self) -> dict[str, list[str]]:
        """按角色分组返回全部用户名（每组内升序）。"""
        grouped: dict[str, list[str]] = {}
        for username, role in self.list_users():
            grouped.setdefault(role, []).append(username)
        return grouped

    # ── 账号管理 ──

    def count(self) -> int:
        return int(self._count())

    def user_exists(self, username: str) -> bool:
        name = username.strip()
        return bool(name) and self._fetch(name) is not None

    def list_users(self) -> list[tuple[str, Role]]:
        """返回全部账号 [(username, role), ...]，按用户名升序排列。"""
        out: list[tuple[str, Role]] = []
        valid = self.role_names()
        for username, role in self._list_all():
            r = role.strip().lower()
            normalized: Role = r if r in valid else ROLE_USER
            out.append((username, normalized))
        return out

    def set_user(self, username: str, password: str, role: str = ROLE_USER) -> None:
        """创建或覆盖一个账号（测试 / 运维手动建号用）。未注册角色直接拒。"""
        name = username.strip()
        if not name or ":" in name or ";" in name:
            raise ValueError(f"用户名 {username!r} 非法（不能为空或含 : ;）")
        role_key = (role or "").strip().lower()
        if not self.role_exists(role_key):
            raise ValueError(f"角色 {role!r} 不存在，请先在角色管理中创建该角色")
        self._upsert(name, hash_password(password), role_key)

    def update_role(self, username: str, role: str) -> bool:
        """仅更新已有账号的角色（不动密码哈希）。不存在返回 False。"""
        name = username.strip()
        if not name:
            return False
        role_key = (role or "").strip().lower()
        if not self.role_exists(role_key):
            raise ValueError(f"角色 {role!r} 不存在，请先在角色管理中创建该角色")
        return self._update_role(name, role_key)

    def delete_user(self, username: str) -> bool:
        """删除账号。不存在返回 False。"""
        name = username.strip()
        if not name:
            return False
        return self._delete(name)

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

    @abstractmethod
    def _list_all(self) -> list[tuple[str, str]]:
        """返回 [(username, role), ...]，按 username 升序。"""

    @abstractmethod
    def _update_role(self, username: str, role: str) -> bool:
        """仅更新角色，返回是否命中已有行。"""

    @abstractmethod
    def _delete(self, username: str) -> bool:
        """删除指定用户名，返回是否命中已有行。"""

    @abstractmethod
    def _count_users_by_role(self, role: str) -> int:
        """统计指定角色下的账号数量。"""

    @abstractmethod
    def _list_all_roles(self) -> list[tuple[str, str, str, int, str]]:
        """返回 [(name, display_name, description, all_docs, allowed_dirs_json), ...]。"""

    @abstractmethod
    def _fetch_role(self, name: str) -> tuple[str, str, str, int, str] | None:
        """返回单条角色记录，不存在返回 None。"""

    @abstractmethod
    def _upsert_role(
        self, name: str, display_name: str, description: str, all_docs: bool, allowed_dirs_json: str
    ) -> None:
        """插入或更新角色记录。"""

    @abstractmethod
    def _delete_role(self, name: str) -> bool:
        """删除角色记录，返回是否命中已有行。"""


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
        self._execute(
            "CREATE TABLE IF NOT EXISTS roles ("
            "name TEXT PRIMARY KEY, "
            "display_name TEXT NOT NULL, "
            "description TEXT NOT NULL DEFAULT '', "
            "all_docs INTEGER NOT NULL DEFAULT 0, "
            "allowed_dirs_json TEXT NOT NULL DEFAULT '[]')"
        )
        self._ensure_builtin_roles()

    def _execute(self, sql: str, params: tuple = ()) -> list[tuple]:
        # Python sqlite3 的 `with sqlite3.connect(...) as conn:` 只管提交/回滚，**不会关闭连接**；
        # 必须套一层 contextlib.closing，避免每次查询泄漏连接句柄（Windows 上还会遗留文件锁）。
        with self._lock, contextlib.closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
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

    def _list_all(self) -> list[tuple[str, str]]:
        rows = self._execute("SELECT username, role FROM users ORDER BY username ASC")
        return [(str(r[0]), str(r[1])) for r in rows]

    def _update_role(self, username: str, role: str) -> bool:
        with self._lock, contextlib.closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                cur = conn.execute(
                    "UPDATE users SET role = ? WHERE username = ?", (role, username)
                )
                return cur.rowcount > 0

    def _delete(self, username: str) -> bool:
        with self._lock, contextlib.closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                cur = conn.execute("DELETE FROM users WHERE username = ?", (username,))
                return cur.rowcount > 0

    def _count_users_by_role(self, role: str) -> int:
        return int(self._execute("SELECT COUNT(*) FROM users WHERE role = ?", (role,))[0][0])

    def _list_all_roles(self) -> list[tuple[str, str, str, int, str]]:
        rows = self._execute(
            "SELECT name, display_name, description, all_docs, allowed_dirs_json "
            "FROM roles ORDER BY name ASC"
        )
        return [(str(r[0]), str(r[1]), str(r[2]), int(r[3]), str(r[4])) for r in rows]

    def _fetch_role(self, name: str) -> tuple[str, str, str, int, str] | None:
        rows = self._execute(
            "SELECT name, display_name, description, all_docs, allowed_dirs_json "
            "FROM roles WHERE name = ?",
            (name,),
        )
        if not rows:
            return None
        r = rows[0]
        return (str(r[0]), str(r[1]), str(r[2]), int(r[3]), str(r[4]))

    def _upsert_role(
        self, name: str, display_name: str, description: str, all_docs: bool, allowed_dirs_json: str
    ) -> None:
        self._execute(
            "INSERT INTO roles(name, display_name, description, all_docs, allowed_dirs_json) "
            "VALUES(?, ?, ?, ?, ?) "
            "ON CONFLICT(name) DO UPDATE SET "
            "display_name=excluded.display_name, "
            "description=excluded.description, "
            "all_docs=excluded.all_docs, "
            "allowed_dirs_json=excluded.allowed_dirs_json",
            (name, display_name, description, 1 if all_docs else 0, allowed_dirs_json),
        )

    def _delete_role(self, name: str) -> bool:
        with self._lock, contextlib.closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                cur = conn.execute("DELETE FROM roles WHERE name = ?", (name,))
                return cur.rowcount > 0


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
        "  role          VARCHAR(32)  NOT NULL,"
        "  PRIMARY KEY (username)"
        ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4"
    )
    _ROLES_DDL = (
        "CREATE TABLE IF NOT EXISTS roles ("
        "  name              VARCHAR(32)  NOT NULL,"
        "  display_name      VARCHAR(64)  NOT NULL,"
        "  description       VARCHAR(256) NOT NULL DEFAULT '',"
        "  all_docs          TINYINT(1)   NOT NULL DEFAULT 0,"
        "  allowed_dirs_json TEXT         NOT NULL,"
        "  PRIMARY KEY (name)"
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
            cur.execute(self._ROLES_DDL)
        self._ensure_builtin_roles()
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

    def _list_all(self) -> list[tuple[str, str]]:
        with self._cursor() as cur:
            cur.execute("SELECT username, role FROM users ORDER BY username ASC")
            rows = cur.fetchall()
        return [(str(r[0]), str(r[1])) for r in rows]

    def _update_role(self, username: str, role: str) -> bool:
        with self._cursor() as cur:
            cur.execute("UPDATE users SET role = %s WHERE username = %s", (role, username))
            return bool(cur.rowcount)

    def _delete(self, username: str) -> bool:
        with self._cursor() as cur:
            cur.execute("DELETE FROM users WHERE username = %s", (username,))
            return bool(cur.rowcount)

    def _count_users_by_role(self, role: str) -> int:
        with self._cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM users WHERE role = %s", (role,))
            return int(cur.fetchone()[0])

    def _list_all_roles(self) -> list[tuple[str, str, str, int, str]]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT name, display_name, description, all_docs, allowed_dirs_json "
                "FROM roles ORDER BY name ASC"
            )
            rows = cur.fetchall()
        return [(str(r[0]), str(r[1]), str(r[2]), int(r[3]), str(r[4])) for r in rows]

    def _fetch_role(self, name: str) -> tuple[str, str, str, int, str] | None:
        with self._cursor() as cur:
            cur.execute(
                "SELECT name, display_name, description, all_docs, allowed_dirs_json "
                "FROM roles WHERE name = %s",
                (name,),
            )
            r = cur.fetchone()
        return (str(r[0]), str(r[1]), str(r[2]), int(r[3]), str(r[4])) if r else None

    def _upsert_role(
        self, name: str, display_name: str, description: str, all_docs: bool, allowed_dirs_json: str
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO roles(name, display_name, description, all_docs, allowed_dirs_json) "
                "VALUES(%s, %s, %s, %s, %s) "
                "ON DUPLICATE KEY UPDATE "
                "display_name=VALUES(display_name), "
                "description=VALUES(description), "
                "all_docs=VALUES(all_docs), "
                "allowed_dirs_json=VALUES(allowed_dirs_json)",
                (name, display_name, description, 1 if all_docs else 0, allowed_dirs_json),
            )

    def _delete_role(self, name: str) -> bool:
        with self._cursor() as cur:
            cur.execute("DELETE FROM roles WHERE name = %s", (name,))
            return bool(cur.rowcount)


# ────────────────────────────── 工厂 ──────────────────────────────


def build_user_store(mysql_dsn: str = "", users_db: str = "") -> UserStoreBase:
    """DSN 优先：配了 → MySQL；没配 → sqlite（``users_db`` 指定路径，缺省 data/users/）。"""
    dsn = (mysql_dsn or "").strip()
    if dsn:
        return MySQLUserStore(dsn)
    path = Path(users_db).expanduser().resolve() if (users_db or "").strip() else default_users_db()
    return SQLiteUserStore(path)
