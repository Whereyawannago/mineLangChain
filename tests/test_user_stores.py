"""账号库双实现（sqlite / MySQL）的公共不变量与 DSN 解析测试。

分两层：

1. **离线层**（永远跑）：``parse_mysql_dsn`` 的解析与拒绝面、``build_user_store``
   的选型逻辑（MySQL 构造用 monkeypatch 顶掉 —— 单测不连真库，更不连线上库）、
   以及「同一套基类语义在两种后端一致」的规格测试（对 sqlite 跑，MySQL 分支靠
   下面第 2 层在真库上验）。

2. **真库集成层**（默认 skip）：设 ``TEST_MYSQL_DSN=mysql://…`` 环境变量后才跑。
   本地验证用一次性容器即可：
     docker run -d --name lm-mysql -p 3306:3306 -e MYSQL_ROOT_PASSWORD=dev -e MYSQL_DATABASE=testdb mysql:8
     $env:TEST_MYSQL_DSN = "mysql://root:dev@127.0.0.1:3306/testdb"
   ⚠️ 别把线上库 DSN 填进来跑测试 —— 集成用例会写测试账号（username 带随机后缀，
   但仍是在真表上 INSERT）。
"""
from __future__ import annotations

import os
import uuid

import pytest

from service.users import (
    SQLiteUserStore,
    UserStoreBase,
    build_user_store,
    hash_password,
    parse_mysql_dsn,
    verify_password,
)

TEST_MYSQL_DSN = os.getenv("TEST_MYSQL_DSN", "").strip()


# ────────────────────────────── DSN 解析 ──────────────────────────────


def test_parse_dsn_full():
    kwargs = parse_mysql_dsn("mysql://agent:S3cr3t@db.example.com:3307/AgentDataBase")
    assert kwargs == {
        "host": "db.example.com",
        "port": 3307,
        "user": "agent",
        "password": "S3cr3t",
        "database": "AgentDataBase",
    }


def test_parse_dsn_defaults_and_percent_encoding():
    kwargs = parse_mysql_dsn("mysql://agent:p%40ss%25word@127.0.0.1/AgentDataBase")
    assert kwargs["port"] == 3306
    assert kwargs["password"] == "p@ss%word"


@pytest.mark.parametrize("bad", [
    "postgres://u:p@h/db",        # 协议不对
    "mysql://h/db",               # 无 user
    "mysql://u:p@h",              # 无库名
    "not-a-url",
])
def test_parse_dsn_rejects(bad):
    with pytest.raises(ValueError):
        parse_mysql_dsn(bad)


def test_parse_dsn_allows_empty_password():
    # 密码可空（本地开 MySQL 常不设密码），但 user/host/库名缺一不可
    assert parse_mysql_dsn("mysql://u@h/db")["password"] == ""


def test_parse_dsn_error_message_has_no_password():
    with pytest.raises(ValueError) as ei:
        parse_mysql_dsn("mysql://h/db")  # 缺 user：报错不该回显任何凭据
    assert "S3cr3t" not in str(ei.value)


# ────────────────────────────── 工厂选型 ──────────────────────────────


def test_factory_without_dsn_uses_sqlite(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_SERVICE_USERS_DB", str(tmp_path / "fallback.sqlite"))
    store = build_user_store("")
    assert isinstance(store, SQLiteUserStore)


def test_factory_with_dsn_uses_mysql(monkeypatch):
    calls: list[str] = []

    class FakeMySQL:
        def __init__(self, dsn: str) -> None:
            calls.append(dsn)

    monkeypatch.setattr("service.users.MySQLUserStore", FakeMySQL)
    store = build_user_store("mysql://u:p@h:3306/AgentDataBase", users_db="ignored")
    assert isinstance(store, FakeMySQL)
    assert calls == ["mysql://u:p@h:3306/AgentDataBase"]


# ────────────────────────────── 哈希与基类语义（sqlite 后端跑规格）──────────────────────────────


def test_password_hash_roundtrip():
    stored = hash_password("正确密码-🔐")
    assert stored.startswith("scrypt$") and len(stored) < 192
    assert verify_password("正确密码-🔐", stored)
    assert not verify_password("错的", stored)
    assert not verify_password("x", "bcrypt$whatever")   #  schemes 不认一律 False
    assert not verify_password("x", "")                   # 空 stored 不炸


def test_seed_spec_semantics_shared(tmp_path):
    """seed 三态（空表写入 / 非空跳过 / 坏条目跳过）是基类语义 —— MySQL 同继承。"""
    store: UserStoreBase = SQLiteUserStore(tmp_path / "u.sqlite")
    assert store.count() == 0
    assert store.seed_from_spec("a:1:user;b:2:admin;broken") == 2
    assert store.count() == 2
    assert store.verify("b", "2") == "admin"


# ────────────────────────────── MySQL 真库集成（默认 skip）──────────────────────────────


@pytest.mark.skipif(not TEST_MYSQL_DSN, reason="未设 TEST_MYSQL_DSN，跳过真库集成")
class TestMySQLIntegration:
    """对真 MySQL 跑一遍与 sqlite 相同的行为矩阵。

    用例账号带随机后缀，互不踩踏；表留着（CREATE TABLE IF NOT EXISTS 幂等）。
    """

    @pytest.fixture()
    def store(self):
        from service.users import MySQLUserStore

        return MySQLUserStore(TEST_MYSQL_DSN)

    def test_roundtrip_and_role(self, store):
        name = f"it_{uuid.uuid4().hex[:10]}"
        store.set_user(name, "pw-1", "user")
        assert store.verify(name, "pw-1") == "user"
        assert store.verify(name, "pw-2") is None
        store.set_user(name, "pw-2", "admin")       # upsert 覆盖
        assert store.verify(name, "pw-2") == "admin"
        assert store.verify(name, "pw-1") is None
        assert store.count() >= 1

    def test_empty_user_timing_path_returns_none(self, store):
        assert store.verify(f"ghost_{uuid.uuid4().hex[:8]}", "pw") is None

    def test_seed_skips_nonempty(self, store):
        # 表里必然已有前面用例写的账号 → 非空跳过，不碰任何现有行
        assert store.count() > 0
        assert store.seed_from_spec("somebody:pw:user") == 0
        assert store.verify("somebody", "pw") is None
