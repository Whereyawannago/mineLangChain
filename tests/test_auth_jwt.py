"""jwt 鉴权模式与登录体系的协议/不变量测试（service/auth.py + service/users.py + app 端点）。

与 test_service.py 同一套打法：假 agent + tmp_path 账号库，全程离线毫秒级。
每条断言对应 jwt 链路的一个必须成立的事实：

  * 身份只出自**验签通过的 claims**，X-User-Id / X-Role 头在 jwt 下完全失效；
  * admin 是「账号表角色 ∧ 白名单」两道门的与，签发时就定死，伪造 token 没用；
  * 登录失败不区分用户名/密码错误（防枚举）；
  * 未鉴权端点只有 /api/login —— /api/me 及全部对话端点在坏 token 下一律 401；
  * thread 归属校验（403）在 jwt 下与 dev/token 同样生效（回归，不是新功能）。
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path

import jwt as pyjwt
import pytest
from fastapi.testclient import TestClient

from service import create_app
from service.auth import make_access_token
from service.config import ServiceConfig
from service.users import SQLiteUserStore
from tests.test_service import FakeAgent, parse_sse, payload_of

JWT_SECRET = "unit-test-secret-do-not-reuse-0123456789"


def make_jwt_cfg(tmp_path: Path, **overrides) -> ServiceConfig:
    base = dict(
        host="127.0.0.1",
        port=8000,
        max_concurrency=1,
        queue_timeout=5,
        cancel_grace_seconds=5,
        auth_mode="jwt",
        token="",
        jwt_secret=JWT_SECRET,
        jwt_expire_seconds=3600,
        users_db="",       # 注入 store 时不会被用到
        mysql_dsn="",
        seed_users="",
        cors_origins=("*",),
        default_user_id="local-dev",
        admin_user_ids="boss",   # 白名单只放行 boss
        clip_chars=2000,
    )
    base.update(overrides)
    return ServiceConfig(**base)


@contextmanager
def jwt_client(tmp_path: Path, *, users: dict[str, tuple[str, str]] | None = None, **cfg_overrides):
    """users: {username: (password, role)}，直接写进注入的 tmp 账号库（绕过 seed 语义）。"""
    store = SQLiteUserStore(tmp_path / "users.sqlite")
    for name, (pw, role) in (users or {}).items():
        store.set_user(name, pw, role)
    fake = FakeAgent()
    app = create_app(make_jwt_cfg(tmp_path, **cfg_overrides), agent=fake, user_store=store)
    with TestClient(app) as client:
        yield client, fake, store


def login(client: TestClient, username: str, password: str) -> dict:
    resp = client.post("/api/login", json={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()


# ────────────────────────────── 账号库 ──────────────────────────────


def test_store_verify_and_role(tmp_path):
    store = SQLiteUserStore(tmp_path / "u.sqlite")
    store.set_user("alice", "pw-a", "user")
    assert store.verify("alice", "pw-a") == "user"
    assert store.verify("alice", "wrong") is None       # 密码错
    assert store.verify("nobody", "pw") is None          # 假验证路径也得回 None
    assert store.verify(" alice ", "pw-a") == "user"     # 用户名两侧空白被 strip
    with pytest.raises(ValueError):
        store.set_user("bad:name", "pw")                 # 与 seed 分隔符冲突
    with pytest.raises(ValueError):
        store.set_user("ok", "pw", "superuser")          # 非法角色直接拒


def test_seed_only_when_empty_and_skips_bad_entries(tmp_path):
    store = SQLiteUserStore(tmp_path / "u.sqlite")
    n = store.seed_from_spec("alice:pw-a:user; boss:pw-b:admin; broken-entry; x:y:z:owner")
    assert n == 2                                     # 后两条格式错误只 warn 不抛
    # 运行期改过密码后「重启」（再 seed）不得覆盖
    store.set_user("alice", "new-pw", "user")
    assert store.seed_from_spec("alice:pw-a:user") == 0
    assert store.verify("alice", "new-pw") == "user"
    assert store.verify("alice", "pw-a") is None


# ────────────────────────────── /api/login ──────────────────────────────


def test_login_success_claims_and_whitelist_at_issue(tmp_path):
    """admin 必须同时满足「账号表 role=admin」∧「在白名单」。签发时定死。"""
    users = {"alice": ("pw-a", "user"), "boss": ("pw-b", "admin"), "fake-admin": ("pw-f", "admin")}
    with jwt_client(tmp_path, users=users) as (client, _, _):
        a = login(client, "alice", "pw-a")
        b = login(client, "boss", "pw-b")
        f = login(client, "fake-admin", "pw-f")  # 表里是 admin，但不在白名单 → 签出来就是 user

    for row in (a, b, f):
        claims = pyjwt.decode(row["token"], JWT_SECRET, algorithms=["HS256"])
        assert claims["sub"] == row["user_id"]
        assert claims["role"] == row["role"]
        assert claims["exp"] > claims["iat"]
    assert (a["role"], b["role"], f["role"]) == ("user", "admin", "user")


def test_login_failure_is_indistinguishable(tmp_path):
    with jwt_client(tmp_path, users={"alice": ("pw-a", "user")}) as (client, _, _):
        r_wrong_pw = client.post("/api/login", json={"username": "alice", "password": "nope"})
        r_no_user = client.post("/api/login", json={"username": "ghost", "password": "nope"})
    assert r_wrong_pw.status_code == r_no_user.status_code == 401
    # 错误消息一致且不含「哪个错了」的信息
    assert r_wrong_pw.json()["detail"] == r_no_user.json()["detail"]
    assert "alice" not in r_wrong_pw.text


def test_login_works_while_agent_not_ready(tmp_path):
    """登录端点不碰就绪门：agent 未构建（lifespan 不跑）也应能拿到 token。"""
    store = SQLiteUserStore(tmp_path / "u.sqlite")
    store.set_user("alice", "pw-a", "user")
    app = create_app(make_jwt_cfg(tmp_path), agent=FakeAgent(), user_store=store)
    client = TestClient(app)  # 故意不进 with
    # 登录不碰就绪门；而带合法 token 的 /run 才该撞到 503 就绪门（身份门在前、就绪门在后）
    assert client.post("/api/login", json={"username": "alice", "password": "pw-a"}).status_code == 200
    assert client.post("/run", json={"message": "hi"}).status_code == 401
    token = client.post("/api/login", json={"username": "alice", "password": "pw-a"}).json()["token"]
    assert client.post(
        "/run", json={"message": "hi"}, headers={"Authorization": f"Bearer {token}"}
    ).status_code == 503


# ────────────────────────────── claims 即身份 ──────────────────────────────


def test_jwt_mode_ignores_identity_headers(tmp_path):
    """jwt 模式下 X-User-Id / X-Role 完全不被读取 —— 冒充链必须在结构上断开。"""
    with jwt_client(tmp_path, users={"alice": ("pw-a", "user")}) as (client, _, _):
        token = login(client, "alice", "pw-a")["token"]
        resp = client.get(
            "/api/me",
            headers={"Authorization": f"Bearer {token}", "X-User-Id": "mallory", "X-Role": "admin"},
        )
    body = resp.json()
    assert body["user_id"] == "alice" and body["role"] == "user"


@pytest.mark.parametrize("bad_header", [
    None,                                        # 不带 Authorization
    "Bearer ",                                   # 空 token
    "Token abc",                                 # 非 Bearer 方案
    "Bearer not-a-jwt",                          # 垃圾串
])
def test_bad_auth_rejected_401(tmp_path, bad_header):
    with jwt_client(tmp_path, users={"alice": ("pw-a", "user")}) as (client, _, _):
        headers = {} if bad_header is None else {"Authorization": bad_header}
        assert client.get("/api/me", headers=headers).status_code == 401


def test_forged_or_expired_or_wrong_alg_rejected(tmp_path):
    with jwt_client(tmp_path, users={"alice": ("pw-a", "user"), "boss": ("pw-b", "admin")}) as (client, _, _):
        # ① 换密钥签的 admin token（攻击者没有服务端密钥，只能猜）
        forged = pyjwt.encode({"sub": "alice", "role": "admin"}, "guessed-secret-000000000000000000", algorithm="HS256")
        # ② 过期 token
        past = int(time.time()) - 10
        expired = pyjwt.encode({"sub": "alice", "role": "user", "iat": past, "exp": past + 1},
                               JWT_SECRET, algorithm="HS256")
        # ③ 篡改既有 token 的 role 字段（签名必坏）
        real = login(client, "alice", "pw-a")["token"]
        head, body, sig = real.split(".")
        import base64
        import json as _json
        claims = _json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        claims["role"] = "admin"
        tampered = ".".join([head, base64.urlsafe_b64encode(
            _json.dumps(claims, separators=(",", ":")).encode()).decode().rstrip("="), sig])
        # ④ alg=none
        none_token = pyjwt.encode({"sub": "alice", "role": "admin"}, key=None, algorithm="none")

        for token in (forged, expired, tampered, none_token):
            r = client.get("/api/me", headers={"Authorization": f"Bearer {token}"})
            assert r.status_code == 401, f"{token[:30]}… 竟然通过：{r.status_code} {r.text}"


def test_downgrade_admin_claim_not_in_whitelist(tmp_path):
    """白名单外用户拿着 role=admin 的合法签名 token（运维误签/密钥轮换遗留）→ 仍降 user。"""
    token, _ = make_access_token(make_jwt_cfg(tmp_path), user_id="alice", role="admin")
    with jwt_client(tmp_path) as (client, _, _):
        body = client.get("/api/me", headers={"Authorization": f"Bearer {token}"}).json()
    assert body["user_id"] == "alice" and body["role"] == "user"


# ────────────────────────────── 对话链路（端到端身份）──────────────────────────────


def test_run_stream_identity_flows_to_thread_and_context(tmp_path):
    with jwt_client(tmp_path, users={"alice": ("pw-a", "user")}) as (client, fake, _):
        token = login(client, "alice", "pw-a")["token"]
        resp = client.post(
            "/run/stream",
            json={"message": "hi", "session_id": "s1"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200, resp.text
        events = parse_sse(resp.text)
    started = payload_of(events, "run_started")
    assert started["user_id"] == "alice" and started["role"] == "user"
    # thread_id 由服务端用 claims 里的 user_id 拼 —— 客户端无法指定别人的 thread
    assert resp.headers["x-thread-id"] == "alice:s1"
    ctx = fake.calls[0]["context"]
    assert (ctx.user_id, ctx.thread_id, ctx.role) == ("alice", "alice:s1", "user")


def test_run_stream_without_token_is_401_and_agent_never_called(tmp_path):
    with jwt_client(tmp_path) as (client, fake, _):
        resp = client.post("/run/stream", json={"message": "hi", "session_id": "s1"})
    assert resp.status_code == 401
    assert fake.calls == []


def test_resume_cross_thread_403_under_jwt(tmp_path):
    """thread 归属校验在 jwt 下依旧生效（回归：这是既有不变量，不是 jwt 新门）。"""
    with jwt_client(tmp_path, users={"alice": ("pw-a", "user"), "bob": ("pw-b", "user")}) as (client, _, _):
        bob = login(client, "bob", "pw-b")["token"]
        resp = client.post(
            "/resume",
            json={"thread_id": "alice:s1", "decisions": [{"type": "approve"}]},
            headers={"Authorization": f"Bearer {bob}"},
        )
    assert resp.status_code == 403


# ────────────────────────────── 启动门与配置 ──────────────────────────────


def test_jwt_mode_without_secret_fails_fast():
    from service.auth import assert_supported_auth_mode

    cfg = make_jwt_cfg(Path("."), jwt_secret="")
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        assert_supported_auth_mode(cfg)


def test_unsupported_auth_mode_lists_three():
    from service.auth import assert_supported_auth_mode

    with pytest.raises(RuntimeError, match="'jwt'"):
        assert_supported_auth_mode(make_jwt_cfg(Path("."), auth_mode="jtw"))


def test_validate_warns_cors_wildcard_with_jwt(tmp_path):
    problems = make_jwt_cfg(tmp_path).validate()
    assert any("jwt" in p and "CORS" in p for p in problems)
    # 密钥缺失时 validate 也提醒（真正拒启在 assert 门）
    missing = make_jwt_cfg(tmp_path, jwt_secret="").validate()
    assert any("JWT_SECRET" in p for p in missing)
