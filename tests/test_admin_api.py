"""管理平台后端接口单元测试（/api/admin/users & /api/admin/documents）。

全程离线：注入 tmp_path SQLiteUserStore + 内存 FakeVectorStore + FakeAgent，
覆盖：
  1. 鉴权边界：未登录 401、普通用户 403、表内 admin 但未进白名单仍 403；
  2. 账号 CRUD：列表、新增、重名 409、改角色、重置密码后可登录、删除、禁止自删/自降级；
  3. 文档管理：列表与 ACL 权限标识、切片预览、上传入库、路径穿越 400、删除文档。
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from service import create_app
from service.config import ServiceConfig
from service.documents import DocumentManager
from service.users import SQLiteUserStore
from tests.test_service import FakeAgent

JWT_SECRET = "admin-api-test-secret-do-not-reuse-0123456789"


class FakeVectorStore:
    """最小内存向量库替身，实现 DocumentManager 用到的 get / add_documents / delete。"""

    def __init__(self) -> None:
        self._seq = 0
        self._rows: list[tuple[str, str, dict[str, Any]]] = []

    def add_documents(self, docs) -> None:
        for d in docs:
            self._seq += 1
            self._rows.append((f"id-{self._seq}", d.page_content, dict(d.metadata)))

    def get(self, *, include=None) -> dict[str, Any]:
        return {
            "ids": [r[0] for r in self._rows],
            "documents": [r[1] for r in self._rows],
            "metadatas": [r[2] for r in self._rows],
        }

    def delete(self, *, ids) -> None:
        drop = set(ids)
        self._rows = [r for r in self._rows if r[0] not in drop]


class OfflineDocumentManager(DocumentManager):
    """屏蔽真实 BM25 磁盘写入，专注验证 DocumentManager + API 行为。"""

    def _rebuild_bm25(self, vs: Any) -> None:  # noqa: ARG002
        return None


@contextmanager
def admin_client(tmp_path: Path, monkeypatch):
    vault_root = tmp_path / "vault"
    (vault_root / "BackEndNote").mkdir(parents=True)
    (vault_root / "LangChainNote").mkdir(parents=True)
    monkeypatch.setenv("AGENT_OBSIDIAN_ROOT", str(vault_root))
    monkeypatch.setenv("AGENT_USER_ALLOWED_DIRS_RELATIVE", "BackEndNote")

    store = SQLiteUserStore(tmp_path / "users.sqlite")
    store.set_user("boss", "Admin@123", "admin")
    store.set_user("alice", "User@123", "user")
    store.set_user("fakeadmin", "Fake@123", "admin")  # 不在白名单

    vs = FakeVectorStore()
    doc_mgr = OfflineDocumentManager(vectorstore=vs)

    cfg = ServiceConfig(
        host="127.0.0.1",
        port=8000,
        max_concurrency=1,
        queue_timeout=5,
        cancel_grace_seconds=5,
        auth_mode="jwt",
        token="",
        jwt_secret=JWT_SECRET,
        jwt_expire_seconds=3600,
        users_db="",
        mysql_dsn="",
        seed_users="",
        cors_origins=("*",),
        default_user_id="local-dev",
        admin_user_ids="boss",
        clip_chars=2000,
    )
    app = create_app(cfg, agent=FakeAgent(), user_store=store, doc_manager=doc_mgr)
    with TestClient(app) as client:
        yield client, store, doc_mgr, vault_root


def _token(client: TestClient, username: str, password: str) -> str:
    resp = client.post("/api/login", json={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()["token"]


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_admin_endpoints_enforce_role(tmp_path, monkeypatch):
    with admin_client(tmp_path, monkeypatch) as (client, _, _, _):
        # 未登录 → 401
        assert client.get("/api/admin/users").status_code == 401
        assert client.get("/api/admin/documents").status_code == 401

        # 普通用户 → 403
        alice_tok = _token(client, "alice", "User@123")
        assert client.get("/api/admin/users", headers=_auth(alice_tok)).status_code == 403
        assert client.get("/api/admin/documents", headers=_auth(alice_tok)).status_code == 403

        # 表内 admin 但不在白名单 → 登录时降级为 user → 访问管理接口仍 403
        fake_tok = _token(client, "fakeadmin", "Fake@123")
        assert client.get("/api/admin/users", headers=_auth(fake_tok)).status_code == 403


def test_admin_users_crud(tmp_path, monkeypatch):
    with admin_client(tmp_path, monkeypatch) as (client, _, _, _):
        boss_tok = _token(client, "boss", "Admin@123")
        headers = _auth(boss_tok)

        # 列表包含白名单状态与实际生效角色
        r = client.get("/api/admin/users", headers=headers)
        assert r.status_code == 200
        data = r.json()
        assert data["admin_whitelist"] == ["boss"]
        by_name = {u["username"]: u for u in data["users"]}
        assert by_name["boss"]["effective_role"] == "admin"
        assert by_name["fakeadmin"]["role"] == "admin"
        assert by_name["fakeadmin"]["effective_role"] == "user"
        assert by_name["fakeadmin"]["in_admin_whitelist"] is False

        # 新增账号
        r = client.post(
            "/api/admin/users",
            headers=headers,
            json={"username": "bob", "password": "Bob@1234", "role": "user"},
        )
        assert r.status_code == 201
        assert r.json()["username"] == "bob"

        # 重复创建 → 409
        dup = client.post(
            "/api/admin/users",
            headers=headers,
            json={"username": "bob", "password": "Bob@1234", "role": "user"},
        )
        assert dup.status_code == 409

        # 重置密码 + 改角色
        upd = client.put(
            "/api/admin/users/bob",
            headers=headers,
            json={"role": "admin", "password": "NewBob@999"},
        )
        assert upd.status_code == 200
        assert upd.json()["role"] == "admin"
        # 新密码可正常登录
        assert client.post(
            "/api/login", json={"username": "bob", "password": "NewBob@999"}
        ).status_code == 200
        # 旧密码失效
        assert client.post(
            "/api/login", json={"username": "bob", "password": "Bob@1234"}
        ).status_code == 401

        # 禁止自降级与自删除
        assert client.put(
            "/api/admin/users/boss", headers=headers, json={"role": "user"}
        ).status_code == 400
        assert client.delete("/api/admin/users/boss", headers=headers).status_code == 400

        # 删除其他账号
        assert client.delete("/api/admin/users/bob", headers=headers).status_code == 200
        assert client.delete("/api/admin/users/bob", headers=headers).status_code == 404


def test_admin_documents_crud_and_acl_visibility(tmp_path, monkeypatch):
    with admin_client(tmp_path, monkeypatch) as (client, _, _, vault_root):
        boss_tok = _token(client, "boss", "Admin@123")
        headers = _auth(boss_tok)

        # 上传两篇文档：一篇放 BackEndNote（全员可见），一篇放 LangChainNote（仅管理员）
        r1 = client.post(
            "/api/admin/documents",
            headers=headers,
            json={
                "filename": "spring.md",
                "subdir": "BackEndNote",
                "content": "# Spring Boot\n\n自动装配原理说明。",
            },
        )
        assert r1.status_code == 201, r1.text
        d1 = r1.json()
        assert d1["visible_to_user"] is True
        assert d1["saved_to_disk"] is True
        assert (vault_root / "BackEndNote" / "spring.md").is_file()

        r2 = client.post(
            "/api/admin/documents",
            headers=headers,
            json={
                "filename": "internal.md",
                "subdir": "LangChainNote",
                "content": "# 内部架构\n\n仅管理员可见的 LangChain 内部文档。",
            },
        )
        assert r2.status_code == 201, r2.text
        d2 = r2.json()
        assert d2["visible_to_user"] is False

        # 路径穿越必须拒绝
        bad = client.post(
            "/api/admin/documents",
            headers=headers,
            json={"filename": "x.md", "subdir": "../escape", "content": "boom"},
        )
        assert bad.status_code == 400

        # 列表返回 2 篇文档与 ACL 目录信息
        lst = client.get("/api/admin/documents", headers=headers)
        assert lst.status_code == 200
        body = lst.json()
        assert body["total_docs"] == 2
        assert body["total_chunks"] >= 2
        assert len(body["user_allowed_dirs"]) == 1

        # 切片预览
        chunks = client.get(
            "/api/admin/documents/chunks",
            headers=headers,
            params={"source": d1["source"]},
        )
        assert chunks.status_code == 200
        assert len(chunks.json()["chunks"]) == d1["chunk_count"]

        # 删除文档
        dele = client.delete(
            "/api/admin/documents",
            headers=headers,
            params={"source": d2["source"]},
        )
        assert dele.status_code == 200
        assert dele.json()["deleted_chunks"] == d2["chunk_count"]

        # 再次列表只剩 1 篇
        lst2 = client.get("/api/admin/documents", headers=headers).json()
        assert lst2["total_docs"] == 1


def test_admin_roles_crud_and_runtime_acl(tmp_path, monkeypatch):
    """角色 CRUD、防误删保护、账号联动以及自定义角色运行期 RAG ACL 过滤。"""
    from langchain_core.documents import Document

    from agent.rag.acl import visible_docs
    from service.users import resolve_role_acl

    with admin_client(tmp_path, monkeypatch) as (client, store, _, vault_root):
        boss_tok = _token(client, "boss", "Admin@123")
        headers = _auth(boss_tok)

        # 未登录 401、普通用户 403
        assert client.get("/api/admin/roles").status_code == 401
        alice_tok = _token(client, "alice", "User@123")
        assert client.get("/api/admin/roles", headers=_auth(alice_tok)).status_code == 403

        # 初始包含内置 admin / user 且发现磁盘目录
        r = client.get("/api/admin/roles", headers=headers)
        assert r.status_code == 200
        body = r.json()
        by_name = {item["name"]: item for item in body["roles"]}
        assert "admin" in by_name and by_name["admin"]["is_builtin"] is True
        assert "user" in by_name and by_name["user"]["is_builtin"] is True
        assert by_name["user"]["inherits_env_default"] is True
        assert "BackEndNote" in body["available_dirs"]
        assert "LangChainNote" in body["available_dirs"]

        # 新建自定义角色 researcher：仅允许访问 LangChainNote
        c = client.post(
            "/api/admin/roles",
            headers=headers,
            json={
                "name": "researcher",
                "display_name": "算法研究员",
                "description": "可检索 LangChain 内部文档",
                "all_docs": False,
                "allowed_dirs": ["LangChainNote"],
            },
        )
        assert c.status_code == 201, c.text
        assert c.json()["allowed_dirs"] == ["LangChainNote"]

        # 重名 409 / 非法目录穿越 400 / 非法角色名 400
        assert client.post(
            "/api/admin/roles",
            headers=headers,
            json={"name": "researcher", "display_name": "重复"},
        ).status_code == 409
        assert client.post(
            "/api/admin/roles",
            headers=headers,
            json={"name": "bad_dir", "display_name": "非法目录", "allowed_dirs": ["../secret"]},
        ).status_code == 400
        assert client.post(
            "/api/admin/roles",
            headers=headers,
            json={"name": "Bad Role!", "display_name": "非法标识"},
        ).status_code == 400

        # 创建绑定自定义角色的账号并登录
        u_resp = client.post(
            "/api/admin/users",
            headers=headers,
            json={"username": "eva", "password": "Eva@1234", "role": "researcher"},
        )
        assert u_resp.status_code == 201, u_resp.text
        assert u_resp.json()["effective_role"] == "researcher"
        assert "LangChainNote" in u_resp.json()["rag_scope_summary"]

        # 绑定了账号的角色不可删除（409），内置角色不可删除（400）
        assert client.delete("/api/admin/roles/researcher", headers=headers).status_code == 409
        assert client.delete("/api/admin/roles/admin", headers=headers).status_code == 400
        assert client.delete("/api/admin/roles/user", headers=headers).status_code == 400

        # 自定义角色登录拿到 JWT，/api/me 保留角色，但访问 /api/admin/* 仍 403
        eva_tok = _token(client, "eva", "Eva@1234")
        me = client.get("/api/me", headers=_auth(eva_tok))
        assert me.status_code == 200
        assert me.json()["role"] == "researcher"
        assert client.get("/api/admin/roles", headers=_auth(eva_tok)).status_code == 403

        # 运行期 /run 传递的 UserContext 带上自定义角色的 ACL 路径，且 ACL 过滤生效
        run_resp = client.post(
            "/run",
            headers=_auth(eva_tok),
            json={"message": "hello", "session_id": "s1"},
        )
        assert run_resp.status_code == 200
        all_docs, allowed_paths = resolve_role_acl(store, "researcher")
        assert all_docs is False
        assert allowed_paths == (str((vault_root / "LangChainNote").resolve()),)

        docs = [
            Document(page_content="be", metadata={"source": str(vault_root / "BackEndNote" / "a.md")}),
            Document(page_content="lc", metadata={"source": str(vault_root / "LangChainNote" / "b.md")}),
        ]
        from agent.context import UserContext, reset_current_context, set_current_context

        tok = set_current_context(
            UserContext(
                user_id="eva",
                role="researcher",
                role_all_docs=all_docs,
                role_allowed_paths=allowed_paths,
            )
        )
        try:
            assert [d.page_content for d in visible_docs(docs)] == ["lc"]
        finally:
            reset_current_context(tok)

        # 文档管理列表的 visible_roles 包含自定义角色
        up = client.post(
            "/api/admin/documents",
            headers=headers,
            json={"filename": "lc.md", "subdir": "LangChainNote", "content": "# LC\n内容"},
        )
        assert up.status_code == 201
        docs_list = client.get("/api/admin/documents", headers=headers).json()["documents"]
        assert "researcher" in docs_list[0]["visible_roles"]
        assert "user" not in docs_list[0]["visible_roles"]

        # 编辑角色权限为全库可见 → 即时生效；内置 admin 不允许关闭 all_docs
        upd = client.put(
            "/api/admin/roles/researcher",
            headers=headers,
            json={"all_docs": True, "display_name": "高级研究员"},
        )
        assert upd.status_code == 200
        assert upd.json()["all_docs"] is True
        assert resolve_role_acl(store, "researcher") == (True, None)
        assert client.put(
            "/api/admin/roles/admin", headers=headers, json={"all_docs": False}
        ).status_code == 400

        # 编辑内置 user 目录 + 恢复跟随 .env 默认目录
        upd_user = client.put(
            "/api/admin/roles/user",
            headers=headers,
            json={"allowed_dirs": ["BackEndNote", "LangChainNote"]},
        )
        assert upd_user.status_code == 200
        assert upd_user.json()["inherits_env_default"] is False
        assert upd_user.json()["allowed_dirs"] == ["BackEndNote", "LangChainNote"]

        reset_user = client.put(
            "/api/admin/roles/user",
            headers=headers,
            json={"reset_to_env_default": True},
        )
        assert reset_user.status_code == 200
        assert reset_user.json()["inherits_env_default"] is True

        # 将 eva 切回 user 后，删除 researcher 角色成功
        assert client.put(
            "/api/admin/users/eva", headers=headers, json={"role": "user"}
        ).status_code == 200
        assert client.delete("/api/admin/roles/researcher", headers=headers).status_code == 200
        assert client.delete("/api/admin/roles/researcher", headers=headers).status_code == 404
