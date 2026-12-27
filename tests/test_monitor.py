"""会话状态监控日志（service/monitor.py + /api/logs/*）测试。

覆盖：
  - 每轮 /run/stream、/run、/resume 正确记录状态、耗时、TTFT、工具、引用与事件轨迹；
  - HITL 中断（interrupted）与异常失败（error，脱敏不泄漏堆栈/路径）；
  - SummarizationMiddleware 触发标记（summarized=True + summarization 事件）；
  - 多租户隔离：普通用户只看本人会话（即使伪造 ?user_id= 也无效），admin 可看全员并只读巡检 checkpoint；
  - 磁盘 SQLite 持久化 + max_rows 自动裁剪。
"""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk

from service import create_app
from service.monitor import SessionLogStore
from tests.test_service import SECRET, FakeAgent, make_cfg


def test_stream_and_resume_record_per_turn_session_logs():
    fake = FakeAgent(interrupt=True)
    app = create_app(make_cfg(), agent=fake)
    with TestClient(app) as client:
        # 第 1 轮：触发 HITL 中断
        r1 = client.post(
            "/run/stream",
            json={"message": "用 slow_lookup 查北京", "session_id": "s1"},
            headers={"X-User-Id": "alice"},
        )
        assert r1.status_code == 200

        # 第 2 轮：批准恢复（关掉 interrupt 模拟恢复后完成）
        fake.interrupt = False
        r2 = client.post(
            "/resume",
            json={"thread_id": "alice:s1", "decisions": [{"type": "approve"}]},
            headers={"X-User-Id": "alice"},
        )
        assert r2.status_code == 200

        summary = client.get("/api/logs/summary", headers={"X-User-Id": "alice"}).json()
        assert summary["total_sessions"] == 1
        assert summary["total_runs"] == 2
        assert summary["interrupted_runs"] == 1
        assert summary["completed_runs"] == 1

        sessions = client.get("/api/logs/sessions", headers={"X-User-Id": "alice"}).json()["sessions"]
        assert len(sessions) == 1
        sess = sessions[0]
        assert sess["thread_id"] == "alice:s1"
        assert sess["status"] == "completed"
        assert sess["run_count"] == 2
        assert "slow_lookup" in sess["tools_used"]

        runs = client.get(
            "/api/logs/runs", params={"thread_id": "alice:s1"}, headers={"X-User-Id": "alice"}
        ).json()["runs"]
        assert len(runs) == 2
        # 按时间倒序：最新是 resume(completed)，较早是 stream(interrupted)
        latest, first = runs[0], runs[1]
        assert latest["kind"] == "resume" and latest["status"] == "completed"
        assert first["kind"] == "stream" and first["status"] == "interrupted"
        assert first["user_input"] == "用 slow_lookup 查北京"
        assert first["action_requests"] == [{"name": "slow_lookup", "args": {"query": "q"}}]
        assert first["first_token_ms"] is not None and first["first_token_ms"] >= 0
        ev_names = [e["event"] for e in first["events"]]
        assert "run_started" in ev_names
        assert "tool_call" in ev_names
        assert "tool_result" in ev_names
        assert "interrupt" in ev_names
        assert "final" in ev_names

        # 单轮详情接口
        detail = client.get(f"/api/logs/runs/{first['run_id']}", headers={"X-User-Id": "alice"})
        assert detail.status_code == 200
        assert detail.json()["run_id"] == first["run_id"]


def test_error_run_is_logged_and_sanitized():
    fake = FakeAgent(error=RuntimeError(SECRET))
    app = create_app(make_cfg(), agent=fake)
    with TestClient(app) as client:
        resp = client.post(
            "/run",
            json={"message": "会失败的请求", "session_id": "err1"},
            headers={"X-User-Id": "bob"},
        )
        assert resp.status_code == 500

        runs = client.get("/api/logs/runs", headers={"X-User-Id": "bob"}).json()["runs"]
        assert len(runs) == 1
        run = runs[0]
        assert run["status"] == "error"
        assert run["error_type"] == "RuntimeError"
        assert run["error_detail"]
        assert SECRET not in (run["error_detail"] or "")
        assert any(e["event"] == "error" for e in run["events"])


def test_summarization_event_is_tracked_in_session_logs():
    class SummarizingAgent(FakeAgent):
        def stream(self, payload, *, config=None, context=None, stream_mode=None):
            yield ("updates", {"SummarizationMiddleware.before_model": {"messages": []}})
            yield ("messages", (AIMessageChunk(content="压缩后回复"), {"langgraph_node": "model"}))

    app = create_app(make_cfg(), agent=SummarizingAgent(tool=False))
    with TestClient(app) as client:
        resp = client.post(
            "/run",
            json={"message": "长对话", "session_id": "sum1"},
            headers={"X-User-Id": "alice"},
        )
        assert resp.status_code == 200

        summary = client.get("/api/logs/summary", headers={"X-User-Id": "alice"}).json()
        assert summary["summarized_runs"] == 1

        sess = client.get("/api/logs/sessions", headers={"X-User-Id": "alice"}).json()["sessions"][0]
        assert sess["summarized_count"] == 1

        run = client.get("/api/logs/runs", headers={"X-User-Id": "alice"}).json()["runs"][0]
        assert run["summarized"] is True
        assert any(e["event"] == "summarization" for e in run["events"])


def test_logs_multi_tenant_isolation_and_admin_inspection():
    fake = FakeAgent(tool=False)
    app = create_app(make_cfg(admin_user_ids="root"), agent=fake)
    with TestClient(app) as client:
        client.post("/run", json={"message": "alice msg", "session_id": "a1"}, headers={"X-User-Id": "alice"})
        client.post("/run", json={"message": "bob msg", "session_id": "b1"}, headers={"X-User-Id": "bob"})

        # alice 即使传 ?user_id=bob 也只能看到自己的日志
        alice_sessions = client.get(
            "/api/logs/sessions",
            params={"user_id": "bob"},
            headers={"X-User-Id": "alice"},
        ).json()["sessions"]
        assert [s["thread_id"] for s in alice_sessions] == ["alice:a1"]

        # alice 无法读取 bob 的 checkpoint
        assert client.get(
            "/api/logs/sessions/bob:b1/checkpoint", headers={"X-User-Id": "alice"}
        ).status_code == 403

        # admin 可以看全员、按 user_id 筛选、并只读巡检 bob 的 checkpoint
        admin_hdr = {"X-User-Id": "root", "X-Role": "admin"}
        all_sessions = client.get("/api/logs/sessions", headers=admin_hdr).json()["sessions"]
        assert {s["thread_id"] for s in all_sessions} == {"alice:a1", "bob:b1"}

        bob_only = client.get(
            "/api/logs/sessions", params={"user_id": "bob"}, headers=admin_hdr
        ).json()["sessions"]
        assert [s["thread_id"] for s in bob_only] == ["bob:b1"]

        bob_run_id = bob_only[0]["last_run_id"]
        # alice 查 bob 的 run_id → 404（不暴露存在性）
        assert client.get(f"/api/logs/runs/{bob_run_id}", headers={"X-User-Id": "alice"}).status_code == 404
        # admin 查 bob 的 run_id → 200
        assert client.get(f"/api/logs/runs/{bob_run_id}", headers=admin_hdr).status_code == 200

        cp = client.get("/api/logs/sessions/bob:b1/checkpoint", headers=admin_hdr)
        assert cp.status_code == 200
        cp_body = cp.json()
        assert cp_body["thread_id"] == "bob:b1"
        assert cp_body["message_count"] == 3
        assert len(cp_body["checkpoints"]) == 2


def test_session_log_store_sqlite_persistence_and_retention(tmp_path: Path):
    db_file = tmp_path / "logs.sqlite"
    store = SessionLogStore(db_file, max_rows=3)
    for i in range(5):
        rid = f"run-{i}"
        store.start_run(
            run_id=rid,
            thread_id="alice:s1",
            user_id="alice",
            role="user",
            kind="stream",
            user_input=f"msg {i}",
            started_at=1000.0 + i,
        )
        store.finish_run(
            run_id=rid,
            status="completed",
            started_at=1000.0 + i,
            finished_at=1000.5 + i,
            answer_preview=f"ans {i}",
        )

    # 重开连接验证落盘 + 仅保留最新 3 条
    reopened = SessionLogStore(db_file, max_rows=3)
    runs = reopened.list_runs(limit=10)
    assert [r["run_id"] for r in runs] == ["run-4", "run-3", "run-2"]
