"""会话与轮次状态日志存储 —— 支撑前端「会话日志监控页」。

设计要点（对齐 service/users.py 与 agent/context/backends.py 的工程约定）：

1. **独立 SQLite 文件（默认 ``data/logs/session_logs.sqlite``）**：
   绝不与 checkpoints.sqlite / store.sqlite / users.sqlite 共库，避免跨连接事务锁争用。
   当 ``AGENT_MEMORY_BACKEND=memory``（单测/CI）且未显式指定路径时自动走内存库，
   零磁盘副作用。
2. **短连接 + ``contextlib.closing`` + 线程锁**：
   文件模式下每次操作显式关闭连接，不泄漏句柄；内存模式复用单一受锁保护的
   ``:memory:`` 连接，确保测试与生产执行完全一致的 SQL。
3. **只记脱敏摘要与结构化事件轨迹**：
   单个 token 帧不落盘（太碎、体积爆炸），只记录每轮的关键里程碑
   （``run_started`` / ``first_token`` / ``tool_call`` / ``tool_progress`` /
   ``tool_result`` / ``summarization`` / ``interrupt`` / ``final`` / ``error``），
   并设总行数上限（默认 2000）防止日志无限增长。
4. **多租户隔离**：
   查询原语统一接受 ``user_id: str | None`` —— ``None`` 表示全量（仅 admin），
   非 ``None`` 严格只返回该用户的会话与轮次。
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from agent.context.backends import use_memory_backend

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_MAX_ROWS = 2000
_MAX_EVENTS_PER_RUN = 100

_DDL = """
CREATE TABLE IF NOT EXISTS session_runs (
    run_id               TEXT PRIMARY KEY,
    thread_id            TEXT NOT NULL,
    user_id              TEXT NOT NULL,
    role                 TEXT NOT NULL,
    kind                 TEXT NOT NULL,
    status               TEXT NOT NULL,
    started_at           REAL NOT NULL,
    finished_at          REAL,
    duration_ms          INTEGER,
    first_token_ms       INTEGER,
    user_input           TEXT NOT NULL DEFAULT '',
    answer_preview       TEXT NOT NULL DEFAULT '',
    reasoning_preview    TEXT NOT NULL DEFAULT '',
    tools_used_json      TEXT NOT NULL DEFAULT '[]',
    sources_json         TEXT NOT NULL DEFAULT '[]',
    action_requests_json TEXT NOT NULL DEFAULT '[]',
    next_nodes_json      TEXT NOT NULL DEFAULT '[]',
    turn_count           INTEGER,
    summarized           INTEGER NOT NULL DEFAULT 0,
    error_type           TEXT,
    error_detail         TEXT,
    events_json          TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_runs_thread_started
    ON session_runs (thread_id, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_user_started
    ON session_runs (user_id, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_started
    ON session_runs (started_at DESC);
"""


def default_logs_db() -> Path:
    raw = (os.getenv("AGENT_SERVICE_LOGS_DB") or "").strip()
    return (
        Path(raw).expanduser().resolve()
        if raw
        else _REPO_ROOT / "data" / "logs" / "session_logs.sqlite"
    )


def _max_rows() -> int:
    raw = (os.getenv("AGENT_SERVICE_LOGS_MAX_ROWS") or "").strip()
    try:
        val = int(raw)
        return val if val > 0 else _DEFAULT_MAX_ROWS
    except ValueError:
        return _DEFAULT_MAX_ROWS


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _loads_list(raw: str | None) -> list[Any]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def _clip(text: str, limit: int) -> str:
    if not text or limit <= 0 or len(text) <= limit:
        return text or ""
    return text[:limit] + f"…(+{len(text) - limit})"


def _row_to_run(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "run_id": row["run_id"],
        "thread_id": row["thread_id"],
        "user_id": row["user_id"],
        "role": row["role"],
        "kind": row["kind"],
        "status": row["status"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "duration_ms": row["duration_ms"],
        "first_token_ms": row["first_token_ms"],
        "user_input": row["user_input"],
        "answer_preview": row["answer_preview"],
        "reasoning_preview": row["reasoning_preview"],
        "tools_used": _loads_list(row["tools_used_json"]),
        "sources": _loads_list(row["sources_json"]),
        "action_requests": _loads_list(row["action_requests_json"]),
        "next": _loads_list(row["next_nodes_json"]),
        "turn_count": row["turn_count"],
        "summarized": bool(row["summarized"]),
        "error_type": row["error_type"],
        "error_detail": row["error_detail"],
        "events": _loads_list(row["events_json"]),
    }


class SessionLogStore:
    """每轮 run 的结构化状态日志库（支持磁盘 SQLite 与内存 SQLite 双形态）。"""

    def __init__(self, db_path: Path | str | None = None, *, max_rows: int | None = None) -> None:
        self._lock = threading.Lock()
        self._max_rows = max_rows or _max_rows()
        self._mem_conn: sqlite3.Connection | None = None
        if db_path is None:
            self._db_path: Path | None = None
            self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._mem_conn.row_factory = sqlite3.Row
        else:
            self._db_path = Path(db_path)
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextlib.contextmanager
    def _connect(self):
        with self._lock:
            if self._mem_conn is not None:
                with self._mem_conn:
                    yield self._mem_conn
            else:
                assert self._db_path is not None
                with contextlib.closing(sqlite3.connect(self._db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute("PRAGMA busy_timeout=5000")
                    with conn:
                        yield conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_DDL)

    def close(self) -> None:
        with self._lock:
            if self._mem_conn is not None:
                self._mem_conn.close()
                self._mem_conn = None

    # ────────────────────────────── 写入 ──────────────────────────────

    def start_run(
        self,
        *,
        run_id: str,
        thread_id: str,
        user_id: str,
        role: str,
        kind: str,
        user_input: str,
        started_at: float | None = None,
    ) -> None:
        ts = started_at if started_at is not None else time.time()
        initial_events = [
            {
                "ts_ms": 0,
                "event": "run_started",
                "summary": f"开始执行（{kind}）",
            }
        ]
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO session_runs (
                        run_id, thread_id, user_id, role, kind, status,
                        started_at, user_input, events_json
                    ) VALUES (?, ?, ?, ?, ?, 'running', ?, ?, ?)
                    """,
                    (
                        run_id,
                        thread_id,
                        user_id,
                        role,
                        kind,
                        ts,
                        _clip(user_input, 500),
                        _dumps(initial_events),
                    ),
                )
        except Exception:  # noqa: BLE001 — 日志落库故障不能拖垮对话主链路
            logger.exception("[monitor] start_run 写入失败 run=%s", run_id)

    def finish_run(
        self,
        *,
        run_id: str,
        status: str,
        started_at: float,
        finished_at: float | None = None,
        first_token_ms: int | None = None,
        answer_preview: str = "",
        reasoning_preview: str = "",
        tools_used: list[str] | None = None,
        sources: list[str] | None = None,
        action_requests: list[dict[str, Any]] | None = None,
        next_nodes: list[str] | None = None,
        turn_count: int | None = None,
        summarized: bool = False,
        error_type: str | None = None,
        error_detail: str | None = None,
        events: list[dict[str, Any]] | None = None,
    ) -> None:
        end_ts = finished_at if finished_at is not None else time.time()
        duration_ms = max(0, int((end_ts - started_at) * 1000))
        clipped_events = (events or [])[:_MAX_EVENTS_PER_RUN]
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE session_runs SET
                        status = ?,
                        finished_at = ?,
                        duration_ms = ?,
                        first_token_ms = ?,
                        answer_preview = ?,
                        reasoning_preview = ?,
                        tools_used_json = ?,
                        sources_json = ?,
                        action_requests_json = ?,
                        next_nodes_json = ?,
                        turn_count = ?,
                        summarized = ?,
                        error_type = ?,
                        error_detail = ?,
                        events_json = ?
                    WHERE run_id = ?
                    """,
                    (
                        status,
                        end_ts,
                        duration_ms,
                        first_token_ms,
                        _clip(answer_preview, 1000),
                        _clip(reasoning_preview, 1000),
                        _dumps(tools_used or []),
                        _dumps(sources or []),
                        _dumps(action_requests or []),
                        _dumps(next_nodes or []),
                        turn_count,
                        1 if summarized else 0,
                        error_type,
                        _clip(error_detail or "", 300) if error_detail else None,
                        _dumps(clipped_events),
                        run_id,
                    ),
                )
                self._prune_locked(conn)
        except Exception:  # noqa: BLE001
            logger.exception("[monitor] finish_run 写入失败 run=%s", run_id)

    def _prune_locked(self, conn: sqlite3.Connection) -> None:
        """超出保留上限时按时间删除最老记录，防止日志库无限增长。"""
        count = int(conn.execute("SELECT COUNT(*) FROM session_runs").fetchone()[0])
        if count > self._max_rows:
            conn.execute(
                """
                DELETE FROM session_runs
                WHERE run_id NOT IN (
                    SELECT run_id FROM session_runs
                    ORDER BY started_at DESC
                    LIMIT ?
                )
                """,
                (self._max_rows,),
            )

    # ────────────────────────────── 查询 ──────────────────────────────

    def summary(self, *, user_id: str | None = None) -> dict[str, Any]:
        where = "WHERE user_id = ?" if user_id is not None else ""
        params: tuple[Any, ...] = (user_id,) if user_id is not None else ()
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT
                    COUNT(DISTINCT thread_id) AS total_sessions,
                    COUNT(*) AS total_runs,
                    SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) AS running_runs,
                    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed_runs,
                    SUM(CASE WHEN status = 'interrupted' THEN 1 ELSE 0 END) AS interrupted_runs,
                    SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_runs,
                    SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS error_runs,
                    SUM(CASE WHEN summarized = 1 THEN 1 ELSE 0 END) AS summarized_runs,
                    AVG(duration_ms) AS avg_duration_ms,
                    AVG(first_token_ms) AS avg_ttft_ms
                FROM session_runs
                {where}
                """,
                params,
            ).fetchone()
        return {
            "total_sessions": int(row["total_sessions"] or 0),
            "total_runs": int(row["total_runs"] or 0),
            "running_runs": int(row["running_runs"] or 0),
            "completed_runs": int(row["completed_runs"] or 0),
            "interrupted_runs": int(row["interrupted_runs"] or 0),
            "cancelled_runs": int(row["cancelled_runs"] or 0),
            "error_runs": int(row["error_runs"] or 0),
            "summarized_runs": int(row["summarized_runs"] or 0),
            "avg_duration_ms": round(row["avg_duration_ms"]) if row["avg_duration_ms"] is not None else None,
            "avg_ttft_ms": round(row["avg_ttft_ms"]) if row["avg_ttft_ms"] is not None else None,
        }

    def list_sessions(
        self,
        *,
        user_id: str | None = None,
        status: str | None = None,
        q: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """按 thread_id 聚合会话列表，按最近活动时间倒序返回。"""
        clauses: list[str] = []
        params: list[Any] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if q and q.strip():
            like = f"%{q.strip()}%"
            clauses.append("(thread_id LIKE ? OR user_id LIKE ? OR user_input LIKE ?)")
            params.extend([like, like, like])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM session_runs
                {where}
                ORDER BY started_at DESC
                """,
                params,
            ).fetchall()

        sessions: dict[str, dict[str, Any]] = {}
        for r in rows:
            tid = r["thread_id"]
            if tid not in sessions:
                tools = _loads_list(r["tools_used_json"])
                sessions[tid] = {
                    "thread_id": tid,
                    "user_id": r["user_id"],
                    "role": r["role"],
                    "status": r["status"],
                    "run_count": 0,
                    "error_count": 0,
                    "summarized_count": 0,
                    "last_run_id": r["run_id"],
                    "last_started_at": r["started_at"],
                    "last_finished_at": r["finished_at"],
                    "last_duration_ms": r["duration_ms"],
                    "last_turn_count": r["turn_count"],
                    "last_input": r["user_input"],
                    "last_error_type": r["error_type"],
                    "has_pending_interrupt": r["status"] == "interrupted",
                    "tools_used": list(dict.fromkeys(tools)),
                }
            s = sessions[tid]
            s["run_count"] += 1
            if r["status"] == "error":
                s["error_count"] += 1
            if r["summarized"]:
                s["summarized_count"] += 1
            for t in _loads_list(r["tools_used_json"]):
                if t not in s["tools_used"]:
                    s["tools_used"].append(t)

        result = list(sessions.values())
        if status and status.strip():
            target = status.strip().lower()
            result = [s for s in result if s["status"] == target]
        return result[:limit]

    def list_runs(
        self,
        *,
        user_id: str | None = None,
        thread_id: str | None = None,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if thread_id is not None:
            clauses.append("thread_id = ?")
            params.append(thread_id)
        if status and status.strip():
            clauses.append("status = ?")
            params.append(status.strip().lower())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([limit, offset])

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM session_runs
                {where}
                ORDER BY started_at DESC
                LIMIT ? OFFSET ?
                """,
                params,
            ).fetchall()
        return [_row_to_run(r) for r in rows]

    def get_run(self, run_id: str, *, user_id: str | None = None) -> dict[str, Any] | None:
        if user_id is not None:
            sql = "SELECT * FROM session_runs WHERE run_id = ? AND user_id = ?"
            params: tuple[Any, ...] = (run_id, user_id)
        else:
            sql = "SELECT * FROM session_runs WHERE run_id = ?"
            params = (run_id,)
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
        return _row_to_run(row) if row is not None else None


def build_log_store(logs_db: str = "") -> SessionLogStore:
    """按配置构造日志存储：memory 后端无显式路径时走内存库，否则落独立 SQLite 文件。"""
    raw = (logs_db or "").strip()
    if raw:
        return SessionLogStore(Path(raw).expanduser().resolve())
    if use_memory_backend():
        return SessionLogStore(None)
    return SessionLogStore(default_logs_db())
