"""线上服务自动化测试 —— 打真实部署的 HTTP/SSE 服务，验 RAG + ReAct 工具循环。

设计边界（重要，先读）：
  - 线上服务只构建 build_agent()（langchain create_agent 工具调用图）。它运行时的
    「推理 → 调工具(search_docs) → 观察 → 作答」循环就是 ReAct 形态，本脚本默认测的是它。
  - 手搓的 agent/text_react.py（build_text_react_agent）**没挂到 HTTP**，只有 demo 本地跑。
    想验那个模式，用 `--react-mode local-text`：它会 import 到本地进程内直接 invoke
    （需要本机有 .env 的 ANTHROPIC_API_KEY 与已灌库的向量库，不是"线上"）。
  - 只用标准库 urllib（不引入 requests/httpx，容器内外都能跑）；复用 evals.lib 的轻量函数。

用法：
    # 线上（推荐把地址与 token 放环境变量，别写进命令行历史）
    $env:AGENT_LIVE_BASE_URL="http://<YOUR_SERVER_IP>:8000"
    $env:AGENT_SERVICE_TOKEN="****"
    uv run python -m evals.live_agent_check                    # 跑默认场景集
    uv run python -m evals.live_agent_check --only rag         # 只跑 RAG 类
    uv run python -m evals.live_agent_check --dry              # 预览场景，不发请求
    uv run python -m evals.live_agent_check --query "自定义问题"  # 单发一问（快速冒烟）

    # 本地验证手搓 ReAct（不走 HTTP）
    uv run python -m evals.live_agent_check --react-mode local-text --only react

退出码：全通过=0；有硬失败=1；连接/鉴权类致命错误=2（便于 CI 区分）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

_PROJECT = Path(__file__).resolve().parents[1]
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from evals.lib import (  # noqa: E402  （evals.lib 顶层不 import agent，轻量）
    bootstrap_runtime,
    ensure_results_dir,
    ensure_utf8,
    load_json,
    render_table,
    stamp,
    write_jsonl,
)

# 默认场景集：每条覆盖一个可确定判据的能力。answer_contains 是弱信号（默认只 WARN），
# 因为措辞随语料与模型而变；sources 非空 / 工具是否被调用才是硬判据。
DEFAULT_SCENARIOS: list[dict[str, Any]] = [
    {
        "name": "rag_search_fires",
        "capability": "rag",
        "turns": [{"text": "SummarizationMiddleware 的触发阈值是怎么配置的？默认是多少？"}],
        "expect": {"calls_tool": ["search_docs"], "require_sources": True},
    },
    {
        "name": "rag_rrf_detail",
        "capability": "rag",
        "turns": [{"text": "混合检索里 RRF 融合的公式是什么？常数 c 默认取多少？"}],
        "expect": {"calls_tool": ["search_docs"], "require_sources": True,
                   "answer_contains": ["RRF"]},
    },
    {
        "name": "react_tool_loop",
        "capability": "react",
        "turns": [{"text": "查一下 BM25 索引是怎么防止 pickle 反序列化风险的，然后一句话总结。"}],
        "expect": {"calls_tool": ["search_docs"], "require_answer": True},
    },
    {
        "name": "react_direct_no_tool",
        "capability": "react",
        "turns": [{"text": "不查资料，直接一句话解释什么是 ReAct（Reasoning + Acting）。"}],
        "expect": {"require_answer": True, "not_calls_tool_soft": ["search_docs"]},
    },
]


class HttpResult:
    def __init__(self, status: int, raw: bytes, ctype: str) -> None:
        self.status = status
        self.raw = raw
        self.ctype = ctype

    @property
    def text(self) -> str:
        return self.raw.decode("utf-8", "replace")

    def json(self) -> Any:
        try:
            return json.loads(self.text)
        except json.JSONDecodeError:
            return None


# ────────────────────────────── HTTP 底座（纯标准库） ──────────────────────────────

def _open(req: urllib.request.Request, timeout: float) -> HttpResult:
    """发一次请求，把 4xx/5xx 也当正常响应返回（HTTPError 本身可读 body）。"""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return HttpResult(resp.status, resp.read(), resp.headers.get("Content-Type", ""))
    except urllib.error.HTTPError as exc:           # 有响应，只是状态码非 2xx
        return HttpResult(exc.code, exc.read(), exc.headers.get("Content-Type", "") if exc.headers else "")
    # URLError（连接被拒 / 超时 / DNS）不在这吞，交给调用方给出定位提示


def _base_headers(token: str | None, user_id: str, role: str) -> dict[str, str]:
    h = {"Content-Type": "application/json", "X-User-Id": user_id, "X-Role": role}
    if token:
        h["Authorization"] = f"Bearer {token}"      # ⚠️ 前缀由脚本加，token 传裸值
    return h


def http_json(base: str, method: str, path: str, *, body: dict | None = None,
              token: str | None = None, user_id: str = "live-check", role: str = "user",
              timeout: float = 120.0) -> HttpResult:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(base.rstrip("/") + path, data=data, method=method,
                                 headers=_base_headers(token, user_id, role))
    return _open(req, timeout)


def wait_for_health(base: str, token: str | None, timeout: float) -> tuple[bool, dict | str]:
    """轮询 /health 直到就绪。返回 (ok, HealthResponse 或 失败原因)。

    区分 503 的两种含义：'构建中'（继续等）与 '构建失败'（立刻停，别白等）。
    """
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        try:
            r = http_json(base, "GET", "/health", token=token, timeout=10)
        except (urllib.error.URLError, OSError) as exc:
            last = f"连接失败：{exc}"
            time.sleep(2)
            continue
        if r.status == 200:
            return True, (r.json() or {})
        j = r.json() or {}
        detail = str(j.get("detail", ""))
        if "构建失败" in detail:
            return False, f"服务端 agent 构建失败：{detail}"
        last = f"HTTP {r.status} {detail or '构建中'}"
        time.sleep(2)
    return False, f"等待就绪超时（{timeout:.0f}s），最后状态：{last}"


# ────────────────────────────── 非流式 /run 场景执行 ──────────────────────────────

def run_turn_http(base: str, scenario: dict, token: str | None, user_id: str,
                  role: str, run_tag: str, timeout: float) -> dict:
    """一个场景跑完所有轮次（/run 非流式），收集确定性判据。"""
    tools_used: set[str] = set()
    sources: list[str] = []
    finals: list[str] = []
    turn_count: int | None = None
    http_ok = True
    err = ""

    for turn in scenario["turns"]:
        # 每轮独立 session → thread_id=<user>:<session> 不与其他场景串味（服务端派生）
        session = f"{run_tag}-{scenario['name']}-{uuid.uuid4().hex[:6]}"
        try:
            r = http_json(base, "POST", "/run",
                          body={"message": turn["text"], "session_id": session},
                          token=token, user_id=user_id, role=role, timeout=timeout)
        except (urllib.error.URLError, OSError) as exc:
            http_ok, err = False, f"连接失败：{exc}"
            break
        if r.status != 200:
            http_ok = False
            j = r.json() or {}
            err = f"HTTP {r.status}：{j.get('error_type') or j.get('detail') or r.text[:160]}"
            break
        j = r.json() or {}
        tools_used |= set(j.get("tools_used") or [])
        sources += list(j.get("sources") or [])
        finals.append(j.get("answer") or "")
        if j.get("turn_count") is not None:
            turn_count = j.get("turn_count")
        if j.get("interrupted"):
            err = "命中 HITL 中断（本脚本不自动 /resume，请用调试页或改场景）"

    return _score(scenario, tools_used, sources, finals, turn_count, http_ok, err)


def _score(scenario: dict, tools_used: set[str], sources: list[str], finals: list[str],
           turn_count: int | None, http_ok: bool, err: str) -> dict:
    """按 expect 判据打分。硬失败=fail，弱信号(关键词/软禁令)=warn。"""
    exp = scenario.get("expect", {}) or {}
    checks: list[dict] = []
    joined = "\n".join(finals)

    if not http_ok:
        checks.append({"check": "HTTP 200", "ok": False, "hard": True, "detail": err})
    elif err:
        checks.append({"check": "无中断/异常", "ok": False, "hard": True, "detail": err})

    missing = [t for t in (exp.get("calls_tool") or []) if t not in tools_used]
    if exp.get("calls_tool"):
        checks.append({"check": "调用 " + ",".join(exp["calls_tool"]),
                       "ok": not missing, "hard": True,
                       "detail": f"实际={sorted(tools_used)} 缺={missing}"})

    forbidden = exp.get("not_calls_tool_soft") or []
    used_forbidden = sorted(set(forbidden) & tools_used)
    if forbidden:
        # 软判据：模型是否检索有随机性，误用只 WARN 不 FAIL
        checks.append({"check": "（软）不调用 " + ",".join(forbidden),
                       "ok": not used_forbidden, "hard": False,
                       "detail": f"误调={used_forbidden}"})

    if exp.get("require_sources"):
        checks.append({"check": "检索到非空 sources", "ok": len(sources) > 0, "hard": True,
                       "detail": f"sources={len(sources)} 条"})

    if exp.get("require_answer"):
        checks.append({"check": "答案非空", "ok": bool(joined.strip()), "hard": True,
                       "detail": f"长度={len(joined)}"})

    kws = exp.get("answer_contains") or []
    if kws:
        miss_kw = [k for k in kws if k not in joined]
        checks.append({"check": "（弱信号）答案含 " + ",".join(kws),
                       "ok": not miss_kw, "hard": False, "detail": f"缺={miss_kw}"})

    hard_fail = any(not c["ok"] and c.get("hard") for c in checks)
    warn = any(not c["ok"] and not c.get("hard") for c in checks)
    return {
        "name": scenario["name"],
        "capability": scenario.get("capability", ""),
        "status": "FAIL" if hard_fail else ("WARN" if warn else "PASS"),
        "checks": checks,
        "tools_used": sorted(tools_used),
        "n_sources": len(sources),
        "turn_count": turn_count,
        "answer_preview": joined[:100].replace("\n", " "),
    }


# ────────────────────────────── 流式 /run/stream 冒烟 ──────────────────────────────

def check_stream(base: str, token: str | None, user_id: str, role: str,
                 timeout: float, question: str) -> dict:
    """打一次 SSE，确认协议帧完整：run_started → (token|tool_call) → final → done。"""
    body = json.dumps({"message": question,
                       "session_id": f"stream-{uuid.uuid4().hex[:6]}"}).encode("utf-8")
    req = urllib.request.Request(base.rstrip("/") + "/run/stream", data=body,
                                 method="POST", headers=_base_headers(token, user_id, role))
    counts = {"run_started": 0, "token": 0, "tool_call": 0, "tool_result": 0,
              "final": 0, "done": 0, "interrupt": 0, "error": 0}
    checks: list[dict] = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return {"name": "stream_smoke", "capability": "stream", "status": "FAIL",
                        "checks": [{"check": "HTTP 200", "ok": False, "hard": True,
                                    "detail": f"HTTP {resp.status}"}],
                        "tools_used": [], "n_sources": 0, "turn_count": None,
                        "answer_preview": ""}
            event, data_str = "", ""

            def dispatch(ev: str, ds: str) -> None:
                if ev in counts:
                    counts[ev] += 1
                # final 里带 sources/tools_used（供交叉核对）
                if ev == "final":
                    try:
                        payload = json.loads(ds) if ds else {}
                    except json.JSONDecodeError:
                        payload = {}
                    if payload.get("sources"):
                        counts["tool_result"] += 1  # 记一笔：final 自带 sources 说明链路通
            for raw in resp:                          # 逐行读，SSE 帧以空行分隔
                line = raw.decode("utf-8", "replace").rstrip("\n")
                if line.startswith(":"):             # keep-alive 注释帧
                    continue
                if line == "":
                    if event:
                        dispatch(event, data_str)
                    event, data_str = "", ""
                    continue
                if line.startswith("event:"):
                    event = line[len("event:"):].strip()
                elif line.startswith("data:"):
                    data_str += line[len("data:"):].strip()
            if event:                                # 收尾最后一帧（流末尾可能无空行）
                dispatch(event, data_str)
    except (urllib.error.URLError, OSError) as exc:
        return {"name": "stream_smoke", "capability": "stream", "status": "FAIL",
                "tools_used": [], "n_sources": 0, "turn_count": None, "answer_preview": "",
                "checks": [{"check": "连接", "ok": False, "hard": True, "detail": str(exc)}]}

    checks.append({"check": "收到 run_started", "ok": counts["run_started"] > 0, "hard": True,
                   "detail": str(counts)})
    checks.append({"check": "有产出帧(token/tool_call)",
                   "ok": counts["token"] + counts["tool_call"] > 0, "hard": True,
                   "detail": f"token={counts['token']} tool_call={counts['tool_call']}"})
    checks.append({"check": "收到 final", "ok": counts["final"] > 0, "hard": True, "detail": ""})
    checks.append({"check": "收到 done", "ok": counts["done"] > 0, "hard": True, "detail": ""})
    if counts["error"]:
        checks.append({"check": "无 error 帧", "ok": False, "hard": True, "detail": str(counts)})
    hard_fail = any(not c["ok"] and c.get("hard") for c in checks)
    return {"name": "stream_smoke", "capability": "stream",
            "status": "FAIL" if hard_fail else "PASS", "checks": checks,
            "tools_used": [], "n_sources": 0, "turn_count": None, "answer_preview": ""}


def check_auth_enforced(base: str, user_id: str, timeout: float) -> dict | None:
    """确认 token 模式真的在拦：不带 Authorization 的 /run 必须 401。"""
    try:
        r = http_json(base, "POST", "/run", body={"message": "ping"}, user_id=user_id,
                      timeout=timeout)
    except (urllib.error.URLError, OSError) as exc:
        return {"name": "auth_enforced", "capability": "auth", "status": "FAIL",
                "tools_used": [], "n_sources": 0, "turn_count": None, "answer_preview": "",
                "checks": [{"check": "连接", "ok": False, "hard": True, "detail": str(exc)}]}
    ok = r.status == 401
    return {"name": "auth_enforced", "capability": "auth", "status": "PASS" if ok else "WARN",
            "tools_used": [], "n_sources": 0, "turn_count": None, "answer_preview": "",
            "checks": [{"check": "无 token → 401", "ok": ok, "hard": False,
                        "detail": f"实际 HTTP {r.status}（dev 模式不拦，属正常 WARN）"}]}


# ────────────────────── 本地手搓 ReAct（agent/text_react.py）──────────────────────

def run_turn_local_text(scenario: dict, run_tag: str, timeout: float) -> dict:
    """进程内跑 build_text_react_agent()，用同样判据打分。需要本机 key + 已灌库。"""
    bootstrap_runtime()
    from agent.context import UserContext, reset_current_context, set_current_context
    from agent.text_react import build_text_react_agent

    agent = build_text_react_agent()
    tools_used: set[str] = set()
    finals: list[str] = []
    sources: list[str] = []
    err = ""
    try:
        for turn in scenario["turns"]:
            ctx = UserContext(user_id=f"local-{run_tag}", thread_id=f"{run_tag}-{scenario['name']}",
                              role="user")
            tok = set_current_context(ctx)
            try:
                res = agent.invoke(
                    {"messages": [{"role": "user", "content": turn["text"]}]},
                    config={"configurable": {"thread_id": ctx.thread_id}},
                    context=ctx,
                )
            finally:
                reset_current_context(tok)
            for m in res.get("messages", []):
                for tc in (getattr(m, "tool_calls", None) or []):
                    tools_used.add(tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", ""))
                if getattr(m, "type", "") == "ai" and not getattr(m, "tool_calls", None):
                    c = getattr(m, "content", "")
                    finals.append(c if isinstance(c, str) else str(c))
                # search_docs 的 ToolMessage 带结构化 artifact（{"sources": [...]}），兼容旧 list 形态
                art = getattr(m, "artifact", None)
                if isinstance(art, dict) and isinstance(art.get("sources"), list):
                    sources += [str(x) for x in art["sources"]]
                elif isinstance(art, list):
                    sources += [str(x) for x in art]
    except Exception as exc:  # noqa: BLE001 —— 本地模式把异常如实记成失败
        err = f"{type(exc).__name__}: {exc}"
    return _score(scenario, tools_used, sources, finals, None, not err, err)


# ────────────────────────────── 主流程 ──────────────────────────────

def load_scenarios(path: str | None, only: str | None) -> list[dict]:
    scenarios = load_json(path) if path else list(DEFAULT_SCENARIOS)
    if isinstance(scenarios, dict):                    # 允许 {"scenarios": [...]}
        scenarios = scenarios.get("scenarios", [])
    if only:
        scenarios = [s for s in scenarios if s.get("capability") == only]
    return scenarios


def main() -> None:
    ensure_utf8()
    ap = argparse.ArgumentParser(description="线上服务自动化测试（RAG + ReAct + SSE）")
    ap.add_argument("--base-url", default=os.getenv("AGENT_LIVE_BASE_URL", "http://127.0.0.1:8000"),
                    help="被测服务地址（默认读 AGENT_LIVE_BASE_URL，回退本机）")
    ap.add_argument("--token", default=os.getenv("AGENT_SERVICE_TOKEN", "").strip() or None,
                    help="Bearer token 裸值（默认读 AGENT_SERVICE_TOKEN；勿写命令行历史）")
    ap.add_argument("--user-id", default=os.getenv("AGENT_LIVE_USER_ID", "live-check"))
    ap.add_argument("--role", default=os.getenv("AGENT_LIVE_ROLE", "user"), choices=["user", "admin"])
    ap.add_argument("--timeout", type=float, default=120.0, help="单次请求超时秒（模型慢时调大）")
    ap.add_argument("--health-wait", type=float, default=180.0, help="等待 /health 就绪的上限秒")
    ap.add_argument("--scenarios", default=None, help="自定义场景 JSON（覆盖内置默认）")
    ap.add_argument("--only", default=None, choices=["rag", "react"], help="只跑某能力")
    ap.add_argument("--query", default=None, help="单发一问冒烟（跳过场景集，直接跑 rag+react 判据）")
    ap.add_argument("--no-stream", action="store_true", help="跳过 SSE 流式检查")
    ap.add_argument("--no-auth-check", action="store_true", help="跳过 401 负向检查")
    ap.add_argument("--react-mode", default="http", choices=["http", "local-text"],
                    help="react 走线上工具循环(http) 还是本地手搓图(local-text)")
    ap.add_argument("--dry", action="store_true", help="只预览场景，不发任何请求")
    args = ap.parse_args()

    if args.query:
        scenarios = [{
            "name": "custom_query", "capability": "rag",
            "turns": [{"text": args.query}],
            "expect": {"calls_tool": ["search_docs"], "require_sources": True, "require_answer": True},
        }]
    else:
        scenarios = load_scenarios(args.scenarios, args.only)

    if args.dry:
        print(f"预览 {len(scenarios)} 个场景（不发请求）：")
        for s in scenarios:
            exp = s.get("expect", {})
            print(f"  • [{s.get('capability','')}] {s['name']}"
                  f"  → 问：{s['turns'][0]['text'][:40]}…"
                  + (f"  要求工具={exp.get('calls_tool')}" if exp.get("calls_tool") else ""))
        return

    run_tag = stamp()
    print(f"\n目标服务：{args.base_url}   auth_mode=token? 见 /health   run={run_tag}")
    print("（首次线上调用可能要等 torch/embedding 冷启动，别急）")

    # 1) 就绪门
    auth_rec: dict | None = None
    if args.react_mode == "http":
        ok, info = wait_for_health(args.base_url, args.token, args.health_wait)
        if not ok:
            print(f"\n❌ 服务未就绪：{info}")
            print("   排查：端口/防火墙是否放行；docker compose logs 看构建是否失败；"
                  "503 且 detail 含'构建失败'通常是缺 ANTHROPIC_API_KEY 或向量库/BM25 不在。")
            sys.exit(2)
        auth_mode = info.get("auth_mode") if isinstance(info, dict) else "?"
        print(f"✅ 就绪：model={info.get('model')} backend={info.get('memory_backend')} "
              f"auth={auth_mode} concurrency={info.get('max_concurrency')}")

        # 2) 鉴权负向：确认 token 模式真在拦（401）
        if not args.no_auth_check and auth_mode == "token":
            auth_rec = check_auth_enforced(args.base_url, args.user_id, min(args.timeout, 30))
            print(f"[auth] 无 token 访问 → {auth_rec['status']}（{auth_rec['checks'][0]['detail']}）")
            if "401" not in auth_rec["checks"][0]["detail"] and auth_rec["status"] == "FAIL":
                print("   ❌ 期望 401 却没有：可能 base-url 指错/反代吞了鉴权。")
        if auth_mode == "token" and not args.token:
            print("\n⚠️  auth=token 但未提供 --token / AGENT_SERVICE_TOKEN，正向请求将全部 401。")

    # 3) 场景执行
    records: list[dict] = []
    if auth_rec:
        records.append(auth_rec)
    for s in scenarios:
        use_local = args.react_mode == "local-text" and s.get("capability") == "react"
        if use_local:
            rec = run_turn_local_text(s, run_tag, args.timeout)
        elif args.react_mode == "local-text":
            rec = run_turn_local_text(s, run_tag, args.timeout)   # 全本地（rag 也走本地图）
        else:
            rec = run_turn_http(args.base_url, s, args.token, args.user_id,
                                args.role, run_tag, args.timeout)
        records.append(rec)
        flag = {"PASS": "✅", "WARN": "⚠️ ", "FAIL": "❌"}[rec["status"]]
        print(f"{flag} [{rec['capability']}] {rec['name']}  tools={rec['tools_used']} "
              f"sources={rec['n_sources']}")
        for c in rec["checks"]:
            if not c["ok"]:
                mark = "✗" if c.get("hard") else "·"
                print(f"     {mark} {c['check']}：{c['detail']}")

    # 4) SSE 流式冒烟
    if args.react_mode == "http" and not args.no_stream:
        srec = check_stream(args.base_url, args.token, args.user_id, args.role,
                            args.timeout, "用一句话说明 SummarizationMiddleware 的作用。")
        records.append(srec)
        print(f"{'✅' if srec['status']=='PASS' else '❌'} [stream] SSE 帧完整性 → {srec['status']}")
        for c in srec["checks"]:
            if not c["ok"]:
                print(f"     ✗ {c['check']}：{c['detail']}")

    render_table("线上服务测试结果",
                 ["scenario", "cap", "status", "tools", "sources", "答案预览"],
                 [[r["name"], r["capability"], r["status"], ",".join(r["tools_used"]) or "-",
                   r["n_sources"], r["answer_preview"][:30]] for r in records])

    out_dir = ensure_results_dir("live")
    out = out_dir / f"{run_tag}.jsonl"
    write_jsonl(out, records)
    print(f"\n结果已写：{out}")

    n_fail = sum(1 for r in records if r["status"] == "FAIL")
    n_warn = sum(1 for r in records if r["status"] == "WARN")
    print(f"总计：{len(records)} 项，PASS {len(records)-n_fail-n_warn} / WARN {n_warn} / FAIL {n_fail}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
