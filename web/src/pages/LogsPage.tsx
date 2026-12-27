// 会话状态监控日志页（/logs）：实时观察每个 Session（thread_id）与每轮执行状态、
// 工具调用轨迹、首字延迟/耗时、HITL 暂停与 SummarizationMiddleware 压缩情况。
import { useCallback, useEffect, useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'

import { useAuth } from '../auth/AuthContext'
import { fetchLogsSummary, fetchRuns, fetchSessionCheckpoint, fetchSessions } from '../logs/api'
import type { LogsSummary, RunLogItem, SessionCheckpoint, SessionSummaryItem } from '../logs/types'

const STATUS_OPTIONS = [
  { value: '', label: '全部状态' },
  { value: 'running', label: '运行中' },
  { value: 'completed', label: '已完成' },
  { value: 'interrupted', label: 'HITL 暂停' },
  { value: 'error', label: '异常' },
  { value: 'cancelled', label: '已取消' },
] as const

const STATUS_META: Record<string, { label: string; cls: string }> = {
  running: { label: '运行中', cls: 'st-running' },
  completed: { label: '已完成', cls: 'st-completed' },
  interrupted: { label: 'HITL 暂停', cls: 'st-interrupted' },
  cancelled: { label: '已取消', cls: 'st-cancelled' },
  error: { label: '异常', cls: 'st-error' },
}

const KIND_LABEL: Record<string, string> = {
  stream: '流式对话',
  run: '同步调用',
  resume: 'HITL 恢复',
}

function fmtTime(epochSec: number | null | undefined): string {
  if (!epochSec) return '—'
  const d = new Date(epochSec * 1000)
  return d.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  })
}

function fmtMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return '—'
  if (ms < 1000) return `${ms}ms`
  return `${(ms / 1000).toFixed(2)}s`
}

function StatusBadge({ status }: { status: string }) {
  const meta = STATUS_META[status] ?? { label: status, cls: 'st-cancelled' }
  return <span className={`log-pill ${meta.cls}`}>{meta.label}</span>
}

export function LogsPage() {
  const { userId, role, logout } = useAuth()
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()

  const initialThread = searchParams.get('thread') || ''
  const [selectedThread, setSelectedThread] = useState<string>(initialThread)
  const [statusFilter, setStatusFilter] = useState<string>('')
  const [queryText, setQueryText] = useState<string>('')
  const [userFilter, setUserFilter] = useState<string>('')
  const [autoRefresh, setAutoRefresh] = useState<boolean>(true)

  const [summary, setSummary] = useState<LogsSummary | null>(null)
  const [sessions, setSessions] = useState<SessionSummaryItem[]>([])
  const [runs, setRuns] = useState<RunLogItem[]>([])
  const [loading, setLoading] = useState<boolean>(true)
  const [error, setError] = useState<string | null>(null)
  const [lastUpdated, setLastUpdated] = useState<number | null>(null)

  const [expandedEvents, setExpandedEvents] = useState<Record<string, boolean>>({})
  const [expandedReasoning, setExpandedReasoning] = useState<Record<string, boolean>>({})
  const [showCheckpoint, setShowCheckpoint] = useState<boolean>(false)
  const [checkpoint, setCheckpoint] = useState<SessionCheckpoint | null>(null)
  const [checkpointLoading, setCheckpointLoading] = useState<boolean>(false)
  const [checkpointError, setCheckpointError] = useState<string | null>(null)

  const effectiveUserFilter = role === 'admin' ? userFilter.trim() || undefined : undefined

  const refreshAll = useCallback(async () => {
    try {
      const [sum, sess, runList] = await Promise.all([
        fetchLogsSummary(effectiveUserFilter),
        fetchSessions({
          status: statusFilter || undefined,
          userId: effectiveUserFilter,
          q: queryText.trim() || undefined,
        }),
        fetchRuns({
          threadId: selectedThread || undefined,
          status: !selectedThread && statusFilter ? statusFilter : undefined,
          userId: effectiveUserFilter,
        }),
      ])
      setSummary(sum)
      setSessions(sess)
      setRuns(runList)
      setError(null)
      setLastUpdated(Date.now() / 1000)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }, [effectiveUserFilter, queryText, selectedThread, statusFilter])

  useEffect(() => {
    void refreshAll()
  }, [refreshAll])

  useEffect(() => {
    if (!autoRefresh) return
    const timer = window.setInterval(() => {
      void refreshAll()
    }, 3000)
    return () => window.clearInterval(timer)
  }, [autoRefresh, refreshAll])

  const loadCheckpoint = useCallback(async (threadId: string) => {
    if (!threadId) return
    setCheckpointLoading(true)
    setCheckpointError(null)
    try {
      const data = await fetchSessionCheckpoint(threadId)
      setCheckpoint(data)
    } catch (err) {
      setCheckpointError((err as Error).message)
      setCheckpoint(null)
    } finally {
      setCheckpointLoading(false)
    }
  }, [])

  useEffect(() => {
    if (showCheckpoint && selectedThread) {
      void loadCheckpoint(selectedThread)
    } else {
      setCheckpoint(null)
      setCheckpointError(null)
    }
  }, [loadCheckpoint, selectedThread, showCheckpoint])

  const selectThread = (tid: string) => {
    setSelectedThread(tid)
    setShowCheckpoint(false)
    if (tid) setSearchParams({ thread: tid }, { replace: true })
    else setSearchParams({}, { replace: true })
  }

  const toggleEventTrace = (runId: string) => {
    setExpandedEvents((prev) => ({ ...prev, [runId]: !prev[runId] }))
  }

  const toggleReasoning = (runId: string) => {
    setExpandedReasoning((prev) => ({ ...prev, [runId]: !prev[runId] }))
  }

  const activeSession = sessions.find((s) => s.thread_id === selectedThread) ?? null

  return (
    <div className="logs-layout">
      <div id="header">
        <h1>myLangChain · 会话监控日志</h1>
        <span className="badge">
          {userId} · {role}
          {role === 'admin' ? '（全员视图）' : '（本人会话）'}
        </span>
        {lastUpdated && <span className="badge">更新于 {fmtTime(lastUpdated)}</span>}
        <button
          className={autoRefresh ? 'btn-nav active' : 'btn-nav'}
          onClick={() => setAutoRefresh((v) => !v)}
        >
          {autoRefresh ? '自动刷新 3s：开' : '自动刷新：暂停'}
        </button>
        <button className="btn-nav" onClick={() => void refreshAll()}>
          立即刷新
        </button>
        <button id="back-chat" className="btn-nav" onClick={() => navigate('/chat')}>
          返回对话
        </button>
        {role === 'admin' && (
          <button className="btn-nav" onClick={() => navigate('/admin')}>
            管理平台
          </button>
        )}
        <button id="logout" onClick={logout}>
          登出
        </button>
      </div>

      {/* 顶部总览 KPI */}
      <div className="logs-kpi-bar">
        <div className="kpi-card">
          <div className="kpi-label">会话数</div>
          <div className="kpi-value">{summary?.total_sessions ?? '—'}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">总轮次</div>
          <div className="kpi-value">{summary?.total_runs ?? '—'}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">运行中</div>
          <div className="kpi-value kpi-running">{summary?.running_runs ?? '—'}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">HITL 暂停</div>
          <div className="kpi-value kpi-warn">{summary?.interrupted_runs ?? '—'}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">异常轮次</div>
          <div className="kpi-value kpi-error">{summary?.error_runs ?? '—'}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">摘要压缩</div>
          <div className="kpi-value">{summary?.summarized_runs ?? '—'}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">平均耗时 / 首字</div>
          <div className="kpi-value kpi-sm">
            {fmtMs(summary?.avg_duration_ms)} / {fmtMs(summary?.avg_ttft_ms)}
          </div>
        </div>
      </div>

      {error && <div className="logs-banner-error">加载失败：{error}</div>}

      {/* 主区域：左 Session 列表，右每轮明细 */}
      <div className="logs-main">
        <aside className="logs-sidebar">
          <div className="logs-filters">
            <input
              type="text"
              placeholder="搜索 thread_id / 输入关键词…"
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
            />
            {role === 'admin' && (
              <input
                type="text"
                placeholder="按 user_id 过滤（admin）…"
                value={userFilter}
                onChange={(e) => setUserFilter(e.target.value)}
              />
            )}
            <div className="logs-status-pills">
              {STATUS_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  className={`filter-pill${statusFilter === opt.value ? ' active' : ''}`}
                  onClick={() => setStatusFilter(opt.value)}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <div className="logs-session-list">
            <button
              className={`session-item${selectedThread === '' ? ' selected' : ''}`}
              onClick={() => selectThread('')}
            >
              <div className="session-item-top">
                <span className="session-tid">全部会话（按时间流）</span>
                <span className="session-meta-chip">{summary?.total_runs ?? 0} 轮</span>
              </div>
              <div className="session-item-sub">查看所有 session 的最新轮次状态</div>
            </button>

            {loading && sessions.length === 0 && (
              <div className="logs-empty">正在加载会话列表…</div>
            )}
            {!loading && sessions.length === 0 && (
              <div className="logs-empty">暂无匹配的会话日志</div>
            )}

            {sessions.map((s) => (
              <button
                key={s.thread_id}
                className={`session-item${selectedThread === s.thread_id ? ' selected' : ''}`}
                onClick={() => selectThread(s.thread_id)}
              >
                <div className="session-item-top">
                  <span className="session-tid" title={s.thread_id}>
                    {s.thread_id}
                  </span>
                  <StatusBadge status={s.status} />
                </div>
                <div className="session-item-meta">
                  <span>
                    {s.user_id} · {s.role}
                  </span>
                  <span>{s.run_count} 轮</span>
                  {s.last_turn_count != null && <span>消息 {s.last_turn_count}</span>}
                  <span>{fmtMs(s.last_duration_ms)}</span>
                </div>
                {s.last_input && <div className="session-item-preview">{s.last_input}</div>}
                <div className="session-item-foot">
                  <span>{fmtTime(s.last_started_at)}</span>
                  <span className="session-tags">
                    {s.summarized_count > 0 && (
                      <span className="mini-tag tag-summary">摘要×{s.summarized_count}</span>
                    )}
                    {s.error_count > 0 && (
                      <span className="mini-tag tag-err">错×{s.error_count}</span>
                    )}
                  </span>
                </div>
              </button>
            ))}
          </div>
        </aside>

        <section className="logs-detail">
          <div className="logs-detail-header">
            <div>
              <h2>{selectedThread ? `Session：${selectedThread}` : '全部轮次监控流'}</h2>
              <div className="logs-detail-sub">
                {activeSession ? (
                  <>
                    用户 <code>{activeSession.user_id}</code> ({activeSession.role}) · 共{' '}
                    {activeSession.run_count} 轮 · 当前累计消息{' '}
                    {activeSession.last_turn_count ?? '—'} 条
                    {activeSession.tools_used.length > 0 && (
                      <> · 使用工具：{activeSession.tools_used.join(', ')}</>
                    )}
                  </>
                ) : selectedThread ? (
                  '当前筛选条件下暂无该会话轮次'
                ) : (
                  `共展示最近 ${runs.length} 条轮次执行记录`
                )}
              </div>
            </div>

            {selectedThread && (
              <div className="logs-detail-actions">
                <button
                  className="btn-secondary"
                  onClick={() => setShowCheckpoint((v) => !v)}
                >
                  {showCheckpoint ? '收起 Checkpoint 状态' : '查看实时 Checkpoint & 压缩历史'}
                </button>
              </div>
            )}
          </div>

          {showCheckpoint && selectedThread && (
            <div className="checkpoint-panel">
              <div className="checkpoint-panel-head">
                <strong>实时 Checkpointer 状态（{selectedThread}）</strong>
                <button
                  className="btn-xs"
                  disabled={checkpointLoading}
                  onClick={() => void loadCheckpoint(selectedThread)}
                >
                  {checkpointLoading ? '读取中…' : '刷新快照'}
                </button>
              </div>
              {checkpointError && <div className="hitl-edit-error">{checkpointError}</div>}
              {checkpoint && (
                <div className="checkpoint-grid">
                  <div>
                    <div className="cp-section-title">
                      当前状态：消息 {checkpoint.message_count} 条 · 待执行节点{' '}
                      <code>{checkpoint.next.length ? checkpoint.next.join(', ') : '（无）'}</code>
                    </div>
                    {checkpoint.pending_interrupts.length > 0 && (
                      <div className="cp-warn">
                        存在 {checkpoint.pending_interrupts.length} 条未处理的 HITL 中断：
                        <pre>{JSON.stringify(checkpoint.pending_interrupts, null, 2)}</pre>
                      </div>
                    )}
                    <div className="cp-section-title">Checkpoint 历史（观察摘要压缩）</div>
                    {checkpoint.checkpoints.length === 0 ? (
                      <div className="cp-muted">暂无历史快照</div>
                    ) : (
                      <table className="cp-table">
                        <thead>
                          <tr>
                            <th>Checkpoint ID</th>
                            <th>时间</th>
                            <th>消息数</th>
                            <th>Next</th>
                          </tr>
                        </thead>
                        <tbody>
                          {checkpoint.checkpoints.map((cp, idx) => (
                            <tr key={cp.checkpoint_id ?? idx}>
                              <td>
                                <code>{cp.checkpoint_id ? cp.checkpoint_id.slice(0, 12) : '—'}</code>
                              </td>
                              <td>{cp.created_at ?? '—'}</td>
                              <td>{cp.message_count ?? '—'}</td>
                              <td>{cp.next.length ? cp.next.join(', ') : '—'}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    )}
                  </div>
                  <div>
                    <div className="cp-section-title">最近落库消息（{checkpoint.messages.length} 条）</div>
                    <div className="cp-messages">
                      {checkpoint.messages.map((m, i) => (
                        <div key={m.id ?? i} className="cp-msg-row">
                          <span className={`cp-role role-${m.role}`}>
                            {m.role}
                            {m.name ? `:${m.name}` : ''}
                          </span>
                          <span className="cp-msg-text">
                            {m.text || (m.tool_calls ? `tool_calls(${m.tool_calls.map((t) => t.name).join(',')})` : '（空）')}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* 每轮执行卡片 */}
          <div className="runs-list">
            {!loading && runs.length === 0 && (
              <div className="logs-empty">
                还没有可展示的轮次记录。去对话页发一条消息，这里会自动记录每轮状态。
              </div>
            )}

            {runs.map((run, idx) => {
              const turnSeq = selectedThread ? runs.length - idx : null
              const isEventsOpen = Boolean(expandedEvents[run.run_id])
              const isReasonOpen = Boolean(expandedReasoning[run.run_id])

              return (
                <article key={run.run_id} className={`run-card status-${run.status}`}>
                  <div className="run-card-head">
                    <div className="run-card-title">
                      {turnSeq !== null && <span className="turn-badge">第 {turnSeq} 轮</span>}
                      <StatusBadge status={run.status} />
                      <span className="kind-badge">{KIND_LABEL[run.kind] ?? run.kind}</span>
                      {run.summarized && <span className="mini-tag tag-summary">已触发摘要</span>}
                      <code className="run-id" title={run.run_id}>
                        run:{run.run_id.slice(0, 8)}
                      </code>
                      {!selectedThread && (
                        <button
                          className="thread-link"
                          onClick={() => selectThread(run.thread_id)}
                        >
                          {run.thread_id}
                        </button>
                      )}
                    </div>
                    <div className="run-metrics">
                      <span>开始 {fmtTime(run.started_at)}</span>
                      <span>耗时 {fmtMs(run.duration_ms)}</span>
                      <span>首字 {fmtMs(run.first_token_ms)}</span>
                      {run.turn_count != null && <span>累计消息 {run.turn_count}</span>}
                      {run.next.length > 0 && (
                        <span className="metric-next">next: {run.next.join(',')}</span>
                      )}
                    </div>
                  </div>

                  <div className="run-io">
                    <div className="run-io-row">
                      <span className="io-label">输入</span>
                      <div className="io-content">{run.user_input || '（空）'}</div>
                    </div>
                    {run.answer_preview && (
                      <div className="run-io-row">
                        <span className="io-label">输出</span>
                        <div className="io-content">{run.answer_preview}</div>
                      </div>
                    )}
                    {run.reasoning_preview && (
                      <div className="run-io-row">
                        <span className="io-label">思考</span>
                        <div className="io-content">
                          <button
                            className="link-toggle"
                            onClick={() => toggleReasoning(run.run_id)}
                          >
                            {isReasonOpen
                              ? '收起思考过程'
                              : `展开思考过程（${run.reasoning_preview.length} 字）`}
                          </button>
                          {isReasonOpen && (
                            <pre className="reasoning-pre">{run.reasoning_preview}</pre>
                          )}
                        </div>
                      </div>
                    )}
                  </div>

                  {(run.tools_used.length > 0 || run.sources.length > 0) && (
                    <div className="run-artifacts">
                      {run.tools_used.length > 0 && (
                        <div className="artifact-line">
                          <span className="artifact-label">调用工具：</span>
                          {run.tools_used.map((t) => (
                            <code key={t} className="tool-chip">
                              {t}
                            </code>
                          ))}
                        </div>
                      )}
                      {run.sources.length > 0 && (
                        <div className="artifact-line">
                          <span className="artifact-label">RAG 引用（{run.sources.length}）：</span>
                          <span className="sources-inline">{run.sources.join(' · ')}</span>
                        </div>
                      )}
                    </div>
                  )}

                  {run.action_requests.length > 0 && (
                    <div className="run-hitl-box">
                      <strong>HITL 待审批动作（{run.action_requests.length}）：</strong>
                      <pre>{JSON.stringify(run.action_requests, null, 2)}</pre>
                    </div>
                  )}

                  {run.error_type && (
                    <div className="run-error-box">
                      <strong>错误 [{run.error_type}]：</strong>
                      <span>{run.error_detail || '详见服务端日志'}</span>
                    </div>
                  )}

                  <div className="run-card-foot">
                    <button
                      className="link-toggle"
                      onClick={() => toggleEventTrace(run.run_id)}
                    >
                      {isEventsOpen
                        ? `收起事件轨迹（${run.events.length} 条）`
                        : `查看事件轨迹（${run.events.length} 条）`}
                    </button>
                    <span className="run-user-meta">
                      {run.user_id} · {run.role}
                    </span>
                  </div>

                  {isEventsOpen && (
                    <ol className="event-trace">
                      {run.events.map((ev, i) => (
                        <li key={i} className={`trace-item ev-${ev.event}`}>
                          <span className="trace-ts">+{ev.ts_ms}ms</span>
                          <code className="trace-name">{ev.event}</code>
                          <span className="trace-summary">{ev.summary}</span>
                          {ev.detail && (
                            <pre className="trace-detail">
                              {JSON.stringify(ev.detail, null, 2)}
                            </pre>
                          )}
                        </li>
                      ))}
                    </ol>
                  )}
                </article>
              )
            })}
          </div>
        </section>
      </div>
    </div>
  )
}
