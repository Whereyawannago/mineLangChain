// 会话日志监控 API 客户端 —— 统一走 apiFetch 自动携带 JWT Bearer token。
import { apiFetch, errorDetail } from '../auth/api'
import type { LogsSummary, RunLogItem, SessionCheckpoint, SessionSummaryItem } from './types'

function buildQuery(params: Record<string, string | number | undefined | null>): string {
  const qs = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && String(v).trim() !== '') {
      qs.set(k, String(v).trim())
    }
  }
  const s = qs.toString()
  return s ? `?${s}` : ''
}

export async function fetchLogsSummary(userId?: string): Promise<LogsSummary> {
  const resp = await apiFetch(`/api/logs/summary${buildQuery({ user_id: userId })}`)
  if (!resp.ok) throw new Error(await errorDetail(resp, `获取概览失败（HTTP ${resp.status}）`))
  return (await resp.json()) as LogsSummary
}

export async function fetchSessions(params: {
  status?: string
  userId?: string
  q?: string
  limit?: number
}): Promise<SessionSummaryItem[]> {
  const resp = await apiFetch(
    `/api/logs/sessions${buildQuery({
      status: params.status,
      user_id: params.userId,
      q: params.q,
      limit: params.limit ?? 80,
    })}`,
  )
  if (!resp.ok) throw new Error(await errorDetail(resp, `获取会话列表失败（HTTP ${resp.status}）`))
  const data = (await resp.json()) as { sessions: SessionSummaryItem[] }
  return data.sessions ?? []
}

export async function fetchRuns(params: {
  threadId?: string
  status?: string
  userId?: string
  limit?: number
}): Promise<RunLogItem[]> {
  const resp = await apiFetch(
    `/api/logs/runs${buildQuery({
      thread_id: params.threadId,
      status: params.status,
      user_id: params.userId,
      limit: params.limit ?? 80,
    })}`,
  )
  if (!resp.ok) throw new Error(await errorDetail(resp, `获取轮次日志失败（HTTP ${resp.status}）`))
  const data = (await resp.json()) as { runs: RunLogItem[] }
  return data.runs ?? []
}

export async function fetchSessionCheckpoint(threadId: string): Promise<SessionCheckpoint> {
  const resp = await apiFetch(`/api/logs/sessions/${encodeURIComponent(threadId)}/checkpoint`)
  if (!resp.ok) throw new Error(await errorDetail(resp, `读取 Checkpoint 失败（HTTP ${resp.status}）`))
  return (await resp.json()) as SessionCheckpoint
}
