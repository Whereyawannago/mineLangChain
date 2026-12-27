// 会话日志监控页的数据契约 —— 与后端 service/schemas.py 保持一一对应。

export type RunStatus = 'running' | 'completed' | 'interrupted' | 'cancelled' | 'error'

export interface LogEventItem {
  ts_ms: number
  event: string
  summary: string
  detail?: Record<string, unknown> | null
}

export interface RunLogItem {
  run_id: string
  thread_id: string
  user_id: string
  role: string
  kind: string
  status: RunStatus | string
  started_at: number
  finished_at: number | null
  duration_ms: number | null
  first_token_ms: number | null
  user_input: string
  answer_preview: string
  reasoning_preview: string
  tools_used: string[]
  sources: string[]
  action_requests: Record<string, unknown>[]
  next: string[]
  turn_count: number | null
  summarized: boolean
  error_type: string | null
  error_detail: string | null
  events: LogEventItem[]
}

export interface SessionSummaryItem {
  thread_id: string
  user_id: string
  role: string
  status: RunStatus | string
  run_count: number
  error_count: number
  summarized_count: number
  last_run_id: string
  last_started_at: number
  last_finished_at: number | null
  last_duration_ms: number | null
  last_turn_count: number | null
  last_input: string
  last_error_type: string | null
  has_pending_interrupt: boolean
  tools_used: string[]
}

export interface LogsSummary {
  total_sessions: number
  total_runs: number
  running_runs: number
  completed_runs: number
  interrupted_runs: number
  cancelled_runs: number
  error_runs: number
  summarized_runs: number
  avg_duration_ms: number | null
  avg_ttft_ms: number | null
}

export interface CheckpointSnapshot {
  checkpoint_id: string | null
  created_at: string | null
  next: string[]
  message_count: number | null
}

export interface SerializedMessage {
  id?: string | null
  role: string
  text: string
  name?: string
  tool_calls?: Array<{ id?: string; name?: string; args?: Record<string, unknown> }>
  sources?: string[]
  count?: number
}

export interface SessionCheckpoint {
  thread_id: string
  message_count: number
  next: string[]
  pending_interrupts: Array<{ value: unknown }>
  messages: SerializedMessage[]
  checkpoints: CheckpointSnapshot[]
}
