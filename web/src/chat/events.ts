// SSE 事件契约 —— 唯一事实源在后端 service/events.py 的 EVENT_TYPES。
// 改协议必须两边同步改；这里手写对齐（教训：曾出现过文档/前端承诺与后端实现脱节）。
export const EVENT_TYPES = [
  'run_started',
  'token',
  'reasoning_content',
  'tool_call',
  'tool_progress',
  'tool_result',
  'state_update',
  'interrupt',
  'final',
  'error',
  'done',
] as const

export type SseEventName = (typeof EVENT_TYPES)[number]

/** interrupt 事件 / GET /threads/{id} 里的单条待审批工具调用 */
export interface ActionRequest {
  name: string
  args?: Record<string, unknown>
  description?: string
}

/** HITL type=edit 时修改后的工具调用（对齐 LangChain HumanInTheLoopMiddleware） */
export interface EditedAction {
  name: string
  args: Record<string, unknown>
}

/** POST /resume 的决策项；type=edit 必须带 edited_action（service/schemas.py 的 Decision 同约定） */
export interface Decision {
  type: 'approve' | 'edit' | 'reject'
  edited_action?: EditedAction
}

export interface RunStartedData {
  run_id?: string
  thread_id: string
  user_id: string
  role: string
}

export interface FinalData {
  answer?: string
  reasoning?: string
  tools_used?: string[]
  sources?: string[]
  interrupted?: boolean
  cancelled?: boolean
  turn_count?: number
}
