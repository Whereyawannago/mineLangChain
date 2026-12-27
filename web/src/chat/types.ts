// 对话消息模型：一条时间线，按 SSE 事件流或历史 checkpoint 还原。
export type ToolKind = 'call' | 'done' | 'progress' | 'state'

export type ChatItem =
  | { id: number; kind: 'user'; text: string }
  | { id: number; kind: 'assistant'; text: string; reasoning?: string; streaming: boolean }
  | { id: number; kind: 'tool'; toolKind?: ToolKind; title: string; sources?: string[] }
  | { id: number; kind: 'system'; text: string }
  | { id: number; kind: 'error'; text: string }
