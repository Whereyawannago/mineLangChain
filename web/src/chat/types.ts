// 对话消息模型：一条时间线，按 SSE 事件流逐步长出。
// assistant 气泡一轮一个（token 增量拼进 text，思考增量拼进 reasoning ——
// 同一个 item 的两个字段，渲染时各自独立容器）；工具卡片/系统/错误各自独立成条 ——
// 与 service/static/index.html 的渲染结构一一对应。
export type ChatItem =
  | { id: number; kind: 'user'; text: string }
  | { id: number; kind: 'assistant'; text: string; reasoning?: string; streaming: boolean }
  | { id: number; kind: 'tool'; title: string; sources?: string[] }
  | { id: number; kind: 'system'; text: string }
  | { id: number; kind: 'error'; text: string }
