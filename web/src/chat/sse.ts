// SSE 帧读取 —— 从 service/static/index.html 的 readSse 移植。
// 为什么不用 EventSource：它不支持 POST、不支持自定义 header（Authorization 带不进去）。
import type { SseEventName } from './events'

type FrameHandler = (type: SseEventName | 'message', data: Record<string, unknown>) => void

export async function readSse(resp: Response, onEvent: FrameHandler): Promise<void> {
  const body = resp.body
  if (!body) return
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const parts = buffer.split('\n\n')
    buffer = parts.pop() ?? ''
    for (const part of parts) {
      if (!part.trim()) continue
      let type = 'message'
      let dataStr = ''
      for (const line of part.split('\n')) {
        if (line.startsWith(':')) continue // keep-alive 注释帧
        if (line.startsWith('event: ')) type = line.slice(7).trim()
        else if (line.startsWith('data: ')) dataStr += line.slice(6)
      }
      let data: Record<string, unknown> = {}
      try {
        data = dataStr ? JSON.parse(dataStr) : {}
      } catch {
        // 半截帧：忽略，等下一块补齐（与原调试台同容错策略）
      }
      onEvent(type as SseEventName, data)
    }
  }
}
