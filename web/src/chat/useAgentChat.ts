// 一轮对话的驱动核心：POST /run/stream（或 /resume）→ 消费 SSE → 落到消息时间线。
// 从 index.html 的 post/handleEvent/decide 移植，语义逐条对齐：
//   * token 增量拼进本轮唯一的 assistant 气泡，rAF 节流重绘（后台标签页被节流时，
//     final / finally 必须直刷一次兜底）；
//   * 「停止」= AbortController.abort() 断读流 —— 后端 runner 靠断连检测停 worker
//     （service/runner.py），前端只负责 UI 复位与提示，不假装能替服务端收尾；
//   * interrupt 事件 → 存 action_requests 交给 HITL 面板，决策走 POST /resume 带 thread_id。
import { useCallback, useRef, useState } from 'react'

import { apiFetch, getSessionId, newSessionId } from '../auth/api'
import type { ActionRequest, Decision, FinalData, RunStartedData } from './events'
import { readSse } from './sse'
import type { ChatItem } from './types'

export interface AgentChat {
  items: ChatItem[]
  busy: boolean
  threadId: string | null
  sessionId: string
  pendingActions: ActionRequest[] | null
  sendMessage: (text: string) => void
  resume: (decisions: Decision[]) => void
  stop: () => void
  startNewSession: () => void
}

export function useAgentChat(): AgentChat {
  const [items, setItems] = useState<ChatItem[]>([])
  const [busy, setBusy] = useState(false)
  const [threadId, setThreadId] = useState<string | null>(null)
  const [sessionId, setSessionId] = useState<string>(getSessionId)
  const [pendingActions, setPendingActions] = useState<ActionRequest[] | null>(null)

  const idRef = useRef(0)
  const abortRef = useRef<AbortController | null>(null)
  // 当前 assistant 气泡：{id, text, reasoning} 用 ref 累加，setState 只做节流快照 ——
  // 每个 token 触发一次 React 渲染会在长回答上拖住主线程（等价原型的 _raw + rAF）。
  const bubbleRef = useRef<{ id: number; text: string; reasoning: string } | null>(null)
  const rafRef = useRef<number | null>(null)

  const nextId = () => ++idRef.current

  const pushItem = useCallback((item: ChatItem) => {
    setItems((prev) => [...prev, item])
  }, [])

  const flushBubble = useCallback(() => {
    const bubble = bubbleRef.current
    if (!bubble) return
    const { text, reasoning } = bubble
    setItems((prev) =>
      prev.map((it) =>
        it.id === bubble.id && it.kind === 'assistant' ? { ...it, text, reasoning } : it,
      ),
    )
  }, [])

  const scheduleFlush = useCallback(() => {
    if (rafRef.current != null) return // 已排队：合并这一帧内的所有 token
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = null
      flushBubble()
    })
  }, [flushBubble])

  const handleEvent = useCallback(
    (type: string, data: Record<string, unknown>) => {
      switch (type) {
        case 'run_started': {
          const d = data as unknown as RunStartedData
          setThreadId(d.thread_id)
          break
        }
        case 'token': {
          if (bubbleRef.current) {
            bubbleRef.current.text += String((data as { text?: string }).text ?? '')
            scheduleFlush()
          }
          break
        }
        case 'reasoning_content': {
          // 思考增量：拼进同一气泡的 reasoning 字段 —— 渲染层把它装进独立容器
          // （背景色 + 小两号字体），与回答正文彻底分开。
          if (bubbleRef.current) {
            bubbleRef.current.reasoning += String((data as { text?: string }).text ?? '')
            scheduleFlush()
          }
          break
        }
        case 'tool_call': {
          pushItem({
            id: nextId(),
            kind: 'tool',
            title: `⚙ 调用工具 ${String((data as { name?: string }).name ?? '?')} ${JSON.stringify(
              (data as { args?: unknown }).args ?? {},
            )}`,
          })
          break
        }
        case 'tool_progress': {
          const p = (data as { data?: Record<string, unknown> }).data ?? {}
          const titled =
            typeof p.step === 'number' && typeof p.total === 'number'
              ? `… ${String(p.event ?? 'progress')} ${p.step}/${p.total}`
              : `… ${JSON.stringify(p)}`
          pushItem({ id: nextId(), kind: 'tool', title: titled })
          break
        }
        case 'tool_result': {
          const d = data as { name?: string; sources?: string[] }
          pushItem({
            id: nextId(),
            kind: 'tool',
            title: `✓ ${d.name ?? 'tool'} 返回`,
            sources: d.sources && d.sources.length ? d.sources : undefined,
          })
          break
        }
        case 'state_update': {
          pushItem({ id: nextId(), kind: 'tool', title: `◇ state ${JSON.stringify(data)}` })
          break
        }
        case 'interrupt': {
          const reqs = (data as { action_requests?: ActionRequest[] }).action_requests ?? []
          setPendingActions(reqs)
          pushItem({
            id: nextId(),
            kind: 'system',
            text: `对话已暂停，等待审批（${reqs.length} 条工具调用）`,
          })
          break
        }
        case 'final': {
          const d = data as unknown as FinalData
          // token 一帧没收过（整轮走工具）时用 final 的全量兑底；思考同理
          // （正常路径下 reasoning_content 已逐段累加，final 的 reasoning 只是兜底）。
          if (bubbleRef.current) {
            if (!bubbleRef.current.text && d.answer) bubbleRef.current.text = d.answer
            if (!bubbleRef.current.reasoning && d.reasoning) bubbleRef.current.reasoning = d.reasoning
          }
          flushBubble()
          if (d.cancelled) {
            pushItem({ id: nextId(), kind: 'system', text: '本次 run 已被取消（连接断开）' })
          } else if (d.turn_count != null) {
            const tools = d.tools_used && d.tools_used.length ? ` · 工具 ${d.tools_used.join(', ')}` : ''
            pushItem({ id: nextId(), kind: 'system', text: `本轮结束 · 累计消息 ${d.turn_count} 条${tools}` })
          }
          break
        }
        case 'error': {
          const d = data as { detail?: string; error_type?: string }
          pushItem({ id: nextId(), kind: 'error', text: `错误[${d.error_type ?? '?'}]：${d.detail ?? ''}` })
          break
        }
        default:
          // done / 未知事件：忽略（词汇表外的事件不该炸 UI）
          break
      }
    },
    [flushBubble, pushItem, scheduleFlush],
  )

  const run = useCallback(
    async (url: string, body: unknown) => {
      setBusy(true)
      const controller = new AbortController()
      abortRef.current = controller
      const bubbleId = nextId()
      bubbleRef.current = { id: bubbleId, text: '', reasoning: '' }
      pushItem({ id: bubbleId, kind: 'assistant', text: '', streaming: true })
      try {
        const resp = await apiFetch(url, {
          method: 'POST',
          body: JSON.stringify(body),
          signal: controller.signal,
        })
        if (!resp.ok) {
          const text = await resp.text().catch(() => '')
          pushItem({ id: nextId(), kind: 'error', text: `HTTP ${resp.status}：${text.slice(0, 300)}` })
        } else {
          await readSse(resp, handleEvent)
        }
      } catch (err) {
        if ((err as Error).name === 'AbortError') {
          pushItem({ id: nextId(), kind: 'system', text: '已停止接收（服务端 worker 随断连收尾）' })
        } else {
          pushItem({ id: nextId(), kind: 'error', text: `请求失败：${(err as Error).message}` })
        }
      } finally {
        if (rafRef.current != null) {
          cancelAnimationFrame(rafRef.current)
          rafRef.current = null
        }
        const bubble = bubbleRef.current
        if (bubble) {
          // 后台标签页 rAF 不触发：收尾必须直刷一次，再把空气泡移除
          // （只有思考没正文也算有内容 —— 思考框该留着，别把这一轮抹没）
          flushBubble()
          if (!bubble.text && !bubble.reasoning) setItems((prev) => prev.filter((it) => it.id !== bubble.id))
          else
            setItems((prev) =>
              prev.map((it) => (it.id === bubble.id && it.kind === 'assistant' ? { ...it, streaming: false } : it)),
            )
        }
        bubbleRef.current = null
        abortRef.current = null
        setBusy(false)
      }
    },
    [flushBubble, handleEvent, pushItem],
  )

  const sendMessage = useCallback(
    (text: string) => {
      const trimmed = text.trim()
      if (!trimmed || busy) return
      pushItem({ id: nextId(), kind: 'user', text: trimmed })
      setPendingActions(null)
      void run('/run/stream', { message: trimmed, session_id: getSessionId() })
    },
    [busy, pushItem, run],
  )

  const resume = useCallback(
    (decisions: Decision[]) => {
      if (!threadId || busy) return
      setPendingActions(null)
      void run('/resume', { thread_id: threadId, decisions })
    },
    [busy, run, threadId],
  )

  const stop = useCallback(() => {
    abortRef.current?.abort()
  }, [])

  const startNewSession = useCallback(() => {
    if (busy) return
    setItems([])
    setThreadId(null)
    setPendingActions(null)
    setSessionId(newSessionId())
    pushItem({ id: nextId(), kind: 'system', text: '已开启新会话（旧会话的短期记忆仍在服务端）' })
  }, [busy, pushItem])

  return { items, busy, threadId, sessionId, pendingActions, sendMessage, resume, stop, startNewSession }
}
