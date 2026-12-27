// 一轮对话的驱动核心：POST /run/stream（或 /resume）→ 消费 SSE → 落到消息时间线，
// 同时支持从左侧历史会话列表切换并恢复指定 thread 的 checkpoint 消息。
import { useCallback, useRef, useState } from 'react'

import { apiFetch, errorDetail, getSessionId, newSessionId, setSessionId } from '../auth/api'
import type { ActionRequest, Decision, FinalData, RunStartedData } from './events'
import { readSse } from './sse'
import type { ChatItem } from './types'

export interface AgentChat {
  items: ChatItem[]
  busy: boolean
  loadingThread: boolean
  threadId: string | null
  sessionId: string
  pendingActions: ActionRequest[] | null
  sendMessage: (text: string) => void
  resume: (decisions: Decision[]) => void
  stop: () => void
  startNewSession: () => void
  loadThread: (targetThreadId: string, currentUserId: string | null) => Promise<void>
}

interface SerializedThreadMessage {
  role: string
  name?: string | null
  text?: string
  tool_calls?: Array<{ name?: string; args?: Record<string, unknown> }>
  sources?: string[]
}

interface ThreadStatePayload {
  thread_id: string
  messages: SerializedThreadMessage[]
  pending_interrupts?: Array<{ value?: { action_requests?: ActionRequest[] } }>
}

export function useAgentChat(options?: { onTurnFinished?: () => void }): AgentChat {
  const [items, setItems] = useState<ChatItem[]>([])
  const [busy, setBusy] = useState(false)
  const [loadingThread, setLoadingThread] = useState(false)
  const [threadId, setThreadId] = useState<string | null>(null)
  const [sessionId, setSessionIdState] = useState<string>(getSessionId)
  const [pendingActions, setPendingActions] = useState<ActionRequest[] | null>(null)

  const idRef = useRef(0)
  const abortRef = useRef<AbortController | null>(null)
  const bubbleRef = useRef<{ id: number; text: string; reasoning: string } | null>(null)
  const rafRef = useRef<number | null>(null)
  const streamedAnswerRef = useRef(false)
  const streamedReasoningRef = useRef(false)
  const onTurnFinishedRef = useRef(options?.onTurnFinished)
  onTurnFinishedRef.current = options?.onTurnFinished

  const nextId = () => ++idRef.current

  const pushItem = useCallback((item: ChatItem) => {
    setItems((prev) => [...prev, item])
  }, [])

  const flushBubble = useCallback(() => {
    const bubble = bubbleRef.current
    if (!bubble) return
    const { id, text, reasoning } = bubble
    setItems((prev) =>
      prev.map((it) => (it.id === id && it.kind === 'assistant' ? { ...it, text, reasoning } : it)),
    )
  }, [])

  const ensureBubble = useCallback(() => {
    if (bubbleRef.current) return bubbleRef.current
    const id = nextId()
    const created = { id, text: '', reasoning: '' }
    bubbleRef.current = created
    setItems((prev) => [...prev, { id, kind: 'assistant', text: '', reasoning: '', streaming: true }])
    return created
  }, [])

  const sealBubble = useCallback(() => {
    if (rafRef.current != null) {
      cancelAnimationFrame(rafRef.current)
      rafRef.current = null
    }
    const bubble = bubbleRef.current
    if (!bubble) return
    bubbleRef.current = null
    const { id, text, reasoning } = bubble
    if (!text && !reasoning) {
      setItems((prev) => prev.filter((it) => it.id !== id))
    } else {
      setItems((prev) =>
        prev.map((it) =>
          it.id === id && it.kind === 'assistant'
            ? { ...it, text, reasoning, streaming: false }
            : it,
        ),
      )
    }
  }, [])

  const scheduleFlush = useCallback(() => {
    if (rafRef.current != null) return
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
          const chunk = String((data as { text?: string }).text ?? '')
          if (!chunk) break
          streamedAnswerRef.current = true
          ensureBubble().text += chunk
          scheduleFlush()
          break
        }
        case 'reasoning_content': {
          const chunk = String((data as { text?: string }).text ?? '')
          if (!chunk) break
          streamedReasoningRef.current = true
          ensureBubble().reasoning += chunk
          scheduleFlush()
          break
        }
        case 'tool_call': {
          sealBubble()
          pushItem({
            id: nextId(),
            kind: 'tool',
            toolKind: 'call',
            title: `调用工具 ${String((data as { name?: string }).name ?? '?')} ${JSON.stringify(
              (data as { args?: unknown }).args ?? {},
            )}`,
          })
          break
        }
        case 'tool_progress': {
          sealBubble()
          const p = (data as { data?: Record<string, unknown> }).data ?? {}
          const titled =
            typeof p.step === 'number' && typeof p.total === 'number'
              ? `${String(p.event ?? '进度')} ${p.step}/${p.total}`
              : JSON.stringify(p)
          pushItem({ id: nextId(), kind: 'tool', toolKind: 'progress', title: titled })
          break
        }
        case 'tool_result': {
          sealBubble()
          const d = data as { name?: string; sources?: string[] }
          pushItem({
            id: nextId(),
            kind: 'tool',
            toolKind: 'done',
            title: `${d.name ?? 'tool'} 返回结果`,
            sources: d.sources && d.sources.length ? d.sources : undefined,
          })
          break
        }
        case 'state_update': {
          sealBubble()
          pushItem({
            id: nextId(),
            kind: 'tool',
            toolKind: 'state',
            title: `状态更新 ${JSON.stringify(data)}`,
          })
          break
        }
        case 'interrupt': {
          sealBubble()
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
          if (!streamedAnswerRef.current && d.answer) {
            ensureBubble().text = d.answer
          }
          if (!streamedReasoningRef.current && d.reasoning) {
            ensureBubble().reasoning = d.reasoning
          }
          sealBubble()
          if (d.cancelled) {
            pushItem({ id: nextId(), kind: 'system', text: '本次回复已停止' })
          }
          break
        }
        case 'error': {
          sealBubble()
          const d = data as { detail?: string; error_type?: string }
          pushItem({
            id: nextId(),
            kind: 'error',
            text: `错误 [${d.error_type ?? '?'}]：${d.detail ?? ''}`,
          })
          break
        }
        default:
          break
      }
    },
    [ensureBubble, pushItem, scheduleFlush, sealBubble],
  )

  const run = useCallback(
    async (url: string, body: unknown) => {
      setBusy(true)
      streamedAnswerRef.current = false
      streamedReasoningRef.current = false
      const controller = new AbortController()
      abortRef.current = controller
      try {
        const resp = await apiFetch(url, {
          method: 'POST',
          body: JSON.stringify(body),
          signal: controller.signal,
        })
        if (!resp.ok) {
          const detail = await errorDetail(resp, `HTTP ${resp.status}`)
          pushItem({ id: nextId(), kind: 'error', text: detail })
        } else {
          await readSse(resp, handleEvent)
        }
      } catch (err) {
        sealBubble()
        if ((err as Error).name === 'AbortError') {
          pushItem({ id: nextId(), kind: 'system', text: '已停止接收响应' })
        } else {
          pushItem({ id: nextId(), kind: 'error', text: `请求失败：${(err as Error).message}` })
        }
      } finally {
        sealBubble()
        abortRef.current = null
        setBusy(false)
        onTurnFinishedRef.current?.()
      }
    },
    [handleEvent, pushItem, sealBubble],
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
    setSessionIdState(newSessionId())
  }, [busy])

  const loadThread = useCallback(
    async (targetThreadId: string, currentUserId: string | null) => {
      if (busy) return
      setLoadingThread(true)
      setPendingActions(null)
      try {
        const resp = await apiFetch(`/threads/${encodeURIComponent(targetThreadId)}?limit=100`)
        if (!resp.ok) {
          const detail = await errorDetail(resp, `加载历史会话失败（HTTP ${resp.status}）`)
          setItems([{ id: nextId(), kind: 'error', text: detail }])
          return
        }
        const data = (await resp.json()) as ThreadStatePayload
        const restored: ChatItem[] = []
        for (const m of data.messages ?? []) {
          if (m.role === 'user') {
            if (m.text) restored.push({ id: nextId(), kind: 'user', text: m.text })
          } else if (m.role === 'assistant') {
            if (m.tool_calls && m.tool_calls.length > 0) {
              for (const tc of m.tool_calls) {
                restored.push({
                  id: nextId(),
                  kind: 'tool',
                  toolKind: 'call',
                  title: `调用工具 ${tc.name ?? '?'} ${JSON.stringify(tc.args ?? {})}`,
                })
              }
            }
            if (m.text) {
              restored.push({ id: nextId(), kind: 'assistant', text: m.text, streaming: false })
            }
          } else if (m.role === 'tool') {
            restored.push({
              id: nextId(),
              kind: 'tool',
              toolKind: 'done',
              title: `${m.name ?? 'tool'} 返回结果`,
              sources: m.sources && m.sources.length ? m.sources : undefined,
            })
          }
        }

        // 恢复未完成的 HITL 中断动作
        const pendingReqs: ActionRequest[] = []
        for (const intr of data.pending_interrupts ?? []) {
          const reqs = intr?.value?.action_requests
          if (Array.isArray(reqs)) pendingReqs.push(...reqs)
        }

        const prefix = currentUserId ? `${currentUserId}:` : ''
        const nextSid =
          prefix && targetThreadId.startsWith(prefix)
            ? targetThreadId.slice(prefix.length)
            : targetThreadId.includes(':')
              ? targetThreadId.slice(targetThreadId.indexOf(':') + 1)
              : targetThreadId

        setSessionId(nextSid)
        setSessionIdState(nextSid)
        setThreadId(data.thread_id || targetThreadId)
        setItems(restored)
        setPendingActions(pendingReqs.length > 0 ? pendingReqs : null)
      } catch (err) {
        setItems([{ id: nextId(), kind: 'error', text: `加载会话失败：${(err as Error).message}` }])
      } finally {
        setLoadingThread(false)
      }
    },
    [busy],
  )

  return {
    items,
    busy,
    loadingThread,
    threadId,
    sessionId,
    pendingActions,
    sendMessage,
    resume,
    stop,
    startNewSession,
    loadThread,
  }
}
