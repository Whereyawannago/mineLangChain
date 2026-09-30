// 对话页：header（身份/thread/就绪状态）+ 消息时间线 + HITL 面板 + 输入区。
// 布局与状态语义对齐 service/static/index.html，交互细节见 useAgentChat / useHealthPolling。
import { type FormEvent, useState } from 'react'

import { useAuth } from '../auth/AuthContext'
import { HitlPanel } from '../chat/HitlPanel'
import { MessageList } from '../chat/MessageList'
import { useAgentChat } from '../chat/useAgentChat'
import { useHealthPolling } from '../chat/useHealthPolling'

export function ChatPage() {
  const { userId, role, logout } = useAuth()
  const health = useHealthPolling()
  const chat = useAgentChat()
  const [input, setInput] = useState('')

  const canSend = health.ready && !chat.busy
  const sendDisabled = chat.busy || !input.trim() || !health.ready

  const onSubmit = (e: FormEvent) => {
    e.preventDefault()
    chat.sendMessage(input)
    setInput('')
  }

  return (
    <div className="chat-layout">
      <div id="header">
        <h1>mineLangChain Agent</h1>
        <span className="badge">
          {userId} · {role}
        </span>
        <span className="badge">{chat.threadId ?? `session ${chat.sessionId}`}</span>
        <span className="badge">{health.badge}</span>
        <button id="new-session" disabled={chat.busy} onClick={chat.startNewSession}>
          新会话
        </button>
        <button id="logout" onClick={logout}>
          登出
        </button>
      </div>

      <MessageList items={chat.items} />

      {chat.pendingActions && (
        <HitlPanel
          requests={chat.pendingActions}
          disabled={chat.busy}
          onDecide={chat.resume}
        />
      )}

      <form id="input-area" onSubmit={onSubmit}>
        <input
          type="text"
          placeholder={
            !health.ready
              ? 'agent 尚未就绪，请稍候…'
              : chat.pendingActions
                ? '请先在上方完成工具审批…'
                : '输入消息，Enter 发送…'
          }
          value={input}
          disabled={!canSend}
          onChange={(e) => setInput(e.target.value)}
          autoFocus
        />
        {chat.busy ? (
          <button type="button" id="stop-btn" onClick={chat.stop}>
            停止
          </button>
        ) : (
          <button type="submit" disabled={sendDisabled}>
            发送
          </button>
        )}
      </form>
    </div>
  )
}
