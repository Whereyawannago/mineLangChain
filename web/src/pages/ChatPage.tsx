// 对话页（Gemini 风格布局）：左侧可折叠会话列表 + 右侧对话内容区与悬浮输入栏。
import { type FormEvent, useCallback, useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'

import { useAuth } from '../auth/AuthContext'
import { HitlPanel } from '../chat/HitlPanel'
import { MessageList } from '../chat/MessageList'
import { useAgentChat } from '../chat/useAgentChat'
import { useHealthPolling } from '../chat/useHealthPolling'
import {
  IconActivity,
  IconLogout,
  IconMessage,
  IconPlus,
  IconSearch,
  IconSend,
  IconShield,
  IconSidebar,
  IconStop,
} from '../components/Icons'
import { fetchSessions } from '../logs/api'
import type { SessionSummaryItem } from '../logs/types'

function sessionLabel(s: SessionSummaryItem): string {
  const text = (s.last_input || '').trim()
  if (text) return text
  const colon = s.thread_id.indexOf(':')
  return colon >= 0 ? `会话 ${s.thread_id.slice(colon + 1)}` : s.thread_id
}

export function ChatPage() {
  const { userId, role, logout } = useAuth()
  const navigate = useNavigate()
  const health = useHealthPolling()

  const [sidebarOpen, setSidebarOpen] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth >= 900 : true,
  )
  const [sessions, setSessions] = useState<SessionSummaryItem[]>([])
  const [sessionsLoading, setSessionsLoading] = useState(true)
  const [searchText, setSearchText] = useState('')
  const [input, setInput] = useState('')

  const refreshSessions = useCallback(async () => {
    try {
      const list = await fetchSessions({
        userId: userId ?? undefined,
        limit: 60,
      })
      setSessions(list)
    } catch {
      // 侧边栏列表加载失败不阻塞主对话
    } finally {
      setSessionsLoading(false)
    }
  }, [userId])

  const chat = useAgentChat({
    onTurnFinished: () => {
      void refreshSessions()
    },
  })

  useEffect(() => {
    void refreshSessions()
  }, [refreshSessions])

  const filteredSessions = useMemo(() => {
    const q = searchText.trim().toLowerCase()
    if (!q) return sessions
    return sessions.filter(
      (s) =>
        s.thread_id.toLowerCase().includes(q) ||
        (s.last_input || '').toLowerCase().includes(q),
    )
  }, [searchText, sessions])

  const activeTitle = useMemo(() => {
    if (!chat.threadId) return '新对话'
    const found = sessions.find((s) => s.thread_id === chat.threadId)
    return found ? sessionLabel(found) : '当前对话'
  }, [chat.threadId, sessions])

  const canSend = health.ready && !chat.busy && !chat.loadingThread
  const sendDisabled = !canSend || !input.trim()

  const onSubmit = (e: FormEvent) => {
    e.preventDefault()
    if (sendDisabled) return
    chat.sendMessage(input)
    setInput('')
  }

  const onSelectStarter = (prompt: string) => {
    if (!canSend) return
    chat.sendMessage(prompt)
  }

  const onSelectSession = (tid: string) => {
    if (chat.busy) return
    void chat.loadThread(tid, userId)
    if (window.innerWidth < 900) setSidebarOpen(false)
  }

  const onNewChat = () => {
    if (chat.busy) return
    chat.startNewSession()
    if (window.innerWidth < 900) setSidebarOpen(false)
  }

  const avatarChar = (userId || 'U').slice(0, 1).toUpperCase()

  return (
    <div className={`gemini-shell${sidebarOpen ? ' sidebar-open' : ' sidebar-closed'}`}>
      {/* 移动端抽屉遮罩 */}
      {sidebarOpen && (
        <div
          className="sidebar-backdrop"
          aria-hidden="true"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* 左侧边栏：新建对话 + 历史会话列表 + 底部工具导航 */}
      <aside className="chat-sidebar" aria-label="对话列表">
        <div className="sidebar-top">
          <button
            type="button"
            className="icon-btn"
            title="收起侧边栏"
            aria-label="收起侧边栏"
            onClick={() => setSidebarOpen(false)}
          >
            <IconSidebar />
          </button>
          <span className="sidebar-brand">myLangChain</span>
        </div>

        <div className="sidebar-primary-action">
          <button
            type="button"
            id="new-session"
            className="new-chat-btn"
            disabled={chat.busy}
            onClick={onNewChat}
          >
            <IconPlus />
            <span>新建对话</span>
          </button>
        </div>

        <div className="sidebar-search-wrap">
          <IconSearch className="sidebar-search-icon" />
          <input
            type="text"
            className="sidebar-search"
            placeholder="搜索对话"
            value={searchText}
            onChange={(e) => setSearchText(e.target.value)}
          />
        </div>

        <div className="sidebar-section-label">近期对话</div>

        <nav className="sidebar-list" aria-label="近期对话">
          {sessionsLoading && sessions.length === 0 && (
            <div className="sidebar-empty">正在读取会话</div>
          )}
          {!sessionsLoading && filteredSessions.length === 0 && (
            <div className="sidebar-empty">
              {searchText.trim() ? '无匹配对话' : '暂无历史对话'}
            </div>
          )}
          {filteredSessions.map((s) => {
            const isActive = chat.threadId === s.thread_id
            return (
              <button
                key={s.thread_id}
                type="button"
                className={`sidebar-thread${isActive ? ' active' : ''}`}
                disabled={chat.busy}
                title={sessionLabel(s)}
                onClick={() => onSelectSession(s.thread_id)}
              >
                <IconMessage className="sidebar-row-icon" />
                <span className="sidebar-thread-title">{sessionLabel(s)}</span>
                {s.status === 'interrupted' && (
                  <span className="status-dot dot-warn" title="等待审批" />
                )}
                {s.status === 'running' && (
                  <span className="status-dot dot-accent" title="运行中" />
                )}
              </button>
            )
          })}
        </nav>

        <div className="sidebar-footer">
          <button
            type="button"
            id="open-logs"
            className="sidebar-nav-row"
            onClick={() =>
              navigate(chat.threadId ? `/logs?thread=${encodeURIComponent(chat.threadId)}` : '/logs')
            }
          >
            <IconActivity className="sidebar-row-icon" />
            <span>会话日志</span>
          </button>
          {role === 'admin' && (
            <button
              type="button"
              id="open-admin"
              className="sidebar-nav-row"
              onClick={() => navigate('/admin')}
            >
              <IconShield className="sidebar-row-icon" />
              <span>管理平台</span>
            </button>
          )}

          <div className="sidebar-user">
            <span className="user-monogram" aria-hidden="true">
              {avatarChar}
            </span>
            <div className="sidebar-user-meta">
              <div className="sidebar-user-name">{userId}</div>
              <div className="sidebar-user-role">{role}</div>
            </div>
            <button
              type="button"
              id="logout"
              className="icon-btn"
              title="退出登录"
              aria-label="退出登录"
              onClick={logout}
            >
              <IconLogout />
            </button>
          </div>
        </div>
      </aside>

      {/* 右侧主对话舞台 */}
      <div className="chat-stage">
        <header className="stage-topbar">
          <div className="stage-topbar-left">
            {!sidebarOpen && (
              <button
                type="button"
                className="icon-btn"
                title="展开侧边栏"
                aria-label="展开侧边栏"
                onClick={() => setSidebarOpen(true)}
              >
                <IconSidebar />
              </button>
            )}
            <h1 className="stage-title" title={activeTitle}>
              {activeTitle}
            </h1>
          </div>

          <div className="stage-topbar-right">
            <span className="health-indicator" title={health.badge}>
              <span className={`status-dot${health.ready ? ' dot-ok' : ' dot-warn'}`} />
              <span className="health-text">{health.badge}</span>
            </span>
          </div>
        </header>

        <MessageList
          items={chat.items}
          loading={chat.loadingThread}
          busy={chat.busy}
          onPickPrompt={onSelectStarter}
        />

        {chat.pendingActions && (
          <div className="hitl-dock">
            <HitlPanel
              requests={chat.pendingActions}
              disabled={chat.busy}
              onDecide={chat.resume}
            />
          </div>
        )}

        <div className="composer-dock">
          <form id="input-area" onSubmit={onSubmit}>
            <input
              type="text"
              placeholder={
                !health.ready
                  ? '模型服务正在就绪，请稍候'
                  : chat.pendingActions
                    ? '请先在上方完成工具审批'
                    : '向 myLangChain 提问'
              }
              value={input}
              disabled={!canSend}
              onChange={(e) => setInput(e.target.value)}
              autoFocus
            />
            {chat.busy ? (
              <button
                type="button"
                id="stop-btn"
                title="停止生成"
                aria-label="停止生成"
                onClick={chat.stop}
              >
                <IconStop />
              </button>
            ) : (
              <button
                type="submit"
                disabled={sendDisabled}
                title="发送"
                aria-label="发送"
              >
                <IconSend />
              </button>
            )}
          </form>
        </div>
      </div>
    </div>
  )
}
