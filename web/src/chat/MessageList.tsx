// 对话消息流（Gemini 风格排版）：用户消息右对齐气泡，助手回复采用通栏阅读排版。
import { useEffect, useRef } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

import { IconCheck, IconSpark, IconTool } from '../components/Icons'
import type { ChatItem } from './types'

const STARTER_PROMPTS = [
  '查一下知识库里关于 Spring Boot 的笔记',
  '梳理一下当前项目的 RAG 混合检索流程',
  '记住我偏好简洁直接的代码示例',
]

interface Props {
  items: ChatItem[]
  loading?: boolean
  busy?: boolean
  onPickPrompt?: (prompt: string) => void
}

export function MessageList({ items, loading = false, busy = false, onPickPrompt }: Props) {
  const boxRef = useRef<HTMLDivElement>(null)
  const hasStreamingBubble = items.some((it) => it.kind === 'assistant' && it.streaming)

  useEffect(() => {
    const el = boxRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [items, busy])

  return (
    <div id="messages" ref={boxRef}>
      {loading && <div className="chat-loading">正在加载会话记录</div>}

      {!loading && items.length === 0 && (
        <div className="chat-empty">
          <h2>myLangChain 知识库助手</h2>
          <p>支持多轮短期与长期记忆、按角色隔离的 RAG 混合检索，以及敏感工具人工审批。</p>
          {onPickPrompt && (
            <div className="starter-grid">
              {STARTER_PROMPTS.map((p) => (
                <button
                  key={p}
                  type="button"
                  className="starter-btn"
                  onClick={() => onPickPrompt(p)}
                >
                  {p}
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {!loading &&
        items.map((item) => {
          switch (item.kind) {
            case 'user':
              return (
                <div key={item.id} className="msg-row is-user">
                  <div className="msg user">{item.text}</div>
                </div>
              )
            case 'assistant':
              return (
                <div key={item.id} className="msg-row is-assistant">
                  <div className="assistant-turn">
                    <span className="assistant-mark" aria-hidden="true">
                      <IconSpark />
                    </span>
                    <div className="assistant-body-col">
                      {item.reasoning ? (
                        <div className="reasoning-box">
                          <div className="reasoning-label">思考过程</div>
                          <div className="reasoning-text">{item.reasoning}</div>
                        </div>
                      ) : null}
                      <div className={`msg assistant${item.streaming ? ' streaming' : ''}`}>
                        <div className="md-body">
                          {item.text ? (
                            <ReactMarkdown remarkPlugins={[remarkGfm]}>{item.text}</ReactMarkdown>
                          ) : (
                            <span className="thinking">正在生成</span>
                          )}
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              )
            case 'tool':
              return (
                <div key={item.id} className="msg-row is-assistant">
                  <div className="tool">
                    <div className="tool-head">
                      <span className="tool-icon">
                        {item.toolKind === 'done' ? <IconCheck /> : <IconTool />}
                      </span>
                      <span className="tool-title">{item.title}</span>
                    </div>
                    {item.sources && (
                      <div className="sources">
                        引用来源（{item.sources.length}）：
                        <br />
                        {item.sources.join('\n')}
                      </div>
                    )}
                  </div>
                </div>
              )
            case 'system':
              return (
                <div key={item.id} className="msg-row is-center">
                  <div className="msg system">{item.text}</div>
                </div>
              )
            case 'error':
              return (
                <div key={item.id} className="msg-row is-center">
                  <div className="msg error">{item.text}</div>
                </div>
              )
          }
        })}
      {!loading && busy && !hasStreamingBubble && (
        <div className="msg-row is-assistant">
          <div className="assistant-turn">
            <span className="assistant-mark" aria-hidden="true">
              <IconSpark />
            </span>
            <div className="assistant-body-col">
              <div className="msg assistant">
                <span className="thinking">正在思考…</span>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
