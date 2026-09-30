// 消息时间线渲染。assistant 气泡用 react-markdown（GFM 表格）——
// 不再沿用调试页手写渲染器：那是「本机连不上外网、CDN 会静默退化」约束下的产物，
// npm 依赖在构建期落地后没有这个问题，XSS 防护交给 react-markdown（默认不渲染原始 HTML）。
import { Fragment, useEffect, useRef } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

import type { ChatItem } from './types'

export function MessageList({ items }: { items: ChatItem[] }) {
  const boxRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const el = boxRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [items])

  return (
    <div id="messages" ref={boxRef}>
      {items.map((item) => {
        switch (item.kind) {
          case 'user':
            return (
              <div key={item.id} className="msg user">
                {item.text}
              </div>
            )
          case 'assistant':
            return (
              <Fragment key={item.id}>
                {/* 思考过程：独立容器 —— 浅紫背景 + 比回答小两号的字（回答 14px，思考 12px）。
                    纯文本渲染（pre-wrap）不走 markdown：思考是草稿，不该被当正文排版。 */}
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
                      <span className="thinking">…</span>
                    )}
                  </div>
                </div>
              </Fragment>
            )
          case 'tool':
            return (
              <div key={item.id} className="tool">
                {item.title}
                {item.sources && (
                  <div className="sources">
                    引用 {item.sources.length} 条：
                    <br />
                    {item.sources.join('\n')}
                  </div>
                )}
              </div>
            )
          case 'system':
            return (
              <div key={item.id} className="msg system">
                {item.text}
              </div>
            )
          case 'error':
            return (
              <div key={item.id} className="msg error">
                {item.text}
              </div>
            )
        }
      })}
    </div>
  )
}
