// HITL 审批面板 —— interrupt 事件到达后接管决策，语义对齐 index.html 的 decide()：
// 决策数组顺序必须与 action_requests 一致（LangGraph 按位置配对，见 schemas.ResumeRequest）。
// 原型的「改参数」用 prompt()，这里换成内联 JSON 编辑器：逐条编辑，全部给完再提交。
import { useState } from 'react'

import { IconAlert } from '../components/Icons'
import type { ActionRequest, Decision } from './events'

interface Props {
  requests: ActionRequest[]
  disabled: boolean
  onDecide: (decisions: Decision[]) => void
}

export function HitlPanel({ requests, disabled, onDecide }: Props) {
  // editingFrom：从第几条开始处于「改参数」模式（-1 = 未进入）。前面的条目已填完。
  const [editingFrom, setEditingFrom] = useState(-1)
  const [draft, setDraft] = useState('')
  const [edited, setEdited] = useState<Decision[]>([])
  const [parseError, setParseError] = useState<string | null>(null)

  const batch = (kind: 'approve' | 'reject') => {
    setEditingFrom(-1)
    setEdited([])
    onDecide(requests.map(() => ({ type: kind })))
  }

  const startEdit = () => {
    setEditingFrom(0)
    setEdited([])
    setDraft(JSON.stringify(requests[0]?.args ?? {}, null, 2))
    setParseError(null)
  }

  const submitEditStep = () => {
    let args: unknown
    try {
      args = JSON.parse(draft)
    } catch (e) {
      setParseError(`JSON 解析失败：${(e as Error).message}`)
      return
    }
    if (!args || typeof args !== 'object' || Array.isArray(args)) {
      setParseError('工具入参必须是 JSON 对象（如 {"query": "..."}）')
      return
    }
    const toolName = requests[editingFrom]?.name
    if (!toolName) {
      setParseError('缺少待审批工具名，无法提交编辑')
      return
    }
    const next: Decision[] = [
      ...edited,
      { type: 'edit', edited_action: { name: toolName, args: args as Record<string, unknown> } },
    ]
    if (next.length >= requests.length) {
      setEditingFrom(-1)
      setEdited([])
      onDecide(next)
    } else {
      setEdited(next)
      setDraft(JSON.stringify(requests[next.length]?.args ?? {}, null, 2))
    }
  }

  const cancelEdit = () => {
    setEditingFrom(-1)
    setEdited([])
    setParseError(null)
  }

  return (
    <div id="hitl">
      <h3 className="hitl-title">
        <IconAlert />
        <span>工具调用需要确认（HITL）</span>
      </h3>
      <pre>{JSON.stringify(requests, null, 2)}</pre>
      {editingFrom >= 0 ? (
        <div className="hitl-edit">
          <label>
            替换第 {editingFrom + 1}/{requests.length} 条工具入参（完整 JSON）：
          </label>
          <textarea rows={6} value={draft} onChange={(e) => setDraft(e.target.value)} />
          {parseError && <div className="hitl-edit-error">{parseError}</div>}
          <div className="hitl-actions">
            <button className="b-edit" disabled={disabled} onClick={submitEditStep}>
              {editingFrom + 1 < requests.length ? '下一条' : '提交全部'}
            </button>
            <button onClick={cancelEdit}>取消编辑</button>
          </div>
        </div>
      ) : (
        <div className="hitl-actions">
          <button className="b-approve" disabled={disabled} onClick={() => batch('approve')}>
            批准
          </button>
          <button className="b-edit" disabled={disabled} onClick={startEdit}>
            改参数后批准
          </button>
          <button className="b-reject" disabled={disabled} onClick={() => batch('reject')}>
            拒绝
          </button>
        </div>
      )}
    </div>
  )
}
