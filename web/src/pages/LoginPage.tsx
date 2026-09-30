// 登录页：账号密码 → POST /api/login → 存 token 进对话页。
// 已登录（含 /api/me 恢复中）访问这里直接跳 /chat，不重复输密码。
import { type FormEvent, useState } from 'react'
import { Navigate, useLocation } from 'react-router-dom'

import { useAuth } from '../auth/AuthContext'

export function LoginPage() {
  const { status, login } = useAuth()
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const location = useLocation()

  if (status === 'authenticated' || status === 'loading') {
    const from = (location.state as { from?: string } | null)?.from
    return <Navigate to={from && from !== '/login' ? from : '/chat'} replace />
  }

  const onSubmit = async (e: FormEvent) => {
    e.preventDefault()
    if (submitting || !username.trim() || !password) return
    setSubmitting(true)
    setError(null)
    const err = await login(username.trim(), password)
    setSubmitting(false)
    if (err) setError(err)
    // 成功时 status 变 authenticated，本组件重渲染后走上面的 Navigate
  }

  return (
    <div className="login-wrap">
      <form className="login-card" onSubmit={onSubmit}>
        <h1>mineLangChain</h1>
        <p className="login-sub">登录后进入 Agent 对话</p>
        <label>
          账号
          <input
            type="text"
            value={username}
            autoComplete="username"
            onChange={(e) => setUsername(e.target.value)}
          />
        </label>
        <label>
          密码
          <input
            type="password"
            value={password}
            autoComplete="current-password"
            onChange={(e) => setPassword(e.target.value)}
          />
        </label>
        {error && <div className="login-error">{error}</div>}
        <button type="submit" disabled={submitting}>
          {submitting ? '登录中…' : '登录'}
        </button>
      </form>
    </div>
  )
}
