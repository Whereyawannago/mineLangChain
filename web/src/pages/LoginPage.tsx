// 登录页：账号密码 → POST /api/login → 存 token 进对话页。
// 已登录（含 /api/me 恢复中）访问这里直接跳 /chat，不重复输密码。
import { type FormEvent, useState } from 'react'
import { Link, Navigate, useLocation } from 'react-router-dom'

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
        <div className="login-brand">
          <span className="login-logo" aria-hidden="true">M</span>
          <div>
            <h1>myLangChain</h1>
            <p className="login-sub">登录账号以进入知识库对话</p>
          </div>
        </div>
        <label>
          账号
          <input
            type="text"
            placeholder="用户名"
            value={username}
            autoComplete="username"
            onChange={(e) => setUsername(e.target.value)}
            autoFocus
          />
        </label>
        <label>
          密码
          <input
            type="password"
            placeholder="密码"
            value={password}
            autoComplete="current-password"
            onChange={(e) => setPassword(e.target.value)}
          />
        </label>
        {error && <div className="login-error">{error}</div>}
        <button type="submit" disabled={submitting || !username.trim() || !password}>
          {submitting ? '正在登录' : '登录'}
        </button>
        <div className="login-footer-links">
          <Link to="/admin/login">管理平台登录</Link>
        </div>
      </form>
    </div>
  )
}
