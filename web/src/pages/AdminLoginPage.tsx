// 管理平台专用登录页（/admin/login）：仅允许 admin 角色登录进入 /admin。
import { type FormEvent, useState } from 'react'
import { Link, Navigate, useLocation } from 'react-router-dom'

import { useAuth } from '../auth/AuthContext'

export function AdminLoginPage() {
  const { status, role, loginAdmin } = useAuth()
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const location = useLocation()

  if (status === 'loading') {
    return <div className="center-hint">正在恢复管理员会话…</div>
  }

  if (status === 'authenticated' && role === 'admin') {
    const from = (location.state as { from?: string } | null)?.from
    return <Navigate to={from && from.startsWith('/admin') && from !== '/admin/login' ? from : '/admin'} replace />
  }

  const onSubmit = async (e: FormEvent) => {
    e.preventDefault()
    if (submitting || !username.trim() || !password) return
    setSubmitting(true)
    setError(null)
    const err = await loginAdmin(username.trim(), password)
    setSubmitting(false)
    if (err) setError(err)
  }

  return (
    <div className="login-wrap">
      <form className="login-card" onSubmit={onSubmit}>
        <div className="login-brand">
          <span className="login-logo" aria-hidden="true">M</span>
          <div>
            <h1>myLangChain 管理平台</h1>
            <p className="login-sub">管理账号角色与知识库文档</p>
          </div>
        </div>

        <label>
          管理员账号
          <input
            type="text"
            placeholder="管理员用户名"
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
          {submitting ? '正在校验权限' : '登录管理平台'}
        </button>

        <div className="login-footer-links">
          <Link to="/login">返回普通用户登录</Link>
        </div>
      </form>
    </div>
  )
}
