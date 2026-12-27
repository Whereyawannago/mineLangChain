// 管理平台路由守卫：未登录跳转 /admin/login；已登录但非 admin 展示无权提示。
import { type ReactNode } from 'react'
import { Navigate, useLocation, useNavigate } from 'react-router-dom'

import { useAuth } from './AuthContext'

export function RequireAdmin({ children }: { children: ReactNode }) {
  const { status, userId, role, logout } = useAuth()
  const location = useLocation()
  const navigate = useNavigate()

  if (status === 'loading') {
    return <div className="center-hint">正在校验管理员会话…</div>
  }
  if (status === 'anonymous') {
    return <Navigate to="/admin/login" replace state={{ from: location.pathname }} />
  }
  if (role !== 'admin') {
    return (
      <div className="admin-forbidden-wrap">
        <div className="admin-forbidden-card">
          <span className="admin-pill-danger">403 · 权限不足</span>
          <h2>无法访问管理平台</h2>
          <p>
            当前登录账号 <code>{userId}</code> 的生效角色为 <code>{role}</code>，仅管理员（
            <code>admin</code>）可以进入管理后台。
          </p>
          <div className="admin-forbidden-actions">
            <button className="btn-primary-solid" onClick={() => navigate('/chat')}>
              返回对话工作台
            </button>
            <button
              className="btn-secondary"
              onClick={() => {
                logout()
                navigate('/admin/login', { replace: true })
              }}
            >
              切换管理员账号
            </button>
          </div>
        </div>
      </div>
    )
  }

  return <>{children}</>
}
