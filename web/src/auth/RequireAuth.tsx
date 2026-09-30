// 路由守卫：未登录访问受保护页 → /login；恢复中（loading）显示占位不闪登录页。
import { type ReactNode } from 'react'
import { Navigate, useLocation } from 'react-router-dom'

import { useAuth } from './AuthContext'

export function RequireAuth({ children }: { children: ReactNode }) {
  const { status } = useAuth()
  const location = useLocation()
  if (status === 'loading') return <div className="center-hint">正在恢复会话…</div>
  if (status === 'anonymous')
    return <Navigate to="/login" replace state={{ from: location.pathname }} />
  return <>{children}</>
}
