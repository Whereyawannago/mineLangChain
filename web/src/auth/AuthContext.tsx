// 认证状态：token 持久在 localStorage，启动时用 /api/me 恢复身份。
// 角色的唯一事实源是服务端签发的 JWT claims（auth.py resolve_identity）。
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react'

import { apiFetch, errorDetail, getStoredToken, notifyUnauthorized, setStoredToken } from './api'

export type AuthStatus = 'loading' | 'anonymous' | 'authenticated'

interface AuthValue {
  status: AuthStatus
  userId: string | null
  role: string | null
  login: (username: string, password: string) => Promise<string | null> // 成功返回 null，失败返回错误文案
  loginAdmin: (username: string, password: string) => Promise<string | null> // 仅放行 admin 角色
  logout: () => void
}

const AuthContext = createContext<AuthValue | null>(null)

export function AuthProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<AuthStatus>(() =>
    getStoredToken() ? 'loading' : 'anonymous',
  )
  const [userId, setUserId] = useState<string | null>(null)
  const [role, setRole] = useState<string | null>(null)

  const clearSession = useCallback(() => {
    setStoredToken(null)
    setUserId(null)
    setRole(null)
    setStatus('anonymous')
  }, [])

  // 启动恢复：带 token 问一次 /api/me。401 时 apiFetch 已清 token 并广播，
  // 这里的 catch 只负责把状态落回 anonymous（双保险，不依赖事件顺序）。
  useEffect(() => {
    if (!getStoredToken()) return
    let cancelled = false
    apiFetch('/api/me')
      .then(async (resp) => {
        if (cancelled) return
        if (!resp.ok) throw new Error('me failed')
        const data = await resp.json()
        setUserId(data.user_id)
        setRole(data.role)
        setStatus('authenticated')
      })
      .catch(() => {
        if (!cancelled) clearSession()
      })
    return () => {
      cancelled = true
    }
  }, [clearSession])

  // 任意请求 401（token 过期/失效）→ 全局登出（RequireAuth 会把路由踢回 /login）
  useEffect(() => {
    const onUnauthorized = () => clearSession()
    window.addEventListener('auth:unauthorized', onUnauthorized)
    return () => window.removeEventListener('auth:unauthorized', onUnauthorized)
  }, [clearSession])

  const login = useCallback(async (username: string, password: string): Promise<string | null> => {
    let resp: Response
    try {
      resp = await fetch('/api/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username, password }),
      })
    } catch (e) {
      return `无法连接服务：${(e as Error).message}`
    }
    if (!resp.ok) return errorDetail(resp, `登录失败（HTTP ${resp.status}）`)
    const data = await resp.json()
    setStoredToken(data.token)
    setUserId(data.user_id)
    setRole(data.role)
    setStatus('authenticated')
    return null
  }, [])

  const loginAdmin = useCallback(
    async (username: string, password: string): Promise<string | null> => {
      let resp: Response
      try {
        resp = await fetch('/api/login', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ username, password }),
        })
      } catch (e) {
        return `无法连接服务：${(e as Error).message}`
      }
      if (!resp.ok) return errorDetail(resp, `登录失败（HTTP ${resp.status}）`)
      const data = await resp.json()
      if (data.role !== 'admin') {
        return `该账号（${data.user_id}）的生效角色为 ${data.role}，非管理员无法进入管理平台`
      }
      setStoredToken(data.token)
      setUserId(data.user_id)
      setRole(data.role)
      setStatus('authenticated')
      return null
    },
    [],
  )

  const logout = useCallback(() => {
    // 先广播再清：此刻还活着的 SSE reader 收到 401 也不该再触发跳转循环
    notifyUnauthorized()
    clearSession()
  }, [clearSession])

  const value = useMemo(
    () => ({ status, userId, role, login, loginAdmin, logout }),
    [status, userId, role, login, loginAdmin, logout],
  )
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}

export function useAuth(): AuthValue {
  const ctx = useContext(AuthContext)
  if (!ctx) throw new Error('useAuth 必须在 <AuthProvider> 内使用')
  return ctx
}
