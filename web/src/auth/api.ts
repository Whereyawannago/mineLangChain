// 统一 fetch 封装：自动带 Bearer token；任意 401 → 清 token 并广播登出事件。
// AuthContext 监听 'auth:unauthorized' 把状态切回匿名（RequireAuth 随即跳 /login）。
export const TOKEN_KEY = 'agent.jwt'
export const SESSION_KEY = 'agent.session'

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_KEY)
}

export function setStoredToken(token: string | null): void {
  if (token) localStorage.setItem(TOKEN_KEY, token)
  else localStorage.removeItem(TOKEN_KEY)
}

export function notifyUnauthorized(): void {
  window.dispatchEvent(new Event('auth:unauthorized'))
}

export async function apiFetch(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers)
  if (init.body && !headers.has('Content-Type')) headers.set('Content-Type', 'application/json')
  const token = getStoredToken()
  if (token) headers.set('Authorization', `Bearer ${token}`)
  const resp = await fetch(path, { ...init, headers })
  if (resp.status === 401) {
    setStoredToken(null)
    notifyUnauthorized()
  }
  return resp
}

/** 读取错误响应里的 FastAPI detail（拿不到就回退原文截断） */
export async function errorDetail(resp: Response, fallback: string): Promise<string> {
  try {
    const data = await resp.json()
    if (typeof data?.detail === 'string') return data.detail
  } catch {
    /* 非 JSON 响应 */
  }
  return fallback
}

// session_id：thread_id = `<user_id>:<session>` 由服务端拼（见 service/auth.py），
// 客户端只维护自己那侧的会话标识；刷新页面不丢会话。
export function getSessionId(): string {
  let sid = localStorage.getItem(SESSION_KEY)
  if (!sid) {
    sid = crypto.randomUUID ? crypto.randomUUID().slice(0, 12) : String(Date.now())
    localStorage.setItem(SESSION_KEY, sid)
  }
  return sid
}

export function setSessionId(sid: string): string {
  localStorage.setItem(SESSION_KEY, sid)
  return sid
}

export function newSessionId(): string {
  localStorage.removeItem(SESSION_KEY)
  return getSessionId()
}
