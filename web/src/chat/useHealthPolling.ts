// /health 轮询 —— agent 构建在后台线程跑（service/app.py），端口先监听、就绪前 503。
// 移植 index.html 的 checkHealth：轮询到就绪为止；「构建失败」不自愈，停止轮询并报警。
import { useEffect, useState } from 'react'

export interface HealthState {
  ready: boolean
  badge: string
}

export function useHealthPolling(): HealthState {
  const [state, setState] = useState<HealthState>({ ready: false, badge: '检查服务状态…' })

  useEffect(() => {
    let stopped = false
    let timer: number | undefined

    const tick = async (attempt: number) => {
      if (stopped || attempt > 150) return
      try {
        const resp = await fetch('/health')
        const data = await resp.json().catch(() => ({}))
        if (resp.ok) {
          if (!stopped)
            setState({
              ready: true,
              badge: `${data.memory_backend ?? '?'} · ${data.model ?? '?'} · auth=${data.auth_mode ?? '?'}`,
            })
          return
        }
        const detail = typeof data.detail === 'string' ? data.detail : `未就绪 HTTP ${resp.status}`
        if (!stopped) setState((prev) => ({ ...prev, badge: detail }))
        if (detail.includes('构建失败')) return // 缺 key / 缓存不在：再轮询只是白转
      } catch (e) {
        if (!stopped) setState((prev) => ({ ...prev, badge: `健康检查失败：${(e as Error).message}` }))
      }
      timer = window.setTimeout(() => void tick(attempt + 1), 2000)
    }

    void tick(0)
    return () => {
      stopped = true
      if (timer !== undefined) clearTimeout(timer)
    }
  }, [])

  return state
}
