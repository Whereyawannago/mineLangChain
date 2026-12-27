// HUD 机器人面板：纯 UI 装饰组件，不含聊天/推理逻辑。
// 复刻 bladex.cn 首页机器人的做法：打字机 + 状态读数 + 数字键快捷导航（1..N → 选项跳转），
// 光效（扫描线/光标/辉光角标）全部由 styles.css 的 hud-* keyframes 驱动，无动画库依赖。
// 数据全部 props 可覆盖，onSelect 不传时默认按 href 导航。
import { useEffect, useRef, useState } from 'react'

export interface HudOption {
  id: string
  label: string
  hint: string
  href?: string
}

export interface HudReadout {
  label: string
  value: string
  tone?: 'accent' | 'success'
}

export interface HudRobotProps {
  callsign?: string
  model?: string
  status?: string
  greeting?: string
  promptHint?: string
  readouts?: HudReadout[]
  options?: HudOption[]
  onSelect?: (option: HudOption, index: number) => void
  typeSpeedMs?: number
}

const DEFAULT_READOUTS: HudReadout[] = [
  { label: 'NEURAL', value: '99.7%', tone: 'accent' },
  { label: 'SYNC', value: 'LOCKED', tone: 'success' },
]

const DEFAULT_OPTIONS: HudOption[] = [
  { id: 'chat', label: '进入会话', hint: '流式 ReAct', href: '/chat' },
  { id: 'health', label: '服务状态', hint: 'GET /health', href: '/health' },
  { id: 'login', label: '切换身份', hint: '重新登录', href: '/login' },
]

const BAR_COUNT = 8

function queryReducedMotion(): boolean {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

export function HudRobot({
  callsign = 'MYLANG-AI',
  model = 'R-001',
  status = 'ACTIVE',
  greeting = '您好，我是 myLangChain 智能体已就绪——告诉我，今天想从哪里开始？',
  promptHint = '选择一个方向 · 按数字键直达',
  readouts = DEFAULT_READOUTS,
  options = DEFAULT_OPTIONS,
  onSelect,
  typeSpeedMs = 62,
}: HudRobotProps) {
  const [typed, setTyped] = useState('')
  const optionsRef = useRef(options)
  optionsRef.current = options

  useEffect(() => {
    if (queryReducedMotion()) {
      setTyped(greeting)
      return
    }
    setTyped('')
    let i = 0
    const timer = setInterval(() => {
      i += 1
      setTyped(greeting.slice(0, i))
      if (i >= greeting.length) clearInterval(timer)
    }, typeSpeedMs)
    return () => clearInterval(timer)
  }, [greeting, typeSpeedMs])

  // 数字键 1..N 直达选项；修饰键与输入控件内按键跳过（避免打字时误触发路由跳转）。
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return
      const el = e.target as HTMLElement | null
      if (el && (['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName) || el.isContentEditable)) return
      const index = Number(e.key) - 1
      const list = optionsRef.current
      if (!Number.isInteger(index) || index < 0 || index >= list.length) return
      activate(list[index], index)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  const activate = (option: HudOption, index: number) => {
    if (onSelect) {
      onSelect(option, index)
      return
    }
    if (option.href) window.location.href = option.href
  }

  return (
    <div className="hud-frame">
      <span className="hud-corner tl" aria-hidden="true" />
      <span className="hud-corner tr" aria-hidden="true" />
      <span className="hud-corner bl" aria-hidden="true" />
      <span className="hud-corner br" aria-hidden="true" />
      <span className="hud-scan-line" aria-hidden="true" />

      <div className="hud-top">
        <span className="hud-id">
          <span className="hud-dot" aria-hidden="true" />
          {callsign}
          <span className="hud-sep">/</span>
          <span className="hud-model">{model}</span>
        </span>
        {readouts.map((r) => (
          <span className="hud-readout" key={r.label}>
            {r.label}
            <span className="hud-sep">/</span>
            <span className={`hud-value${r.tone ? ` ${r.tone}` : ''}`}>{r.value}</span>
          </span>
        ))}
        <span className="hud-transmit">
          <span aria-hidden="true">▸</span>
          {status}
        </span>
      </div>

      <p className="hud-greeting">
        {typed}
        <span className="hud-caret" aria-hidden="true" />
      </p>

      <div className="hud-meta">
        <div className="hud-hint">{promptHint}</div>
        <div className="hud-bars" aria-hidden="true">
          {Array.from({ length: BAR_COUNT }, (_, i) => (
            <span key={i} style={{ animationDelay: `${i * 0.14}s` }} />
          ))}
        </div>
      </div>

      <div className="hud-options">
        {options.map((option, i) => (
          <button type="button" className="hud-option" key={option.id} onClick={() => activate(option, i)}>
            <span className="hud-option-key" aria-hidden="true">
              {i + 1}
            </span>
            <span className="hud-option-label">{option.label}</span>
            <span className="hud-option-hint">{option.hint}</span>
          </button>
        ))}
      </div>
    </div>
  )
}
