// HUD 组件预览页（免登录）：用于查看 HudRobot 的动效与数字键导航，不参与对话流程。
import { HudRobot, type HudOption } from '../hud/HudRobot'

const options: HudOption[] = [
  { id: 'chat', label: '进入会话', hint: '流式 ReAct' },
  { id: 'plugins', label: '浏览插件', hint: '12 款甄选' },
  { id: 'pricing', label: '定价方案', hint: '授权 · 报价' },
  { id: 'verify', label: '核验授权', hint: '授权码直达' },
]

export function HudDemoPage() {
  const onSelect = (option: HudOption) => {
    if (option.id === 'chat') window.location.href = '/chat'
  }

  return (
    <div className="hud-demo">
      <div className="hud-demo-title">Agent Console Preview</div>
      <HudRobot onSelect={onSelect} options={options} />
      <div className="hud-demo-tip">按 1 - 4 键或点击卡片测试导航 · 组件本身不含聊天逻辑</div>
    </div>
  )
}
