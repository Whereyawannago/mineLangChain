// 管理平台主页面（/admin）：三个 Tab —— 账号管理 / 角色管理 / 文档管理。
import { useNavigate, useSearchParams } from 'react-router-dom'

import { DocumentsTab } from '../admin/DocumentsTab'
import { RolesTab } from '../admin/RolesTab'
import { UsersTab } from '../admin/UsersTab'
import { useAuth } from '../auth/AuthContext'
import { IconFile, IconShield, IconUsers } from '../components/Icons'

type AdminTab = 'users' | 'roles' | 'documents'

function parseTab(raw: string | null): AdminTab {
  if (raw === 'roles' || raw === 'documents') return raw
  return 'users'
}

export function AdminPage() {
  const { userId, role, logout } = useAuth()
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()

  const activeTab: AdminTab = parseTab(searchParams.get('tab'))

  const switchTab = (tab: AdminTab) => {
    setSearchParams({ tab }, { replace: true })
  }

  return (
    <div className="admin-layout">
      <div id="header">
        <h1>myLangChain · 管理平台</h1>
        <span className="badge">
          {userId} · {role}
        </span>
        <button id="back-chat" className="btn-nav" onClick={() => navigate('/chat')}>
          对话工作台
        </button>
        <button className="btn-nav" onClick={() => navigate('/logs')}>
          会话日志
        </button>
        <button
          id="logout"
          onClick={() => {
            logout()
            navigate('/admin/login', { replace: true })
          }}
        >
          登出
        </button>
      </div>

      {/* Tab 切换栏 */}
      <div className="admin-tabs-bar">
        <div className="admin-tabs-inner" role="tablist" aria-label="管理平台功能页签">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'users'}
            className={`admin-tab${activeTab === 'users' ? ' active' : ''}`}
            onClick={() => switchTab('users')}
          >
            <IconUsers />
            <span>账号管理</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'roles'}
            className={`admin-tab${activeTab === 'roles' ? ' active' : ''}`}
            onClick={() => switchTab('roles')}
          >
            <IconShield />
            <span>角色管理</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'documents'}
            className={`admin-tab${activeTab === 'documents' ? ' active' : ''}`}
            onClick={() => switchTab('documents')}
          >
            <IconFile />
            <span>文档管理</span>
          </button>
        </div>
      </div>

      <main className="admin-content">
        <div className="admin-content-inner">
          {activeTab === 'users' && <UsersTab />}
          {activeTab === 'roles' && <RolesTab />}
          {activeTab === 'documents' && <DocumentsTab />}
        </div>
      </main>
    </div>
  )
}
