import { type FormEvent, useCallback, useEffect, useMemo, useState } from 'react'

import { useAuth } from '../auth/AuthContext'
import {
  createAdminUser,
  deleteAdminUser,
  fetchAdminRoles,
  fetchAdminUsers,
  updateAdminUser,
} from './api'
import type { AdminRole, AdminRoleItem, AdminUserItem } from './types'

function roleBadgeClass(role: string): string {
  if (role === 'admin') return 'role-badge role-admin'
  if (role === 'user') return 'role-badge role-user'
  return 'role-badge role-custom'
}

function roleOptionLabel(r: AdminRoleItem): string {
  if (r.name === 'admin') return `${r.name}（${r.display_name} · 需同时在白名单中生效）`
  const scope = r.all_docs
    ? '全库可见'
    : r.allowed_dirs.length > 0
      ? `目录：${r.allowed_dirs.join(', ')}`
      : '无可见目录'
  return `${r.name}（${r.display_name} · ${scope}）`
}

export function UsersTab() {
  const { userId: currentUser } = useAuth()
  const [users, setUsers] = useState<AdminUserItem[]>([])
  const [roles, setRoles] = useState<AdminRoleItem[]>([])
  const [whitelist, setWhitelist] = useState<string[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [query, setQuery] = useState('')

  // 新增弹窗
  const [showCreate, setShowCreate] = useState(false)
  const [newUsername, setNewUsername] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [newRole, setNewRole] = useState<AdminRole>('user')
  const [submitting, setSubmitting] = useState(false)
  const [modalError, setModalError] = useState<string | null>(null)

  // 编辑弹窗
  const [editing, setEditing] = useState<AdminUserItem | null>(null)
  const [editRole, setEditRole] = useState<AdminRole>('user')
  const [editPassword, setEditPassword] = useState('')

  const loadUsers = useCallback(async () => {
    setLoading(true)
    try {
      const [usersData, rolesData] = await Promise.all([fetchAdminUsers(), fetchAdminRoles()])
      setUsers(usersData.users)
      setWhitelist(usersData.admin_whitelist)
      setRoles(rolesData.roles)
      setError(null)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadUsers()
  }, [loadUsers])

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return users
    return users.filter(
      (u) =>
        u.username.toLowerCase().includes(q) ||
        u.role.toLowerCase().includes(q) ||
        u.effective_role.toLowerCase().includes(q) ||
        (u.role_display_name || '').toLowerCase().includes(q),
    )
  }, [query, users])

  const stats = useMemo(() => {
    const total = users.length
    const effectiveAdmins = users.filter((u) => u.effective_role === 'admin').length
    const normalUsers = total - effectiveAdmins
    return { total, effectiveAdmins, normalUsers }
  }, [users])

  const openCreate = () => {
    setNewUsername('')
    setNewPassword('')
    setNewRole('user')
    setModalError(null)
    setShowCreate(true)
  }

  const handleCreate = async (e: FormEvent) => {
    e.preventDefault()
    if (submitting) return
    setSubmitting(true)
    setModalError(null)
    try {
      await createAdminUser({
        username: newUsername.trim(),
        password: newPassword,
        role: newRole,
      })
      setShowCreate(false)
      setNotice(`已创建账号：${newUsername.trim()}`)
      await loadUsers()
    } catch (err) {
      setModalError((err as Error).message)
    } finally {
      setSubmitting(false)
    }
  }

  const openEdit = (u: AdminUserItem) => {
    setEditing(u)
    setEditRole(u.role)
    setEditPassword('')
    setModalError(null)
  }

  const handleEdit = async (e: FormEvent) => {
    e.preventDefault()
    if (!editing || submitting) return
    setSubmitting(true)
    setModalError(null)
    try {
      const payload: { role?: AdminRole; password?: string } = { role: editRole }
      if (editPassword.trim()) payload.password = editPassword
      await updateAdminUser(editing.username, payload)
      setNotice(`已更新账号：${editing.username}`)
      setEditing(null)
      await loadUsers()
    } catch (err) {
      setModalError((err as Error).message)
    } finally {
      setSubmitting(false)
    }
  }

  const handleDelete = async (u: AdminUserItem) => {
    if (!window.confirm(`确认删除账号「${u.username}」？删除后该账号将无法继续登录。`)) return
    try {
      await deleteAdminUser(u.username)
      setNotice(`已删除账号：${u.username}`)
      await loadUsers()
    } catch (err) {
      setError((err as Error).message)
    }
  }

  return (
    <div className="admin-section">
      {/* 统计 KPI */}
      <div className="admin-kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">账号总数</div>
          <div className="kpi-value">{stats.total}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">生效管理员</div>
          <div className="kpi-value kpi-running">{stats.effectiveAdmins}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">普通用户</div>
          <div className="kpi-value">{stats.normalUsers}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Admin 白名单（.env）</div>
          <div className="kpi-value kpi-sm">
            {whitelist.length > 0 ? whitelist.join(', ') : '未配置'}
          </div>
        </div>
      </div>

      {/* 权限机制提示 */}
      <div className="admin-info-strip">
        <strong>角色生效规则：</strong>
        账号成为管理员需同时满足「账号表角色 = <code>admin</code>」且「用户名在环境变量{' '}
        <code>AGENT_SERVICE_ADMIN_USER_IDS</code> 白名单中」。未进白名单的 admin 账号登录时会自动降级为{' '}
        <code>user</code>。
      </div>

      {error && <div className="admin-alert error">{error}</div>}
      {notice && <div className="admin-alert success">{notice}</div>}

      {/* 工具栏 */}
      <div className="admin-toolbar">
        <input
          type="text"
          className="admin-search"
          placeholder="搜索用户名或角色…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <div className="admin-toolbar-actions">
          <button className="btn-secondary" onClick={() => void loadUsers()} disabled={loading}>
            {loading ? '刷新中…' : '刷新列表'}
          </button>
          <button className="btn-primary-solid" onClick={openCreate}>
            + 新增账号
          </button>
        </div>
      </div>

      {/* 账号表格 */}
      <div className="admin-card-table-wrap">
        <table className="admin-table">
          <thead>
            <tr>
              <th>用户名</th>
              <th>账号表角色</th>
              <th>实际生效角色</th>
              <th>RAG 检索范围</th>
              <th className="col-actions">操作</th>
            </tr>
          </thead>
          <tbody>
            {!loading && filtered.length === 0 && (
              <tr>
                <td colSpan={5} className="admin-table-empty">
                  暂无匹配的账号记录
                </td>
              </tr>
            )}
            {filtered.map((u) => {
              const isSelf = u.username === currentUser
              const downgraded = u.role === 'admin' && u.effective_role !== 'admin'
              return (
                <tr key={u.username}>
                  <td>
                    <span className="admin-username">{u.username}</span>
                    {isSelf && <span className="admin-self-tag">当前账号</span>}
                  </td>
                  <td>
                    <span className={roleBadgeClass(u.role)}>{u.role}</span>
                    {u.role_display_name && u.role_display_name !== u.role && (
                      <span className="role-sub-label">{u.role_display_name}</span>
                    )}
                  </td>
                  <td>
                    <span className={roleBadgeClass(u.effective_role)}>{u.effective_role}</span>
                    {downgraded && (
                      <span className="admin-warn-hint" title="需将用户名加入 AGENT_SERVICE_ADMIN_USER_IDS 才生效">
                        未在白名单（已降级）
                      </span>
                    )}
                  </td>
                  <td className="admin-muted-cell">
                    {u.rag_scope_summary ||
                      (u.effective_role === 'admin' ? '全库文档可见' : '仅白名单目录可见')}
                  </td>
                  <td className="col-actions">
                    <button className="btn-xs" onClick={() => openEdit(u)}>
                      编辑 / 改密
                    </button>
                    <button
                      className="btn-xs btn-xs-danger"
                      disabled={isSelf}
                      title={isSelf ? '不能删除当前登录的管理员账号' : '删除该账号'}
                      onClick={() => void handleDelete(u)}
                    >
                      删除
                    </button>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      {/* 新增账号弹窗 */}
      {showCreate && (
        <div className="admin-modal-backdrop" onClick={() => setShowCreate(false)}>
          <form
            className="admin-modal"
            onClick={(e) => e.stopPropagation()}
            onSubmit={handleCreate}
          >
            <h3>新增账号</h3>
            <label>
              用户名
              <input
                type="text"
                required
                placeholder="不含冒号 : 或分号 ;"
                value={newUsername}
                onChange={(e) => setNewUsername(e.target.value)}
                autoFocus
              />
            </label>
            <label>
              初始密码（至少 4 位）
              <input
                type="password"
                required
                minLength={4}
                placeholder="请输入密码"
                value={newPassword}
                onChange={(e) => setNewPassword(e.target.value)}
              />
            </label>
            <label>
              角色
              <select value={newRole} onChange={(e) => setNewRole(e.target.value as AdminRole)}>
                {roles.length > 0 ? (
                  roles.map((r) => (
                    <option key={r.name} value={r.name}>
                      {roleOptionLabel(r)}
                    </option>
                  ))
                ) : (
                  <>
                    <option value="user">user（普通用户 · 受 RAG 目录白名单限制）</option>
                    <option value="admin">admin（管理员 · 需同时在白名单中生效）</option>
                  </>
                )}
              </select>
            </label>
            {modalError && <div className="admin-alert error">{modalError}</div>}
            <div className="admin-modal-footer">
              <button type="button" className="btn-secondary" onClick={() => setShowCreate(false)}>
                取消
              </button>
              <button type="submit" className="btn-primary-solid" disabled={submitting}>
                {submitting ? '创建中…' : '确认创建'}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* 编辑账号弹窗 */}
      {editing && (
        <div className="admin-modal-backdrop" onClick={() => setEditing(null)}>
          <form
            className="admin-modal"
            onClick={(e) => e.stopPropagation()}
            onSubmit={handleEdit}
          >
            <h3>编辑账号：{editing.username}</h3>
            <label>
              角色
              <select
                value={editRole}
                disabled={editing.username === currentUser}
                onChange={(e) => setEditRole(e.target.value as AdminRole)}
              >
                {roles.length > 0 ? (
                  roles.map((r) => (
                    <option key={r.name} value={r.name}>
                      {roleOptionLabel(r)}
                    </option>
                  ))
                ) : (
                  <>
                    <option value="user">user（普通用户）</option>
                    <option value="admin">admin（管理员）</option>
                  </>
                )}
              </select>
            </label>
            <label>
              重置密码（留空则保持原密码不变）
              <input
                type="password"
                minLength={4}
                placeholder="输入新密码以重置"
                value={editPassword}
                onChange={(e) => setEditPassword(e.target.value)}
              />
            </label>
            {modalError && <div className="admin-alert error">{modalError}</div>}
            <div className="admin-modal-footer">
              <button type="button" className="btn-secondary" onClick={() => setEditing(null)}>
                取消
              </button>
              <button type="submit" className="btn-primary-solid" disabled={submitting}>
                {submitting ? '保存中…' : '保存修改'}
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  )
}
