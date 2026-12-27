import { type FormEvent, useCallback, useEffect, useMemo, useState } from 'react'

import { createAdminRole, deleteAdminRole, fetchAdminRoles, updateAdminRole } from './api'
import type { AdminRoleItem } from './types'

function roleBadgeClass(name: string): string {
  if (name === 'admin') return 'role-badge role-admin'
  if (name === 'user') return 'role-badge role-user'
  return 'role-badge role-custom'
}

export function RolesTab() {
  const [roles, setRoles] = useState<AdminRoleItem[]>([])
  const [obsidianRoot, setObsidianRoot] = useState('')
  const [availableDirs, setAvailableDirs] = useState<string[]>([])
  const [envDirs, setEnvDirs] = useState<string[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [query, setQuery] = useState('')

  // 新增 / 编辑弹窗共用表单状态
  const [modalMode, setModalMode] = useState<'create' | 'edit' | null>(null)
  const [editingRole, setEditingRole] = useState<AdminRoleItem | null>(null)
  const [formName, setFormName] = useState('')
  const [formDisplayName, setFormDisplayName] = useState('')
  const [formDescription, setFormDescription] = useState('')
  const [formAllDocs, setFormAllDocs] = useState(false)
  const [formDirs, setFormDirs] = useState<string[]>([])
  const [customDirInput, setCustomDirInput] = useState('')
  const [resetEnvDefault, setResetEnvDefault] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [modalError, setModalError] = useState<string | null>(null)

  // 成员列表弹窗
  const [viewingMembers, setViewingMembers] = useState<AdminRoleItem | null>(null)

  const loadRoles = useCallback(async () => {
    setLoading(true)
    try {
      const data = await fetchAdminRoles()
      setRoles(data.roles)
      setObsidianRoot(data.obsidian_root)
      setAvailableDirs(data.available_dirs)
      setEnvDirs(data.env_user_allowed_dirs)
      setError(null)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadRoles()
  }, [loadRoles])

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return roles
    return roles.filter(
      (r) =>
        r.name.toLowerCase().includes(q) ||
        r.display_name.toLowerCase().includes(q) ||
        r.description.toLowerCase().includes(q) ||
        r.allowed_dirs.some((d) => d.toLowerCase().includes(q)),
    )
  }, [query, roles])

  const stats = useMemo(() => {
    const total = roles.length
    const customCount = roles.filter((r) => !r.is_builtin).length
    const allDocsCount = roles.filter((r) => r.all_docs).length
    const assignedUsers = roles.reduce((sum, r) => sum + r.user_count, 0)
    return { total, customCount, allDocsCount, assignedUsers }
  }, [roles])

  const openCreate = () => {
    setModalMode('create')
    setEditingRole(null)
    setFormName('')
    setFormDisplayName('')
    setFormDescription('')
    setFormAllDocs(false)
    setFormDirs(availableDirs.includes('BackEndNote') ? ['BackEndNote'] : [])
    setCustomDirInput('')
    setResetEnvDefault(false)
    setModalError(null)
  }

  const openEdit = (r: AdminRoleItem) => {
    setModalMode('edit')
    setEditingRole(r)
    setFormName(r.name)
    setFormDisplayName(r.display_name)
    setFormDescription(r.description)
    setFormAllDocs(r.all_docs)
    setFormDirs([...r.allowed_dirs])
    setCustomDirInput('')
    setResetEnvDefault(r.inherits_env_default)
    setModalError(null)
  }

  const closeModal = () => {
    setModalMode(null)
    setEditingRole(null)
    setModalError(null)
  }

  const toggleDir = (dir: string) => {
    setResetEnvDefault(false)
    setFormDirs((prev) => (prev.includes(dir) ? prev.filter((d) => d !== dir) : [...prev, dir]))
  }

  const addCustomDir = () => {
    const cleaned = customDirInput.trim().replace(/\\/g, '/').replace(/^\/+|\/+$/g, '')
    if (!cleaned) return
    setResetEnvDefault(false)
    if (!formDirs.includes(cleaned)) {
      setFormDirs((prev) => [...prev, cleaned])
    }
    setCustomDirInput('')
  }

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    if (submitting || !modalMode) return
    setSubmitting(true)
    setModalError(null)
    try {
      if (modalMode === 'create') {
        const created = await createAdminRole({
          name: formName.trim().toLowerCase(),
          display_name: formDisplayName.trim(),
          description: formDescription.trim(),
          all_docs: formAllDocs,
          allowed_dirs: formAllDocs ? [] : formDirs,
        })
        setNotice(`已创建角色：${created.display_name}（${created.name}）`)
      } else if (editingRole) {
        const updated = await updateAdminRole(editingRole.name, {
          display_name: formDisplayName.trim(),
          description: formDescription.trim(),
          all_docs: editingRole.name === 'admin' ? true : formAllDocs,
          allowed_dirs: formAllDocs || resetEnvDefault ? undefined : formDirs,
          reset_to_env_default: editingRole.name === 'user' && resetEnvDefault,
        })
        setNotice(`已更新角色：${updated.display_name}（${updated.name}），下一次对话检索即时生效`)
      }
      closeModal()
      await loadRoles()
    } catch (err) {
      setModalError((err as Error).message)
    } finally {
      setSubmitting(false)
    }
  }

  const handleDelete = async (r: AdminRoleItem) => {
    if (
      !window.confirm(
        `确认删除角色「${r.display_name}（${r.name}）」？删除后无法恢复。`,
      )
    ) {
      return
    }
    try {
      await deleteAdminRole(r.name)
      setNotice(`已删除角色：${r.display_name}（${r.name}）`)
      await loadRoles()
    } catch (err) {
      setError((err as Error).message)
    }
  }

  const isEditingAdmin = modalMode === 'edit' && editingRole?.name === 'admin'
  const isEditingUser = modalMode === 'edit' && editingRole?.name === 'user'

  return (
    <div className="admin-section">
      {/* KPI */}
      <div className="admin-kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">角色总数</div>
          <div className="kpi-value">{stats.total}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">自定义角色</div>
          <div className="kpi-value kpi-running">{stats.customCount}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">全库可见角色</div>
          <div className="kpi-value">{stats.allDocsCount}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">已分配账号</div>
          <div className="kpi-value">{stats.assignedUsers}</div>
        </div>
      </div>

      {/* 规则提示条 */}
      <div className="admin-info-strip">
        <strong>角色与权限联动：</strong>
        管理平台与全员日志访问仅限 <code>admin</code>（需叠加 <code>.env</code> 白名单）；自定义角色用于精细划分{' '}
        <strong>RAG 知识库目录访问范围</strong>，创建后可在「账号管理」直接分配，修改目录策略后下一次对话立即生效。
        {obsidianRoot && <span className="admin-root-hint"> · 知识库根目录：{obsidianRoot}</span>}
      </div>

      {error && <div className="admin-alert error">{error}</div>}
      {notice && <div className="admin-alert success">{notice}</div>}

      {/* 工具栏 */}
      <div className="admin-toolbar">
        <input
          type="text"
          className="admin-search"
          placeholder="搜索角色标识、名称、说明或可见目录…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <div className="admin-toolbar-actions">
          <button className="btn-secondary" onClick={() => void loadRoles()} disabled={loading}>
            {loading ? '刷新中…' : '刷新列表'}
          </button>
          <button className="btn-primary-solid" onClick={openCreate}>
            + 新增角色
          </button>
        </div>
      </div>

      {/* 角色列表 */}
      <div className="admin-card-table-wrap">
        <table className="admin-table">
          <thead>
            <tr>
              <th>角色标识与名称</th>
              <th>说明</th>
              <th>RAG 文档访问范围</th>
              <th>关联账号</th>
              <th className="col-actions">操作</th>
            </tr>
          </thead>
          <tbody>
            {!loading && filtered.length === 0 && (
              <tr>
                <td colSpan={5} className="admin-table-empty">
                  暂无匹配的角色记录
                </td>
              </tr>
            )}
            {filtered.map((r) => {
              const cannotDelete = r.is_builtin || r.user_count > 0
              const deleteReason = r.is_builtin
                ? '系统内置角色不可删除'
                : r.user_count > 0
                  ? `仍有 ${r.user_count} 个账号使用该角色，请先调整账号角色`
                  : '删除该自定义角色'
              return (
                <tr key={r.name}>
                  <td>
                    <div className="role-identity-cell">
                      <span className={roleBadgeClass(r.name)}>{r.name}</span>
                      <span className="role-display-name">{r.display_name}</span>
                      <span className={`role-kind-tag${r.is_builtin ? ' builtin' : ''}`}>
                        {r.is_builtin ? '内置' : '自定义'}
                      </span>
                    </div>
                  </td>
                  <td className="admin-muted-cell role-desc-cell">
                    {r.description || '—'}
                  </td>
                  <td>
                    {r.all_docs ? (
                      <span className="vis-badge vis-all">全库文档可见</span>
                    ) : r.allowed_dirs.length > 0 ? (
                      <div className="role-dirs-list">
                        {r.allowed_dirs.map((d) => (
                          <span key={d} className="dir-chip">
                            {d}
                          </span>
                        ))}
                        {r.inherits_env_default && (
                          <span className="role-env-hint" title={envDirs.join(', ')}>
                            跟随 .env
                          </span>
                        )}
                      </div>
                    ) : (
                      <span className="vis-badge vis-none">无可见目录</span>
                    )}
                  </td>
                  <td>
                    {r.user_count > 0 ? (
                      <button
                        type="button"
                        className="role-member-btn"
                        onClick={() => setViewingMembers(r)}
                      >
                        {r.user_count} 人 · {r.users.slice(0, 2).join(', ')}
                        {r.users.length > 2 ? ` 等` : ''}
                      </button>
                    ) : (
                      <span className="admin-muted-cell">0 人</span>
                    )}
                  </td>
                  <td className="col-actions">
                    <button className="btn-xs" onClick={() => openEdit(r)}>
                      编辑权限
                    </button>
                    <button
                      className="btn-xs btn-xs-danger"
                      disabled={cannotDelete}
                      title={deleteReason}
                      onClick={() => void handleDelete(r)}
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

      {/* 新增 / 编辑角色弹窗 */}
      {modalMode && (
        <div className="admin-modal-backdrop" onClick={closeModal}>
          <form
            className="admin-modal admin-modal-lg"
            onClick={(e) => e.stopPropagation()}
            onSubmit={handleSubmit}
          >
            <h3>
              {modalMode === 'create'
                ? '新增自定义角色'
                : `编辑角色：${editingRole?.display_name}（${editingRole?.name}）`}
            </h3>

            <div className="admin-form-row">
              <label>
                角色标识（英文小写，创建后不可改）
                <input
                  type="text"
                  required
                  disabled={modalMode === 'edit'}
                  pattern="^[a-z][a-z0-9_-]{0,31}$"
                  title="小写字母开头，仅含小写字母、数字、下划线或短横线，最长 32 位"
                  placeholder="例如：backend_dev、researcher"
                  value={formName}
                  onChange={(e) => setFormName(e.target.value.toLowerCase())}
                  autoFocus={modalMode === 'create'}
                />
              </label>
              <label>
                显示名称
                <input
                  type="text"
                  required
                  maxLength={64}
                  placeholder="例如：后端研发、算法研究员"
                  value={formDisplayName}
                  onChange={(e) => setFormDisplayName(e.target.value)}
                  autoFocus={modalMode === 'edit'}
                />
              </label>
            </div>

            <label>
              角色说明
              <input
                type="text"
                maxLength={256}
                placeholder="描述该角色的职责与适用人群（可选）"
                value={formDescription}
                onChange={(e) => setFormDescription(e.target.value)}
              />
            </label>

            {/* RAG 访问范围 */}
            <div className="role-scope-box">
              <div className="role-scope-title">RAG 知识库访问范围</div>
              <div className="role-scope-modes">
                <button
                  type="button"
                  disabled={isEditingAdmin}
                  className={`filter-pill${!formAllDocs && !resetEnvDefault ? ' active' : ''}`}
                  onClick={() => {
                    setFormAllDocs(false)
                    setResetEnvDefault(false)
                  }}
                >
                  指定子目录白名单
                </button>
                <button
                  type="button"
                  className={`filter-pill${formAllDocs ? ' active' : ''}`}
                  onClick={() => {
                    setFormAllDocs(true)
                    setResetEnvDefault(false)
                  }}
                >
                  全库文档可见
                </button>
                {isEditingUser && (
                  <button
                    type="button"
                    className={`filter-pill${resetEnvDefault ? ' active' : ''}`}
                    onClick={() => {
                      setFormAllDocs(false)
                      setResetEnvDefault(true)
                    }}
                  >
                    恢复跟随 .env 默认目录
                  </button>
                )}
              </div>

              {isEditingAdmin && (
                <div className="role-scope-hint">
                  内置 <code>admin</code> 角色固定拥有全库 RAG 文档访问权限（仅白名单内的管理员生效）。
                </div>
              )}

              {!isEditingAdmin && formAllDocs && (
                <div className="role-scope-hint">
                  该角色可检索知识库中全部已入库文档（注意：不授予管理平台 <code>/admin</code> 访问权）。
                </div>
              )}

              {isEditingUser && resetEnvDefault && (
                <div className="role-scope-hint">
                  恢复后将动态跟随环境变量配置：{envDirs.length > 0 ? envDirs.join(', ') : '（未配置）'}
                </div>
              )}

              {!formAllDocs && !resetEnvDefault && (
                <div className="role-dir-picker">
                  <div className="subdir-presets">
                    <span>知识库可选目录：</span>
                    {availableDirs.map((dir) => {
                      const active = formDirs.includes(dir)
                      return (
                        <button
                          key={dir}
                          type="button"
                          className={`filter-pill${active ? ' active' : ''}`}
                          onClick={() => toggleDir(dir)}
                        >
                          {active ? `✓ ${dir}` : `+ ${dir}`}
                        </button>
                      )
                    })}
                  </div>

                  <div className="role-custom-dir-row">
                    <input
                      type="text"
                      placeholder="手动添加相对子目录，例如：TeamA/Specs"
                      value={customDirInput}
                      onChange={(e) => setCustomDirInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          e.preventDefault()
                          addCustomDir()
                        }
                      }}
                    />
                    <button type="button" className="btn-secondary" onClick={addCustomDir}>
                      添加目录
                    </button>
                  </div>

                  <div className="role-selected-dirs">
                    {formDirs.length === 0 ? (
                      <span className="role-scope-hint">
                        当前未选择任何目录：该角色在对话时将无法检索任何 RAG 文档（安全默认 fail-closed）。
                      </span>
                    ) : (
                      formDirs.map((dir) => (
                        <span key={dir} className="dir-chip dir-chip-removable">
                          {dir}
                          <button
                            type="button"
                            aria-label={`移除目录 ${dir}`}
                            onClick={() => toggleDir(dir)}
                          >
                            ×
                          </button>
                        </span>
                      ))
                    )}
                  </div>
                </div>
              )}
            </div>

            {modalError && <div className="admin-alert error">{modalError}</div>}

            <div className="admin-modal-footer">
              <button type="button" className="btn-secondary" onClick={closeModal}>
                取消
              </button>
              <button type="submit" className="btn-primary-solid" disabled={submitting}>
                {submitting ? '保存中…' : modalMode === 'create' ? '确认创建' : '保存修改'}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* 成员列表弹窗 */}
      {viewingMembers && (
        <div className="admin-modal-backdrop" onClick={() => setViewingMembers(null)}>
          <div className="admin-modal" onClick={(e) => e.stopPropagation()}>
            <div className="admin-modal-head">
              <div>
                <h3>
                  角色成员：{viewingMembers.display_name}（{viewingMembers.name}）
                </h3>
                <div className="doc-path">共 {viewingMembers.user_count} 个关联账号</div>
              </div>
              <button className="btn-xs" onClick={() => setViewingMembers(null)}>
                关闭
              </button>
            </div>
            <div className="role-members-grid">
              {viewingMembers.users.map((u) => (
                <span key={u} className="role-member-pill">
                  {u}
                </span>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
