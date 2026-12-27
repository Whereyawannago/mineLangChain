import { type ChangeEvent, type FormEvent, useCallback, useEffect, useMemo, useState } from 'react'

import {
  deleteAdminDocument,
  fetchAdminDocuments,
  fetchDocumentChunks,
  upsertAdminDocument,
} from './api'
import type { AdminDocumentChunkItem, AdminDocumentItem } from './types'

type VisibilityFilter = 'all' | 'user' | 'admin_only'

export function DocumentsTab() {
  const [docs, setDocs] = useState<AdminDocumentItem[]>([])
  const [totalChunks, setTotalChunks] = useState(0)
  const [obsidianRoot, setObsidianRoot] = useState('')
  const [allowedDirs, setAllowedDirs] = useState<string[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const [query, setQuery] = useState('')
  const [visFilter, setVisFilter] = useState<VisibilityFilter>('all')

  // 上传 / 新建弹窗
  const [showUpload, setShowUpload] = useState(false)
  const [filename, setFilename] = useState('')
  const [subdir, setSubdir] = useState('BackEndNote')
  const [content, setContent] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [modalError, setModalError] = useState<string | null>(null)

  // 切片预览弹窗
  const [previewDoc, setPreviewDoc] = useState<AdminDocumentItem | null>(null)
  const [chunks, setChunks] = useState<AdminDocumentChunkItem[]>([])
  const [chunksLoading, setChunksLoading] = useState(false)

  const loadDocs = useCallback(async () => {
    setLoading(true)
    try {
      const data = await fetchAdminDocuments()
      setDocs(data.documents)
      setTotalChunks(data.total_chunks)
      setObsidianRoot(data.obsidian_root)
      setAllowedDirs(data.user_allowed_dirs)
      setError(null)
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadDocs()
  }, [loadDocs])

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return docs.filter((d) => {
      if (visFilter === 'user' && !d.visible_to_user) return false
      if (visFilter === 'admin_only' && d.visible_to_user) return false
      if (!q) return true
      return (
        d.filename.toLowerCase().includes(q) ||
        d.source.toLowerCase().includes(q) ||
        d.preview.toLowerCase().includes(q)
      )
    })
  }, [docs, query, visFilter])

  const stats = useMemo(() => {
    const userVisible = docs.filter((d) => d.visible_to_user).length
    const adminOnly = docs.length - userVisible
    return { totalDocs: docs.length, totalChunks, userVisible, adminOnly }
  }, [docs, totalChunks])

  const openUpload = () => {
    setFilename('')
    setSubdir('BackEndNote')
    setContent('')
    setModalError(null)
    setShowUpload(true)
  }

  const onFilePick = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    setFilename(file.name)
    try {
      const text = await file.text()
      setContent(text)
      setModalError(null)
    } catch {
      setModalError('读取本地文件失败，请确认是 UTF-8 编码的文本/Markdown 文件')
    }
  }

  const handleUpload = async (e: FormEvent) => {
    e.preventDefault()
    if (submitting) return
    setSubmitting(true)
    setModalError(null)
    try {
      const res = await upsertAdminDocument({
        filename: filename.trim(),
        subdir: subdir.trim(),
        content,
        save_to_disk: true,
      })
      setShowUpload(false)
      setNotice(
        `已入库「${res.filename}」（${res.chunk_count} 个切块 · ${
          res.visible_to_user ? '全员可见' : '仅管理员可见'
        }），BM25 与检索器正在后台热同步`,
      )
      await loadDocs()
    } catch (err) {
      setModalError((err as Error).message)
    } finally {
      setSubmitting(false)
    }
  }

  const openChunks = async (doc: AdminDocumentItem) => {
    setPreviewDoc(doc)
    setChunks([])
    setChunksLoading(true)
    try {
      const res = await fetchDocumentChunks(doc.source)
      setChunks(res.chunks)
    } catch (err) {
      setError((err as Error).message)
      setPreviewDoc(null)
    } finally {
      setChunksLoading(false)
    }
  }

  const handleDelete = async (doc: AdminDocumentItem) => {
    if (
      !window.confirm(
        `确认从 RAG 知识库移除文档「${doc.filename}」？\n（共 ${doc.chunk_count} 个切块将被移出 Chroma 与 BM25 索引）`,
      )
    ) {
      return
    }
    try {
      const res = await deleteAdminDocument(doc.source)
      setNotice(`已从知识库移除「${doc.filename}」（删除 ${res.deleted_chunks} 个切块）`)
      await loadDocs()
    } catch (err) {
      setError((err as Error).message)
    }
  }

  return (
    <div className="admin-section">
      {/* KPI */}
      <div className="admin-kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">已入库文档</div>
          <div className="kpi-value">{stats.totalDocs}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">向量切块总数</div>
          <div className="kpi-value kpi-running">{stats.totalChunks}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">全员可见（user+admin）</div>
          <div className="kpi-value">{stats.userVisible}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">仅管理员可见（admin）</div>
          <div className="kpi-value kpi-warn">{stats.adminOnly}</div>
        </div>
      </div>

      {/* ACL 规则条 */}
      <div className="admin-info-strip">
        <strong>RAG 权限规则：</strong>
        <code>admin</code> 可检索全部文档；<code>user</code> 仅可检索白名单目录：
        {allowedDirs.length > 0 ? (
          allowedDirs.map((dir) => (
            <code key={dir} style={{ marginLeft: 6 }}>
              {dir}
            </code>
          ))
        ) : (
          <span>（无）</span>
        )}
        {obsidianRoot && (
          <span className="admin-root-hint"> · 知识库根目录：{obsidianRoot}</span>
        )}
      </div>

      {error && <div className="admin-alert error">{error}</div>}
      {notice && <div className="admin-alert success">{notice}</div>}

      {/* 工具栏 */}
      <div className="admin-toolbar">
        <div className="admin-toolbar-left">
          <input
            type="text"
            className="admin-search"
            placeholder="搜索文件名、路径或正文摘要…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <div className="logs-status-pills">
            <button
              className={`filter-pill${visFilter === 'all' ? ' active' : ''}`}
              onClick={() => setVisFilter('all')}
            >
              全部
            </button>
            <button
              className={`filter-pill${visFilter === 'user' ? ' active' : ''}`}
              onClick={() => setVisFilter('user')}
            >
              全员可见
            </button>
            <button
              className={`filter-pill${visFilter === 'admin_only' ? ' active' : ''}`}
              onClick={() => setVisFilter('admin_only')}
            >
              仅管理员
            </button>
          </div>
        </div>
        <div className="admin-toolbar-actions">
          <button className="btn-secondary" onClick={() => void loadDocs()} disabled={loading}>
            {loading ? '刷新中…' : '刷新列表'}
          </button>
          <button className="btn-primary-solid" onClick={openUpload}>
            + 上传 / 新建文档
          </button>
        </div>
      </div>

      {/* 文档列表 */}
      <div className="admin-card-table-wrap">
        <table className="admin-table">
          <thead>
            <tr>
              <th>文档名称与路径</th>
              <th>角色权限</th>
              <th>切块 / 字数</th>
              <th className="col-actions">操作</th>
            </tr>
          </thead>
          <tbody>
            {!loading && filtered.length === 0 && (
              <tr>
                <td colSpan={4} className="admin-table-empty">
                  暂无匹配的入库文档
                </td>
              </tr>
            )}
            {filtered.map((doc) => (
              <tr key={doc.source}>
                <td>
                  <div className="doc-name">{doc.filename}</div>
                  <div className="doc-path" title={doc.source}>
                    {doc.source}
                  </div>
                  {doc.preview && <div className="doc-preview">{doc.preview}</div>}
                </td>
                <td>
                  <div className="doc-vis-cell">
                    {doc.visible_to_user ? (
                      <span className="vis-badge vis-all">全员可见</span>
                    ) : (
                      <span className="vis-badge vis-admin">仅管理员 / 指定角色</span>
                    )}
                    {doc.visible_roles && doc.visible_roles.length > 0 && (
                      <div className="doc-roles-chips">
                        {doc.visible_roles.map((roleName) => (
                          <span
                            key={roleName}
                            className={`role-mini-chip${roleName === 'admin' ? ' is-admin' : ''}`}
                          >
                            {roleName}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                </td>
                <td className="admin-mono-cell">
                  {doc.chunk_count} 块 · {doc.total_chars.toLocaleString()} 字
                </td>
                <td className="col-actions">
                  <button className="btn-xs" onClick={() => void openChunks(doc)}>
                    查看切片
                  </button>
                  <button
                    className="btn-xs btn-xs-danger"
                    onClick={() => void handleDelete(doc)}
                  >
                    删除
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* 上传 / 新建文档弹窗 */}
      {showUpload && (
        <div className="admin-modal-backdrop" onClick={() => setShowUpload(false)}>
          <form
            className="admin-modal admin-modal-lg"
            onClick={(e) => e.stopPropagation()}
            onSubmit={handleUpload}
          >
            <h3>上传 / 新建 RAG 文档</h3>

            <label>
              从本地选择 .md / .txt 文件（可选，也可直接在下方编辑）
              <input type="file" accept=".md,.txt,text/markdown,text/plain" onChange={onFilePick} />
            </label>

            <div className="admin-form-row">
              <label>
                文件名（.md / .txt）
                <input
                  type="text"
                  required
                  placeholder="例如：api-guide.md"
                  value={filename}
                  onChange={(e) => setFilename(e.target.value)}
                />
              </label>
              <label>
                目标子目录（决定 RAG 角色可见范围）
                <input
                  type="text"
                  required
                  placeholder="例如：BackEndNote 或 LangChainNote"
                  value={subdir}
                  onChange={(e) => setSubdir(e.target.value)}
                />
              </label>
            </div>

            <div className="subdir-presets">
              <span>快速目录：</span>
              <button
                type="button"
                className={`filter-pill${subdir === 'BackEndNote' ? ' active' : ''}`}
                onClick={() => setSubdir('BackEndNote')}
              >
                BackEndNote（全员可见）
              </button>
              <button
                type="button"
                className={`filter-pill${subdir === 'LangChainNote' ? ' active' : ''}`}
                onClick={() => setSubdir('LangChainNote')}
              >
                LangChainNote（仅管理员）
              </button>
              <button
                type="button"
                className={`filter-pill${subdir === 'AdminOnly' ? ' active' : ''}`}
                onClick={() => setSubdir('AdminOnly')}
              >
                AdminOnly（仅管理员）
              </button>
            </div>

            <label>
              文档正文（Markdown / 纯文本）
              <textarea
                rows={10}
                required
                placeholder="# 文档标题&#10;&#10;在这里输入或粘贴需要入库的知识内容…"
                value={content}
                onChange={(e) => setContent(e.target.value)}
              />
            </label>

            {modalError && <div className="admin-alert error">{modalError}</div>}

            <div className="admin-modal-footer">
              <button type="button" className="btn-secondary" onClick={() => setShowUpload(false)}>
                取消
              </button>
              <button type="submit" className="btn-primary-solid" disabled={submitting}>
                {submitting ? '正在切块并写入向量库…' : '保存并入库'}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* 切片预览弹窗 */}
      {previewDoc && (
        <div className="admin-modal-backdrop" onClick={() => setPreviewDoc(null)}>
          <div className="admin-modal admin-modal-lg" onClick={(e) => e.stopPropagation()}>
            <div className="admin-modal-head">
              <div>
                <h3>文档切片预览：{previewDoc.filename}</h3>
                <div className="doc-path">{previewDoc.source}</div>
              </div>
              <button className="btn-xs" onClick={() => setPreviewDoc(null)}>
                关闭
              </button>
            </div>

            <div className="chunks-list">
              {chunksLoading && <div className="logs-empty">正在读取切片…</div>}
              {!chunksLoading && chunks.length === 0 && (
                <div className="logs-empty">未找到切块内容</div>
              )}
              {chunks.map((c) => (
                <div key={c.id} className="chunk-card">
                  <div className="chunk-card-head">
                    <span>Chunk #{c.index}</span>
                    <span>{c.chars} 字符</span>
                  </div>
                  <pre className="chunk-card-body">{c.content}</pre>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
