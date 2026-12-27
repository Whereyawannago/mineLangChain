import { apiFetch, errorDetail } from '../auth/api'
import type {
  AdminDocumentChunksResponse,
  AdminDocumentsListResponse,
  AdminRole,
  AdminRoleItem,
  AdminRolesListResponse,
  AdminUpsertDocumentResponse,
  AdminUserItem,
  AdminUsersListResponse,
} from './types'

export async function fetchAdminRoles(): Promise<AdminRolesListResponse> {
  const resp = await apiFetch('/api/admin/roles')
  if (!resp.ok) throw new Error(await errorDetail(resp, `获取角色列表失败（HTTP ${resp.status}）`))
  return (await resp.json()) as AdminRolesListResponse
}

export async function createAdminRole(payload: {
  name: string
  display_name: string
  description?: string
  all_docs?: boolean
  allowed_dirs?: string[]
}): Promise<AdminRoleItem> {
  const resp = await apiFetch('/api/admin/roles', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, `创建角色失败（HTTP ${resp.status}）`))
  return (await resp.json()) as AdminRoleItem
}

export async function updateAdminRole(
  roleName: string,
  payload: {
    display_name?: string
    description?: string
    all_docs?: boolean
    allowed_dirs?: string[]
    reset_to_env_default?: boolean
  },
): Promise<AdminRoleItem> {
  const resp = await apiFetch(`/api/admin/roles/${encodeURIComponent(roleName)}`, {
    method: 'PUT',
    body: JSON.stringify(payload),
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, `更新角色失败（HTTP ${resp.status}）`))
  return (await resp.json()) as AdminRoleItem
}

export async function deleteAdminRole(roleName: string): Promise<void> {
  const resp = await apiFetch(`/api/admin/roles/${encodeURIComponent(roleName)}`, {
    method: 'DELETE',
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, `删除角色失败（HTTP ${resp.status}）`))
}

export async function fetchAdminUsers(): Promise<AdminUsersListResponse> {
  const resp = await apiFetch('/api/admin/users')
  if (!resp.ok) throw new Error(await errorDetail(resp, `获取账号列表失败（HTTP ${resp.status}）`))
  return (await resp.json()) as AdminUsersListResponse
}

export async function createAdminUser(payload: {
  username: string
  password: string
  role: AdminRole
}): Promise<AdminUserItem> {
  const resp = await apiFetch('/api/admin/users', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, `创建账号失败（HTTP ${resp.status}）`))
  return (await resp.json()) as AdminUserItem
}

export async function updateAdminUser(
  username: string,
  payload: { role?: AdminRole; password?: string },
): Promise<AdminUserItem> {
  const resp = await apiFetch(`/api/admin/users/${encodeURIComponent(username)}`, {
    method: 'PUT',
    body: JSON.stringify(payload),
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, `更新账号失败（HTTP ${resp.status}）`))
  return (await resp.json()) as AdminUserItem
}

export async function deleteAdminUser(username: string): Promise<void> {
  const resp = await apiFetch(`/api/admin/users/${encodeURIComponent(username)}`, {
    method: 'DELETE',
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, `删除账号失败（HTTP ${resp.status}）`))
}

export async function fetchAdminDocuments(): Promise<AdminDocumentsListResponse> {
  const resp = await apiFetch('/api/admin/documents')
  if (!resp.ok) throw new Error(await errorDetail(resp, `获取文档列表失败（HTTP ${resp.status}）`))
  return (await resp.json()) as AdminDocumentsListResponse
}

export async function fetchDocumentChunks(source: string): Promise<AdminDocumentChunksResponse> {
  const resp = await apiFetch(`/api/admin/documents/chunks?source=${encodeURIComponent(source)}`)
  if (!resp.ok) throw new Error(await errorDetail(resp, `获取文档切片失败（HTTP ${resp.status}）`))
  return (await resp.json()) as AdminDocumentChunksResponse
}

export async function upsertAdminDocument(payload: {
  filename: string
  subdir: string
  content: string
  save_to_disk?: boolean
}): Promise<AdminUpsertDocumentResponse> {
  const resp = await apiFetch('/api/admin/documents', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, `入库文档失败（HTTP ${resp.status}）`))
  return (await resp.json()) as AdminUpsertDocumentResponse
}

export async function deleteAdminDocument(source: string): Promise<{ deleted_chunks: number }> {
  const resp = await apiFetch(`/api/admin/documents?source=${encodeURIComponent(source)}`, {
    method: 'DELETE',
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, `删除文档失败（HTTP ${resp.status}）`))
  return (await resp.json()) as { deleted_chunks: number }
}
