export type AdminRole = string

export interface AdminRoleItem {
  name: string
  display_name: string
  description: string
  is_builtin: boolean
  all_docs: boolean
  allowed_dirs: string[]
  inherits_env_default: boolean
  effective_allowed_dirs: string[]
  user_count: number
  users: string[]
}

export interface AdminRolesListResponse {
  roles: AdminRoleItem[]
  obsidian_root: string
  available_dirs: string[]
  env_user_allowed_dirs: string[]
}

export interface AdminUserItem {
  username: string
  role: AdminRole
  effective_role: AdminRole
  in_admin_whitelist: boolean
  role_display_name?: string
  rag_scope_summary?: string
}

export interface AdminUsersListResponse {
  users: AdminUserItem[]
  admin_whitelist: string[]
}

export interface AdminDocumentItem {
  source: string
  filename: string
  chunk_count: number
  total_chars: number
  visible_to_user: boolean
  visible_roles?: string[]
  preview: string
}

export interface AdminDocumentsListResponse {
  documents: AdminDocumentItem[]
  total_docs: number
  total_chunks: number
  obsidian_root: string
  user_allowed_dirs: string[]
}

export interface AdminDocumentChunkItem {
  id: string
  index: number
  content: string
  chars: number
}

export interface AdminDocumentChunksResponse {
  source: string
  chunks: AdminDocumentChunkItem[]
}

export interface AdminUpsertDocumentResponse {
  source: string
  filename: string
  chunk_count: number
  total_chars: number
  visible_to_user: boolean
  saved_to_disk: boolean
}
