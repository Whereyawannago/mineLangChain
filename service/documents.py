"""管理平台 RAG 文档管理 —— 查看、上传入库、切片预览与删除。

设计原则：
  - **以 Chroma 向量库为单一事实源**：列出文档与切块全部从 Chroma 聚合，确保管理后台看到的
    就是检索器实际能搜到的内容。
  - **权限可视化与检索一致**：每个文档的 ``visible_to_user`` 直接调用
    ``agent.rag.acl.doc_visible_to_role`` 判定，与运行期 ACLRetriever 使用同一套逻辑，
    避免「管理页显示可见、实际检索被拦」或反之的漂移。
  - **写入/删除同步更新 BM25 索引**：Chroma 变更后立刻强制重建 BM25 索引并通知上层刷新
    内存检索器，使新增/删除对 dense 与 sparse 双路同时生效。
  - **路径安全**：上传文档的 ``subdir`` / ``filename`` 严格防路径穿越（禁止 ``..``、
    绝对路径、盘符前缀），只允许 ``.md`` / ``.txt``。
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain_core.documents import Document

from agent.context.identity import (
    DEFAULT_OBSIDIAN_ROOT,
    ROLE_ADMIN,
    ROLE_USER,
    user_allowed_dirs,
)

if TYPE_CHECKING:
    from .users import RoleRecord
from agent.rag.acl import doc_visible_to_role
from agent.rag.bm25_index import (
    BM25_HASH_PATH,
    BM25_INDEX_PATH,
    _sig_path,
    load_or_build_bm25_retriever,
)
from agent.rag.embeddings import build_embeddings
from agent.rag.ingestion import split_documents
from agent.rag.vectorstore import collection_name, persist_dir

logger = logging.getLogger(__name__)

#: 允许上传的文件扩展名
ALLOWED_EXTENSIONS = (".md", ".txt")
#: 单文档最大字符数（约 500KB 纯文本），防止误传超大文件撑爆内存/embedding
MAX_DOC_CHARS = 500_000

_SAFE_SEGMENT_RE = re.compile(r"^[^\\/:*?\"<>|]+$")


def obsidian_root_path() -> Path:
    """解析当前知识库根目录（与 identity.py / demos 保持一致）。"""
    raw = (os.getenv("AGENT_OBSIDIAN_ROOT") or DEFAULT_OBSIDIAN_ROOT).strip()
    return Path(raw).expanduser().resolve()


def _norm_key(source: str) -> str:
    """用于比对 source 是否指向同一份文档（兼容 Windows 反斜杠 / 大小写）。"""
    cleaned = source.replace("\\", "/").strip()
    return cleaned.lower() if os.name == "nt" else cleaned


def _basename(source: str) -> str:
    parts = [p for p in source.replace("\\", "/").split("/") if p]
    return parts[-1] if parts else source


def sanitize_subdir(subdir: str) -> Path:
    """校验并规范化相对子目录（允许为空字符串或 '.' 表示根目录；禁止穿越）。"""
    raw = (subdir or "").strip().replace("\\", "/")
    if not raw or raw == ".":
        return Path(".")
    if raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise ValueError("子目录必须是相对路径，不能包含盘符或前导斜杠")
    parts: list[str] = []
    for seg in raw.split("/"):
        seg = seg.strip()
        if not seg or seg == ".":
            continue
        if seg == ".." or not _SAFE_SEGMENT_RE.match(seg):
            raise ValueError(f"子目录包含非法路径段：{seg!r}")
        parts.append(seg)
    return Path(*parts) if parts else Path(".")


def sanitize_filename(filename: str) -> str:
    """校验文件名：禁止路径分隔符与非法字符，仅允许 .md / .txt（无扩展名自动补 .md）。"""
    name = (filename or "").strip()
    if not name:
        raise ValueError("文件名不能为空")
    if "/" in name or "\\" in name or ".." in name:
        raise ValueError("文件名不能包含路径分隔符或 '..'")
    if not _SAFE_SEGMENT_RE.match(name):
        raise ValueError("文件名包含非法字符")
    lower = name.lower()
    if not any(lower.endswith(ext) for ext in ALLOWED_EXTENSIONS):
        if "." in name:
            raise ValueError(f"仅支持 {', '.join(ALLOWED_EXTENSIONS)} 格式的文本文档")
        name = f"{name}.md"
    return name


class DocumentManager:
    """基于 Chroma + BM25 的知识库文档管理器（支持依赖注入便于离线单测）。"""

    def __init__(self, *, vectorstore: Any = None, embeddings: Any = None) -> None:
        self._vectorstore = vectorstore
        self._embeddings = embeddings

    def _get_vectorstore(self, *, create_if_missing: bool = False) -> Any:
        if self._vectorstore is not None:
            return self._vectorstore
        from langchain_chroma import Chroma

        target_dir = persist_dir()
        if not target_dir.exists() and not create_if_missing:
            return None
        target_dir.mkdir(parents=True, exist_ok=True)
        if self._embeddings is None:
            self._embeddings = build_embeddings()
        self._vectorstore = Chroma(
            persist_directory=str(target_dir),
            embedding_function=self._embeddings,
            collection_name=collection_name(),
        )
        return self._vectorstore

    def _rebuild_bm25(self, vs: Any) -> None:
        """同步刷新 BM25 索引：有文档则重建，清空则移除旧索引文件。"""
        raw = vs.get(include=["documents"])
        docs = raw.get("documents", []) if isinstance(raw, dict) else []
        if docs:
            load_or_build_bm25_retriever(vs, force_rebuild=True)
        else:
            for p in (BM25_INDEX_PATH, BM25_HASH_PATH, _sig_path(BM25_INDEX_PATH)):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    logger.warning("[docs] 清理空库 BM25 文件失败：%s", p)

    def _acl_snapshot(self, roles: "list[RoleRecord] | None" = None) -> dict[str, Any]:
        user_dirs = self._effective_user_dirs(roles)
        return {
            "obsidian_root": str(obsidian_root_path()),
            "user_allowed_dirs": [str(p) for p in user_dirs],
        }

    def _effective_user_dirs(self, roles: "list[RoleRecord] | None" = None) -> tuple[Path, ...]:
        if roles:
            from .users import role_effective_paths

            user_rec = next((r for r in roles if r.name == ROLE_USER), None)
            if user_rec is not None:
                return role_effective_paths(user_rec)
        return user_allowed_dirs()

    def _visible_roles_for_doc(
        self, doc_probe: Document, roles: "list[RoleRecord] | None"
    ) -> list[str]:
        if not roles:
            allowed = user_allowed_dirs()
            vis = [ROLE_ADMIN]
            if doc_visible_to_role(doc_probe, role=ROLE_USER, allowed=allowed):
                vis.append(ROLE_USER)
            return vis
        from .users import role_effective_paths

        visible: list[str] = []
        for rec in roles:
            allowed = role_effective_paths(rec)
            if doc_visible_to_role(
                doc_probe, role=rec.name, allowed=allowed, all_docs=rec.all_docs
            ):
                visible.append(rec.name)
        return visible

    def discover_subdirs(self, extra_dirs: list[str] | None = None) -> list[str]:
        """汇总知识库可用相对子目录（磁盘顶层目录 + Chroma 已入库文档目录 + 默认预设）。"""
        dirs: set[str] = {"BackEndNote", "LangChainNote"}
        if extra_dirs:
            for d in extra_dirs:
                cleaned = d.strip().replace("\\", "/")
                if cleaned:
                    dirs.add(cleaned)

        root = obsidian_root_path()
        if root.is_dir():
            try:
                for child in root.iterdir():
                    if child.is_dir() and not child.name.startswith("."):
                        dirs.add(child.name)
            except OSError:
                pass

        vs = self._get_vectorstore(create_if_missing=False)
        if vs is not None:
            try:
                raw = vs.get(include=["metadatas"])
                for meta in raw.get("metadatas") or []:
                    src = str((meta or {}).get("source") or "")
                    if not src:
                        continue
                    try:
                        rel = Path(src.replace("\\", "/")).resolve().relative_to(root)
                        if len(rel.parts) >= 2:
                            dirs.add(rel.parts[0])
                    except (OSError, ValueError):
                        continue
            except Exception:  # noqa: BLE001
                pass

        return sorted(dirs)

    def list_documents(self, *, roles: "list[RoleRecord] | None" = None) -> dict[str, Any]:
        """聚合返回 Chroma 中全部文档的摘要信息与 ACL 可见性。"""
        acl_info = self._acl_snapshot(roles)
        user_rec = next((r for r in (roles or []) if r.name == ROLE_USER), None)
        user_all_docs = bool(user_rec and user_rec.all_docs)
        allowed = self._effective_user_dirs(roles)
        vs = self._get_vectorstore(create_if_missing=False)
        if vs is None:
            return {
                "documents": [],
                "total_docs": 0,
                "total_chunks": 0,
                **acl_info,
            }

        raw = vs.get(include=["documents", "metadatas"])
        texts = raw.get("documents") or []
        metas = raw.get("metadatas") or []

        grouped: dict[str, dict[str, Any]] = {}
        for text, meta in zip(texts, metas):
            source = str((meta or {}).get("source") or "unknown")
            entry = grouped.get(source)
            content = str(text or "")
            if entry is None:
                doc_probe = Document(page_content="", metadata={"source": source})
                entry = {
                    "source": source,
                    "filename": _basename(source),
                    "chunk_count": 0,
                    "total_chars": 0,
                    "visible_to_user": doc_visible_to_role(
                        doc_probe, role=ROLE_USER, allowed=allowed, all_docs=user_all_docs
                    ),
                    "visible_roles": self._visible_roles_for_doc(doc_probe, roles),
                    "preview": content[:180].strip(),
                }
                grouped[source] = entry
            entry["chunk_count"] += 1
            entry["total_chars"] += len(content)

        docs_list = sorted(grouped.values(), key=lambda d: (not d["visible_to_user"], d["source"]))
        return {
            "documents": docs_list,
            "total_docs": len(docs_list),
            "total_chunks": len(texts),
            **acl_info,
        }

    def get_document_chunks(self, source: str) -> list[dict[str, Any]]:
        """获取指定 source 的所有切块明细（用于管理后台预览）。"""
        vs = self._get_vectorstore(create_if_missing=False)
        if vs is None:
            return []
        target = _norm_key(source)
        raw = vs.get(include=["documents", "metadatas"])
        ids = raw.get("ids") or []
        texts = raw.get("documents") or []
        metas = raw.get("metadatas") or []

        chunks: list[dict[str, Any]] = []
        for idx, (cid, text, meta) in enumerate(zip(ids, texts, metas)):
            src = str((meta or {}).get("source") or "")
            if _norm_key(src) == target:
                content = str(text or "")
                chunks.append({
                    "id": str(cid),
                    "index": len(chunks) + 1,
                    "content": content,
                    "chars": len(content),
                })
        return chunks

    def upsert_document(
        self,
        *,
        filename: str,
        content: str,
        subdir: str = "BackEndNote",
        save_to_disk: bool = True,
        roles: "list[RoleRecord] | None" = None,
    ) -> dict[str, Any]:
        """上传/新建文档：切块 → 覆盖写入 Chroma → 重建 BM25。"""
        clean_name = sanitize_filename(filename)
        rel_dir = sanitize_subdir(subdir)
        text = content.strip()
        if not text:
            raise ValueError("文档正文不能为空")
        if len(text) > MAX_DOC_CHARS:
            raise ValueError(f"文档正文超过上限（最多 {MAX_DOC_CHARS} 字符）")

        root = obsidian_root_path()
        target_path = (root / rel_dir / clean_name).resolve()
        # 双保险：确认 resolve 后仍在 root 之下
        if not target_path.is_relative_to(root):
            raise ValueError("目标路径越出知识库根目录")
        source_str = str(target_path)

        saved_to_disk = False
        if save_to_disk:
            try:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                target_path.write_text(content, encoding="utf-8")
                saved_to_disk = True
            except OSError as exc:
                # 例如 Docker 中语料卷是 :ro 只读挂载，仍允许写入向量库索引
                logger.warning("[docs] 无法落盘到 %s（仅写入向量库）：%s", target_path, exc)

        vs = self._get_vectorstore(create_if_missing=True)
        # 幂等覆盖：先删除同名旧切块
        self._delete_ids_for_source(vs, source_str)

        splits = split_documents([Document(page_content=content, metadata={"source": source_str})])
        if not splits:
            raise ValueError("文档切分结果为空")
        vs.add_documents(splits)
        self._rebuild_bm25(vs)

        user_rec = next((r for r in (roles or []) if r.name == ROLE_USER), None)
        user_all_docs = bool(user_rec and user_rec.all_docs)
        allowed = self._effective_user_dirs(roles)
        visible_to_user = doc_visible_to_role(
            Document(page_content="", metadata={"source": source_str}),
            role=ROLE_USER,
            allowed=allowed,
            all_docs=user_all_docs,
        )
        logger.info(
            "[docs] 已入库 source=%s chunks=%d visible_to_user=%s saved_to_disk=%s",
            source_str, len(splits), visible_to_user, saved_to_disk,
        )
        return {
            "source": source_str,
            "filename": clean_name,
            "chunk_count": len(splits),
            "total_chars": sum(len(s.page_content) for s in splits),
            "visible_to_user": visible_to_user,
            "saved_to_disk": saved_to_disk,
        }

    def _delete_ids_for_source(self, vs: Any, source: str) -> int:
        target = _norm_key(source)
        raw = vs.get(include=["metadatas"])
        ids = raw.get("ids") or []
        metas = raw.get("metadatas") or []
        matched = [
            cid for cid, meta in zip(ids, metas)
            if _norm_key(str((meta or {}).get("source") or "")) == target
        ]
        if matched:
            vs.delete(ids=matched)
        return len(matched)

    def delete_document(self, source: str) -> int:
        """从 Chroma 删除指定 source 的全部切块并同步刷新 BM25。返回删除的切块数。"""
        vs = self._get_vectorstore(create_if_missing=False)
        if vs is None:
            return 0
        deleted = self._delete_ids_for_source(vs, source)
        if deleted > 0:
            self._rebuild_bm25(vs)
            logger.info("[docs] 已删除索引 source=%s chunks=%d", source, deleted)
        return deleted
