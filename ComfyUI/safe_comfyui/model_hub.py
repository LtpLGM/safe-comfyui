"""Local model scanner, primary remote repo 3-way diff, and parallel download/upload manager."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
import logging
import os
import tempfile
import threading
import time
import uuid
from typing import Any, Callable
from urllib.parse import unquote, urljoin, urlparse

import aiohttp

import folder_paths
import safe_comfyui
from safe_comfyui.repo_providers import (
    ALL_MODEL_EXTENSIONS,
    RepoFile,
    RepoInspectResult,
    build_auth_headers,
    extract_single_file_from_git,
    inspect_repository,
    normalize_category,
    resolve_effective_token,
    upload_file_to_repo,
)

logger = logging.getLogger("safe_comfyui.model_hub")

_EXCLUDED_LOCAL_CATEGORIES = frozenset({
    "configs",
    "custom_nodes",
    "datasets",
    "diffusers",
})

_PRIORITY_CATEGORIES = (
    "checkpoints",
    "loras",
    "controlnet",
    "vae",
    "diffusion_models",
    "text_encoders",
    "clip_vision",
    "upscale_models",
    "embeddings",
    "style_models",
    "latent_upscale_models",
    "hypernetworks",
    "gligen",
    "photomaker",
    "model_patches",
    "audio_encoders",
    "vae_approx",
    "LLM",
)

DEFAULT_CHUNK_THRESHOLD_BYTES = 16 * 1024 * 1024  # 16 MiB
DEFAULT_STREAM_BUFFER_BYTES = 512 * 1024  # 512 KiB
DEFAULT_PRIMARY_CACHE_TTL_SEC = 60.0


def list_available_categories() -> list[dict[str, Any]]:
    """Return ordered list of valid ComfyUI model folder categories and their disk directories."""
    all_keys = [
        k for k in folder_paths.folder_names_and_paths.keys()
        if k not in _EXCLUDED_LOCAL_CATEGORIES
    ]
    ordered: list[str] = [k for k in _PRIORITY_CATEGORIES if k in all_keys]
    ordered.extend(sorted(k for k in all_keys if k not in ordered))

    result: list[dict[str, Any]] = []
    for cat in ordered:
        dirs = list(folder_paths.get_folder_paths(cat))
        result.append({
            "name": cat,
            "folders": dirs,
            "default_folder": dirs[0] if dirs else os.path.join(folder_paths.models_dir, cat),
        })
    return result


def scan_local_models() -> dict[str, list[dict[str, Any]]]:
    """Scan all configured ComfyUI model directories for weight files (including .senc and .gguf)."""
    categories = list_available_categories()
    by_category: dict[str, list[dict[str, Any]]] = {}

    for cat_info in categories:
        cat = cat_info["name"]
        seen_rel: set[str] = set()
        items: list[dict[str, Any]] = []
        for path_index, root_dir in enumerate(cat_info["folders"]):
            if not root_dir or not os.path.isdir(root_dir):
                continue
            for dirpath, subdirs, filenames in os.walk(root_dir, followlinks=True):
                subdirs[:] = [d for d in subdirs if not d.startswith(".") and d != ".git"]
                for fname in filenames:
                    if fname.startswith(".") or fname.endswith(".scydownload.part"):
                        continue
                    ext = os.path.splitext(fname)[1].lower()
                    if ext not in ALL_MODEL_EXTENSIONS:
                        continue
                    full_path = os.path.join(dirpath, fname)
                    rel_path = os.path.relpath(full_path, root_dir).replace("\\", "/")
                    if rel_path in seen_rel:
                        continue
                    seen_rel.add(rel_path)
                    try:
                        st = os.stat(full_path)
                        size = int(st.st_size)
                        mtime = float(st.st_mtime)
                    except OSError:
                        size = 0
                        mtime = 0.0
                    items.append({
                        "category": cat,
                        "name": fname,
                        "relative_path": rel_path,
                        "full_path": full_path,
                        "path_index": path_index,
                        "size": size,
                        "mtime": mtime,
                        "ext": ext,
                        "is_encrypted": (ext == ".senc"),
                        "sync_status": "local",
                        "download_url": None,
                        "provider": None,
                    })
        items.sort(key=lambda x: x["relative_path"].lower())
        by_category[cat] = items

    return by_category


def _sanitize_relative_subpath(raw_subpath: str) -> str:
    cleaned = (raw_subpath or "").replace("\\", "/").strip()
    if not cleaned:
        raise ValueError("目标文件名不能为空")
    parts = [p for p in cleaned.split("/") if p]
    if not parts:
        raise ValueError("目标文件名不能为空")
    for part in parts:
        if part in (".", "..") or ":" in part or "\x00" in part:
            raise ValueError(f"非法的目标路径片段: {part}")
    return "/".join(parts)


def resolve_download_target(category: str, relative_subpath: str) -> tuple[str, str, str]:
    """Validate category & relative_subpath and return (canonical_category, clean_rel, abs_dest_path)."""
    canonical = normalize_category(category)
    valid_names = {c["name"] for c in list_available_categories()}
    if canonical not in valid_names:
        raise ValueError(f"不支持的模型分类目录: {category}")

    clean_rel = _sanitize_relative_subpath(relative_subpath)
    folders = folder_paths.get_folder_paths(canonical)
    base_dir = folders[0] if folders else os.path.join(folder_paths.models_dir, canonical)
    base_dir = os.path.abspath(base_dir)
    dest_path = os.path.abspath(os.path.join(base_dir, *clean_rel.split("/")))

    if not folder_paths.is_within_directory(base_dir, dest_path):
        raise ValueError("检测到非法路径穿越，已拒绝写入目标路径")
    return canonical, clean_rel, dest_path


def resolve_local_model_path(category: str, relative_path: str) -> tuple[str, str, str]:
    """Locate an existing local model file safely within configured ComfyUI model directories."""
    canonical = normalize_category(category)
    valid_names = {c["name"] for c in list_available_categories()}
    if canonical not in valid_names:
        raise ValueError(f"不支持的模型分类目录: {category}")

    clean_rel = _sanitize_relative_subpath(relative_path)
    for root_dir in folder_paths.get_folder_paths(canonical):
        base_dir = os.path.abspath(root_dir)
        candidate = os.path.abspath(os.path.join(base_dir, *clean_rel.split("/")))
        if folder_paths.is_within_directory(base_dir, candidate) and os.path.isfile(candidate):
            return canonical, clean_rel, candidate

    raise FileNotFoundError(f"本地未找到模型文件: {canonical}/{clean_rel}")


def invalidate_comfyui_model_caches() -> None:
    """Refresh ComfyUI folder_paths and ModelFileManager caches so newly downloaded models appear immediately."""
    try:
        folder_paths.filename_list_cache.clear()
    except Exception:
        pass
    try:
        import server as comfy_server

        inst = getattr(comfy_server.PromptServer, "instance", None)
        if inst is not None and hasattr(inst, "model_file_manager"):
            inst.model_file_manager.clear_cache()
    except Exception:
        pass


def _emit_ws_event(event_name: str, payload: dict[str, Any]) -> None:
    try:
        import server as comfy_server

        inst = getattr(comfy_server.PromptServer, "instance", None)
        if inst is not None and hasattr(inst, "send_sync"):
            inst.send_sync(event_name, payload)
    except Exception:
        pass


@dataclass
class TransferTask:
    task_id: str
    direction: str  # "download" | "upload"
    status: str  # queued | encrypting | downloading | uploading | completed | failed | cancelled
    provider: str
    name: str
    category: str
    relative_path: str
    target_path: str
    total_bytes: int | None = None
    transferred_bytes: int = 0
    speed_bps: float = 0.0
    chunks: int = 1
    upload_mode: str | None = None  # raw | encrypt_senc
    remote_path: str | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        pct = 0.0
        if self.status == "completed":
            pct = 100.0
        elif self.total_bytes and self.total_bytes > 0:
            pct = min(99.9, round(self.transferred_bytes * 100.0 / self.total_bytes, 2))
        data = asdict(self)
        data["progress"] = pct
        return data


class PrimaryRepoCache:
    """Short-lived in-memory cache for the read-only primary remote repository scy_models index."""

    def __init__(self, ttl_seconds: float = DEFAULT_PRIMARY_CACHE_TTL_SEC) -> None:
        self._ttl = ttl_seconds
        self._lock = threading.RLock()
        self._key: tuple[str, str, str] | None = None
        self._result: RepoInspectResult | None = None
        self._fetched_at: float = 0.0
        self._error: str | None = None

    def invalidate(self) -> None:
        with self._lock:
            self._result = None
            self._fetched_at = 0.0
            self._error = None

    async def get(
        self,
        *,
        force_refresh: bool = False,
        session: aiohttp.ClientSession | None = None,
    ) -> tuple[RepoInspectResult | None, str | None]:
        info = safe_comfyui.get_primary_repo_info()
        if not info["configured"]:
            return None, None

        cache_key = (info["repo"], info["provider"], info["revision"])
        now = time.monotonic()
        with self._lock:
            if (
                not force_refresh
                and self._key == cache_key
                and self._result is not None
                and (now - self._fetched_at) < self._ttl
            ):
                return self._result, None

        try:
            res = await inspect_repository(
                info["repo"],
                provider=info["provider"],
                mode="scy_models",
                revision=info["revision"] or None,
                endpoint=info["hf_endpoint"] or None,
                session=session,
            )
            with self._lock:
                self._key = cache_key
                self._result = res
                self._fetched_at = time.monotonic()
                self._error = None
            return res, None
        except Exception as exc:
            err_msg = str(exc)
            logger.warning("Primary remote repository inspection failed: %s", err_msg)
            with self._lock:
                self._key = cache_key
                self._error = err_msg
            return None, err_msg


async def get_local_and_primary_models(
    *,
    refresh_primary: bool = False,
    primary_cache: PrimaryRepoCache | None = None,
    session: aiohttp.ClientSession | None = None,
) -> dict[str, Any]:
    """Return local disk models merged with primary remote repository scy_models/ (3-way sync status)."""
    categories_meta = list_available_categories()
    local_by_cat = await asyncio.to_thread(scan_local_models)

    cache = primary_cache or _primary_repo_cache
    primary_info = safe_comfyui.get_primary_repo_info()
    primary_result: RepoInspectResult | None = None
    primary_error: str | None = None

    if primary_info["configured"]:
        primary_result, primary_error = await cache.get(force_refresh=refresh_primary, session=session)

    # Index remote files by (category, relative_subpath)
    remote_map: dict[tuple[str, str], RepoFile] = {}
    if primary_result is not None:
        for rf in primary_result.files:
            cat = rf.category or rf.recommended_category
            sub = (rf.relative_subpath or rf.name).replace("\\", "/").lstrip("/")
            remote_map[(cat, sub)] = rf

    merged_categories: list[dict[str, Any]] = []
    counts = {"total": 0, "local": 0, "synced": 0, "local_only": 0, "remote_only": 0}
    has_primary_index = primary_result is not None

    for cat_info in categories_meta:
        cat = cat_info["name"]
        local_items = list(local_by_cat.get(cat, []))
        seen_keys: set[tuple[str, str]] = set()
        merged_items: list[dict[str, Any]] = []

        for item in local_items:
            key = (cat, item["relative_path"])
            seen_keys.add(key)
            if has_primary_index:
                if key in remote_map:
                    item["sync_status"] = "synced"
                    item["remote_path"] = remote_map[key].path
                    counts["synced"] += 1
                else:
                    item["sync_status"] = "local_only"
                    item["remote_path"] = f"scy_models/{cat}/{item['relative_path']}"
                    counts["local_only"] += 1
            else:
                item["sync_status"] = "local"
                counts["local"] += 1
            merged_items.append(item)

        if has_primary_index:
            for (rcat, rsub), rf in remote_map.items():
                if rcat != cat or (rcat, rsub) in seen_keys:
                    continue
                merged_items.append({
                    "category": cat,
                    "name": rf.name,
                    "relative_path": rsub,
                    "full_path": None,
                    "path_index": -1,
                    "size": rf.size,
                    "mtime": None,
                    "ext": rf.ext,
                    "is_encrypted": rf.is_encrypted,
                    "sync_status": "remote_only",
                    "download_url": rf.download_url,
                    "provider": rf.provider,
                    "remote_path": rf.path,
                    "repo_id": primary_result.repo_id,
                    "revision": primary_result.revision,
                    "endpoint": primary_result.endpoint,
                })
                counts["remote_only"] += 1

        merged_items.sort(key=lambda x: x["relative_path"].lower())
        counts["total"] += len(merged_items)
        merged_categories.append({
            "name": cat,
            "folders": cat_info["folders"],
            "count": len(merged_items),
            "models": merged_items,
        })

    cfg = safe_comfyui.get_config()
    return {
        "categories": merged_categories,
        "available_categories": [c["name"] for c in categories_meta],
        "counts": counts,
        "primary_repo": {
            "configured": primary_info["configured"],
            "repo": primary_info["repo"],
            "provider": primary_result.provider if primary_result else primary_info["provider"],
            "revision": primary_result.revision if primary_result else primary_info["revision"],
            "synced": has_primary_index,
            "error": primary_error,
        },
        "configured_tokens": safe_comfyui.get_configured_token_flags(),
        "concurrency": {
            "max_downloads": cfg.download_concurrency,
            "chunks_per_file": cfg.download_chunks,
        },
    }


class ModelTransferManager:
    """Manages concurrent multi-file downloads (with single-file Range chunking) and uploads."""

    def __init__(
        self,
        *,
        chunk_threshold_bytes: int = DEFAULT_CHUNK_THRESHOLD_BYTES,
        primary_cache: PrimaryRepoCache | None = None,
    ) -> None:
        self._chunk_threshold_bytes = chunk_threshold_bytes
        self._primary_cache = primary_cache
        self._tasks: dict[str, TransferTask] = {}
        self._async_handles: dict[str, asyncio.Task[Any]] = {}
        self._active_targets: dict[str, str] = {}  # normalized target key -> task_id
        self._download_sem: asyncio.Semaphore | None = None
        self._download_sem_limit: int = 0
        self._upload_sem: asyncio.Semaphore | None = None
        self._lock = threading.RLock()

    def _get_download_sem(self) -> asyncio.Semaphore:
        limit = max(1, int(safe_comfyui.get_config().download_concurrency))
        if self._download_sem is None or self._download_sem_limit != limit:
            self._download_sem = asyncio.Semaphore(limit)
            self._download_sem_limit = limit
        return self._download_sem

    def _get_upload_sem(self) -> asyncio.Semaphore:
        if self._upload_sem is None:
            self._upload_sem = asyncio.Semaphore(2)
        return self._upload_sem

    def list_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            items = sorted(self._tasks.values(), key=lambda t: t.created_at, reverse=True)
            return [t.to_dict() for t in items[:100]]

    def get_task(self, task_id: str) -> TransferTask | None:
        with self._lock:
            return self._tasks.get(task_id)

    def _notify(self, task: TransferTask) -> None:
        task.updated_at = time.time()
        _emit_ws_event("safe_comfyui.transfer_progress", task.to_dict())

    async def start_download(
        self,
        *,
        provider: str,
        download_url: str,
        target_category: str,
        relative_subpath: str,
        token: str | None = None,
        expected_size: int | None = None,
        session: aiohttp.ClientSession | None = None,
    ) -> TransferTask:
        canonical_cat, clean_rel, dest_path = resolve_download_target(target_category, relative_subpath)
        target_key = f"dl:{os.path.normcase(dest_path)}"

        with self._lock:
            existing_id = self._active_targets.get(target_key)
            if existing_id and existing_id in self._tasks:
                existing = self._tasks[existing_id]
                if existing.status in ("queued", "downloading"):
                    return existing

            task_id = uuid.uuid4().hex[:12]
            task = TransferTask(
                task_id=task_id,
                direction="download",
                status="queued",
                provider=provider,
                name=os.path.basename(dest_path),
                category=canonical_cat,
                relative_path=clean_rel,
                target_path=dest_path,
                total_bytes=expected_size,
            )
            self._tasks[task_id] = task
            self._active_targets[target_key] = task_id

        eff_token = resolve_effective_token(provider, token)
        handle = asyncio.create_task(
            self._run_download_task(task, target_key, download_url, eff_token, session)
        )
        with self._lock:
            self._async_handles[task_id] = handle
        self._notify(task)
        return task

    async def start_upload(
        self,
        *,
        category: str,
        relative_path: str,
        upload_mode: str = "raw",
        commit_message: str | None = None,
    ) -> TransferTask:
        primary_info = safe_comfyui.get_primary_repo_info()
        if not primary_info["configured"]:
            raise RuntimeError("未通过启动参数 --safe-primary-repo 配置主远程仓库。")

        mode = (upload_mode or "raw").strip().lower()
        if mode not in ("raw", "encrypt_senc"):
            raise ValueError(f"不支持的上传模式: {upload_mode}")

        canonical_cat, clean_rel, src_path = resolve_local_model_path(category, relative_path)
        target_key = f"ul:{canonical_cat}/{clean_rel}:{mode}"

        with self._lock:
            existing_id = self._active_targets.get(target_key)
            if existing_id and existing_id in self._tasks:
                existing = self._tasks[existing_id]
                if existing.status in ("queued", "encrypting", "uploading"):
                    return existing

            task_id = uuid.uuid4().hex[:12]
            src_size = os.path.getsize(src_path)
            task = TransferTask(
                task_id=task_id,
                direction="upload",
                status="queued",
                provider=primary_info["provider"],
                name=os.path.basename(src_path),
                category=canonical_cat,
                relative_path=clean_rel,
                target_path=src_path,
                total_bytes=src_size,
                upload_mode=mode,
            )
            self._tasks[task_id] = task
            self._active_targets[target_key] = task_id

        handle = asyncio.create_task(
            self._run_upload_task(task, target_key, primary_info, mode, commit_message)
        )
        with self._lock:
            self._async_handles[task_id] = handle
        self._notify(task)
        return task

    async def cancel_task(self, task_id: str) -> TransferTask | None:
        with self._lock:
            task = self._tasks.get(task_id)
            handle = self._async_handles.get(task_id)
        if task is None:
            return None
        if handle is not None and not handle.done():
            handle.cancel()
            try:
                await handle
            except (asyncio.CancelledError, Exception):
                pass
        return task

    async def wait_for_task(self, task_id: str) -> TransferTask | None:
        with self._lock:
            handle = self._async_handles.get(task_id)
        if handle is not None:
            try:
                await handle
            except (asyncio.CancelledError, Exception):
                pass
        return self.get_task(task_id)

    async def _run_download_task(
        self,
        task: TransferTask,
        target_key: str,
        download_url: str,
        token: str | None,
        external_session: aiohttp.ClientSession | None,
    ) -> None:
        part_path = task.target_path + ".scydownload.part"
        sem = self._get_download_sem()
        owns_session = external_session is None
        session: aiohttp.ClientSession | None = external_session

        try:
            async with sem:
                task.status = "downloading"
                self._notify(task)
                os.makedirs(os.path.dirname(task.target_path), exist_ok=True)

                # Special branch: Generic Git single-file checkout
                if download_url.startswith("git+file://"):
                    await self._download_from_git_marker(task, download_url, part_path, token)
                else:
                    if session is None:
                        connector = aiohttp.TCPConnector(limit=32)
                        session = aiohttp.ClientSession(
                            timeout=aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=120),
                            connector=connector,
                        )
                    await self._download_http_parallel(task, download_url, part_path, token, session)

                os.replace(part_path, task.target_path)
                final_size = os.path.getsize(task.target_path)
                task.total_bytes = final_size
                task.transferred_bytes = final_size
                task.speed_bps = 0.0
                task.status = "completed"
                invalidate_comfyui_model_caches()
                self._notify(task)
        except asyncio.CancelledError:
            task.status = "cancelled"
            task.error = "已取消下载"
            task.speed_bps = 0.0
            self._cleanup_part(part_path)
            self._notify(task)
            raise
        except Exception as exc:
            task.status = "failed"
            task.error = str(exc)
            task.speed_bps = 0.0
            self._cleanup_part(part_path)
            self._notify(task)
            logger.error("Model download failed (%s): %s", task.name, exc)
        finally:
            if owns_session and session is not None:
                await session.close()
            with self._lock:
                self._active_targets.pop(target_key, None)

    def _cleanup_part(self, part_path: str) -> None:
        try:
            if os.path.exists(part_path):
                os.remove(part_path)
        except OSError:
            pass

    async def _download_from_git_marker(
        self,
        task: TransferTask,
        marker_url: str,
        part_path: str,
        token: str | None,
    ) -> None:
        # Format: git+file://<repo_url>#<rev>::<remote_path>
        body = marker_url[len("git+file://"):]
        repo_part, rest = body.split("#", 1)
        rev_part, path_part = rest.split("::", 1)
        repo_url = unquote(repo_part)
        rev = unquote(rev_part)
        remote_path = unquote(path_part)
        size = await extract_single_file_from_git(repo_url, rev, remote_path, part_path, token=token)
        task.total_bytes = size
        task.transferred_bytes = size

    async def _resolve_redirects_and_probe(
        self,
        session: aiohttp.ClientSession,
        url: str,
        provider: str,
        token: str | None,
    ) -> tuple[str, dict[str, str], int | None, bool]:
        """Follow redirects manually, stripping Authorization on cross-host redirects (critical for Civitai R2/S3).

        Returns (final_url, final_headers, content_length, supports_range).
        """
        origin_host = (urlparse(url).netloc or "").lower()
        current_url = url
        headers = build_auth_headers(provider, token)

        for _ in range(10):
            cur_host = (urlparse(current_url).netloc or "").lower()
            req_headers = dict(headers)
            if cur_host != origin_host:
                req_headers.pop("Authorization", None)

            async with session.head(current_url, headers=req_headers, allow_redirects=False) as resp:
                if resp.status in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("Location")
                    if not loc:
                        break
                    current_url = urljoin(current_url, loc)
                    continue
                if resp.status == 200:
                    cl_hdr = resp.headers.get("Content-Length")
                    total = int(cl_hdr) if (cl_hdr and cl_hdr.isdigit()) else None
                    accept_ranges = (resp.headers.get("Accept-Ranges") or "").lower()
                    supports_range = "bytes" in accept_ranges
                    return current_url, req_headers, total, supports_range
                # Some servers reject HEAD (405/403) -> fall through to GET Range probe
                break

        # Fallback probe using GET Range: bytes=0-0 (also handles redirects cleanly)
        current_url = url
        for _ in range(10):
            cur_host = (urlparse(current_url).netloc or "").lower()
            req_headers = dict(headers)
            if cur_host != origin_host:
                req_headers.pop("Authorization", None)
            probe_headers = {**req_headers, "Range": "bytes=0-0"}

            async with session.get(current_url, headers=probe_headers, allow_redirects=False) as resp:
                if resp.status in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("Location")
                    if not loc:
                        break
                    current_url = urljoin(current_url, loc)
                    continue
                if resp.status == 206:
                    cr = resp.headers.get("Content-Range") or ""
                    total: int | None = None
                    if "/" in cr:
                        total_str = cr.rsplit("/", 1)[-1].strip()
                        if total_str.isdigit():
                            total = int(total_str)
                    return current_url, req_headers, total, True
                if resp.status == 200:
                    cl_hdr = resp.headers.get("Content-Length")
                    total = int(cl_hdr) if (cl_hdr and cl_hdr.isdigit()) else None
                    accept_ranges = (resp.headers.get("Accept-Ranges") or "").lower()
                    return current_url, req_headers, total, ("bytes" in accept_ranges)
                if resp.status in (401, 403):
                    raise RuntimeError(f"下载鉴权失败 (HTTP {resp.status})，请检查对应平台的 Access Token。")
                if resp.status >= 400:
                    raise RuntimeError(f"远程服务器拒绝下载请求 (HTTP {resp.status})。")
                break

        cur_host = (urlparse(current_url).netloc or "").lower()
        final_headers = dict(headers)
        if cur_host != origin_host:
            final_headers.pop("Authorization", None)
        return current_url, final_headers, None, False

    async def _download_http_parallel(
        self,
        task: TransferTask,
        download_url: str,
        part_path: str,
        token: str | None,
        session: aiohttp.ClientSession,
    ) -> None:
        final_url, req_headers, total_bytes, supports_range = await self._resolve_redirects_and_probe(
            session, download_url, task.provider, token
        )
        if total_bytes is not None:
            task.total_bytes = total_bytes

        max_chunks = max(1, int(safe_comfyui.get_config().download_chunks))
        use_chunked = (
            supports_range
            and total_bytes is not None
            and total_bytes >= self._chunk_threshold_bytes
            and max_chunks > 1
        )

        if not use_chunked:
            task.chunks = 1
            await self._download_single_stream(task, final_url, req_headers, part_path, session)
            return

        assert total_bytes is not None
        chunk_count = min(max_chunks, max(2, total_bytes // (1024 * 1024)))
        if total_bytes < chunk_count:
            chunk_count = 1
        task.chunks = chunk_count
        self._notify(task)

        # Pre-allocate target .part file
        with open(part_path, "wb") as fh:
            fh.truncate(total_bytes)

        chunk_size = total_bytes // chunk_count
        ranges: list[tuple[int, int]] = []
        for idx in range(chunk_count):
            start = idx * chunk_size
            end = (total_bytes - 1) if idx == chunk_count - 1 else (start + chunk_size - 1)
            ranges.append((start, end))

        progress_lock = threading.Lock()
        chunk_bytes = [0] * chunk_count
        last_notify = time.monotonic()
        start_time = last_notify

        def _update_progress(idx: int, written: int) -> None:
            nonlocal last_notify
            with progress_lock:
                chunk_bytes[idx] = written
                total_done = sum(chunk_bytes)
                now = time.monotonic()
                task.transferred_bytes = total_done
                elapsed = max(0.05, now - start_time)
                task.speed_bps = total_done / elapsed
                if now - last_notify >= 0.25:
                    last_notify = now
                    self._notify(task)

        class _RangeNotHonoredError(Exception):
            pass

        async def _fetch_chunk(idx: int, start: int, end: int) -> None:
            expected_len = end - start + 1
            last_err: Exception | None = None
            for attempt in range(3):
                written = 0
                try:
                    c_headers = {**req_headers, "Range": f"bytes={start}-{end}"}
                    async with session.get(final_url, headers=c_headers, allow_redirects=True) as resp:
                        if resp.status == 200:
                            # Server advertised Accept-Ranges on HEAD but ignored Range on GET
                            raise _RangeNotHonoredError()
                        if resp.status != 206:
                            raise RuntimeError(f"分片 {idx} 下载失败 (HTTP {resp.status})")
                        with open(part_path, "r+b") as fh:
                            fh.seek(start)
                            async for data in resp.content.iter_chunked(DEFAULT_STREAM_BUFFER_BYTES):
                                if not data:
                                    continue
                                fh.write(data)
                                written += len(data)
                                _update_progress(idx, written)
                    if written != expected_len:
                        raise RuntimeError(f"分片 {idx} 字节数不完整 ({written}/{expected_len})")
                    return
                except (asyncio.CancelledError, _RangeNotHonoredError):
                    raise
                except Exception as exc:
                    last_err = exc
                    _update_progress(idx, 0)
                    if attempt < 2:
                        await asyncio.sleep(0.5 * (attempt + 1))
            raise RuntimeError(f"分片 {idx} 重试后仍失败: {last_err}")

        workers = [asyncio.create_task(_fetch_chunk(i, s, e)) for i, (s, e) in enumerate(ranges)]
        try:
            await asyncio.gather(*workers)
        except _RangeNotHonoredError:
            for w in workers:
                if not w.done():
                    w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            task.chunks = 1
            task.transferred_bytes = 0
            await self._download_single_stream(task, final_url, req_headers, part_path, session)
            return
        except BaseException:
            for w in workers:
                if not w.done():
                    w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            raise

    async def _download_single_stream(
        self,
        task: TransferTask,
        url: str,
        req_headers: dict[str, str],
        part_path: str,
        session: aiohttp.ClientSession,
    ) -> None:
        start_time = time.monotonic()
        last_notify = start_time
        written = 0

        async with session.get(url, headers=req_headers, allow_redirects=True) as resp:
            if resp.status in (401, 403):
                raise RuntimeError(f"下载鉴权失败 (HTTP {resp.status})，请检查 Access Token。")
            if resp.status >= 400:
                raise RuntimeError(f"下载失败 (HTTP {resp.status})")
            if task.total_bytes is None:
                cl = resp.headers.get("Content-Length")
                if cl and cl.isdigit():
                    task.total_bytes = int(cl)
            with open(part_path, "wb") as fh:
                async for data in resp.content.iter_chunked(DEFAULT_STREAM_BUFFER_BYTES):
                    if not data:
                        continue
                    fh.write(data)
                    written += len(data)
                    now = time.monotonic()
                    task.transferred_bytes = written
                    task.speed_bps = written / max(0.05, now - start_time)
                    if now - last_notify >= 0.25:
                        last_notify = now
                        self._notify(task)

    async def _run_upload_task(
        self,
        task: TransferTask,
        target_key: str,
        primary_info: dict[str, Any],
        upload_mode: str,
        commit_message: str | None,
    ) -> None:
        sem = self._get_upload_sem()
        temp_senc_path: str | None = None

        try:
            async with sem:
                file_to_upload = task.target_path
                upload_rel_path = task.relative_path

                if upload_mode == "encrypt_senc" and not task.target_path.lower().endswith(".senc"):
                    task.status = "encrypting"
                    self._notify(task)
                    from safe_comfyui import senc_weights

                    stem, _ = os.path.splitext(task.relative_path)
                    upload_rel_path = f"{stem}.senc"
                    fd, temp_senc_path = tempfile.mkstemp(prefix="scy_upload_", suffix=".senc")
                    os.close(fd)
                    await asyncio.to_thread(
                        senc_weights.encrypt_weights_file,
                        task.target_path,
                        temp_senc_path,
                    )
                    file_to_upload = temp_senc_path
                    task.total_bytes = os.path.getsize(temp_senc_path)

                task.status = "uploading"
                task.remote_path = f"scy_models/{task.category}/{upload_rel_path}"
                self._notify(task)

                result = await upload_file_to_repo(
                    file_to_upload,
                    repo_input=primary_info["repo"],
                    provider=primary_info["provider"],
                    revision=primary_info["revision"] or None,
                    endpoint=primary_info["hf_endpoint"] or None,
                    category=task.category,
                    relative_subpath=upload_rel_path,
                    commit_message=commit_message,
                )
                task.remote_path = result.get("remote_path") or task.remote_path
                task.transferred_bytes = task.total_bytes or os.path.getsize(file_to_upload)
                task.status = "completed"
                cache = self._primary_cache or _primary_repo_cache
                cache.invalidate()
                self._notify(task)
        except asyncio.CancelledError:
            task.status = "cancelled"
            task.error = "已取消上传"
            self._notify(task)
            raise
        except Exception as exc:
            task.status = "failed"
            task.error = str(exc)
            self._notify(task)
            logger.error("Model upload failed (%s): %s", task.name, exc)
        finally:
            if temp_senc_path:
                try:
                    if os.path.exists(temp_senc_path):
                        os.remove(temp_senc_path)
                except OSError:
                    pass
            with self._lock:
                self._active_targets.pop(target_key, None)


_primary_repo_cache = PrimaryRepoCache()
transfer_manager = ModelTransferManager(primary_cache=_primary_repo_cache)


def get_primary_repo_cache() -> PrimaryRepoCache:
    return _primary_repo_cache
