"""Local model scanner, primary remote repo 3-way diff, and parallel download/upload manager."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
import errno
import logging
import os
import posixpath
import re
import tempfile
import threading
import time
import uuid
from typing import Any, Callable
from urllib.parse import parse_qsl, unquote, urlencode, urljoin, urlparse, urlunparse

import aiohttp

import folder_paths
import safe_comfyui
from safe_comfyui.repo_providers import (
    _CATEGORY_ALIASES,
    ALL_MODEL_EXTENSIONS,
    RepoFile,
    RepoInspectResult,
    build_auth_headers,
    extract_single_file_from_git,
    inspect_repository,
    move_file_in_repo,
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

_WINDOWS_INVALID_CHARS_RE = re.compile(r'[<>:"|?*\x00-\x1f]')
_WINDOWS_RESERVED_DEVICE_NAMES = frozenset({
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})
_SENSITIVE_QUERY_KEYS = frozenset({
    "token",
    "access_token",
    "api_key",
    "apikey",
    "key",
    "sig",
    "signature",
    "x-amz-signature",
    "x-amz-credential",
    "x-amz-security-token",
})
_ACTIVE_TASK_STATUSES = frozenset({
    "queued",
    "encrypting",
    "downloading",
    "uploading",
    "moving_remote",
    "moving_local",
})

_CATEGORY_DISPLAY_HINTS: dict[str, str] = {
    "checkpoints": "主模型 / checkpoint",
    "loras": "LoRA 微调 / lora",
    "controlnet": "控制网 / controlnet",
    "vae": "变分自编码器 / vae",
    "diffusion_models": "扩散模型 / unet",
    "text_encoders": "文本编码器 / clip",
    "clip_vision": "视觉编码器 / clip_vision",
    "upscale_models": "放大模型 / upscaler",
    "embeddings": "词嵌入 / textual_inversion",
    "style_models": "风格模型 / style_model",
    "latent_upscale_models": "潜空间放大 / latent_upscale",
    "hypernetworks": "超网络 / hypernetwork",
    "gligen": "GLIGEN / gligen",
    "photomaker": "PhotoMaker / photomaker",
    "model_patches": "模型补丁 / model_patch",
    "audio_encoders": "音频编码器 / audio_encoder",
    "vae_approx": "快速预览 VAE / vae_approx",
    "LLM": "大语言模型 / llm",
}


class TransferConflictError(RuntimeError):
    """Raised when an active transfer conflicts with a requested download, upload, or move."""


class PrimaryRepoUnavailableError(RuntimeError):
    """Raised when primary remote repo is configured but its index is unavailable (fail-closed)."""


def _is_controlled_path(path: str) -> bool:
    for getter_name in ("get_output_directory", "get_temp_directory", "get_user_directory"):
        getter = getattr(folder_paths, getter_name, None)
        if callable(getter):
            ctrl_dir = getter()
            if ctrl_dir and folder_paths.is_within_directory(ctrl_dir, path):
                return True
    return False


def get_safe_category_folders(canonical: str) -> list[str]:
    """Return disk directories for canonical category excluding output/temp/user controlled paths."""
    if canonical in folder_paths.folder_names_and_paths:
        raw_dirs = list(folder_paths.get_folder_paths(canonical))
    else:
        raw_dirs = []
    safe_dirs = [d for d in raw_dirs if d and not _is_controlled_path(d)]
    if not safe_dirs:
        safe_dirs = [os.path.join(folder_paths.models_dir, canonical)]
    return safe_dirs


def _aliases_for_category(canonical: str) -> list[str]:
    aliases = sorted({
        alias for alias, target in _CATEGORY_ALIASES.items()
        if target == canonical and alias != canonical
    })
    return aliases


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
        dirs = get_safe_category_folders(cat)
        preferred_idx = 0
        for idx, d in enumerate(dirs):
            if os.path.basename(os.path.normpath(d)).lower() == cat.lower():
                preferred_idx = idx
                break
        preferred_dir = dirs[preferred_idx]
        aliases = _aliases_for_category(cat)
        hint = _CATEGORY_DISPLAY_HINTS.get(cat) or (f"{cat} ({', '.join(aliases)})" if aliases else cat)
        result.append({
            "name": cat,
            "folders": dirs,
            "default_folder": preferred_dir,
            "default_path_index": preferred_idx,
            "aliases": aliases,
            "display_hint": hint,
        })
    return result


def scan_local_models() -> dict[str, list[dict[str, Any]]]:
    """Scan all configured ComfyUI model directories for weight files (including .senc and .gguf)."""
    categories = list_available_categories()
    by_category: dict[str, list[dict[str, Any]]] = {}

    for cat_info in categories:
        cat = cat_info["name"]
        seen_keys: set[tuple[str, int, str]] = set()
        items: list[dict[str, Any]] = []
        for path_index, root_dir in enumerate(cat_info["folders"]):
            if not root_dir or not os.path.isdir(root_dir):
                continue
            folder_label = os.path.basename(os.path.normpath(root_dir)) or cat
            for dirpath, subdirs, filenames in os.walk(root_dir, followlinks=True):
                subdirs[:] = [d for d in subdirs if not d.startswith(".") and d != ".git"]
                for fname in filenames:
                    if (
                        fname.startswith(".")
                        or fname.endswith(".scydownload.part")
                        or fname.endswith(".scymove.part")
                    ):
                        continue
                    ext = os.path.splitext(fname)[1].lower()
                    if ext not in ALL_MODEL_EXTENSIONS:
                        continue
                    full_path = os.path.join(dirpath, fname)
                    rel_path = os.path.relpath(full_path, root_dir).replace("\\", "/")
                    dedup_key = (cat, path_index, os.path.normcase(rel_path))
                    if dedup_key in seen_keys:
                        continue
                    seen_keys.add(dedup_key)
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
                        "base_dir": root_dir,
                        "folder_label": folder_label,
                        "size": size,
                        "mtime": mtime,
                        "ext": ext,
                        "is_encrypted": (ext == ".senc"),
                        "sync_status": "local",
                        "sync_status_detail": "local",
                        "download_url": None,
                        "provider": None,
                    })
        items.sort(key=lambda x: (x["relative_path"].lower(), x["path_index"]))
        by_category[cat] = items

    return by_category


def _sanitize_relative_subpath(raw_subpath: str) -> str:
    if raw_subpath is None:
        raise ValueError("目标文件名不能为空")
    raw = str(raw_subpath).replace("\\", "/")
    if not raw.strip():
        raise ValueError("目标文件名不能为空")
    stripped_outer = raw.strip("/")
    if not stripped_outer:
        raise ValueError("目标文件名不能为空")
    parts = stripped_outer.split("/")
    for part in parts:
        if not part or part in (".", ".."):
            raise ValueError(f"非法的目标路径片段: {part}")
        if _WINDOWS_INVALID_CHARS_RE.search(part):
            raise ValueError(f"目标路径包含非法字符: {part}")
        if part.endswith(" ") or part.endswith("."):
            raise ValueError(f"目标路径片段不能以空格或点结尾: {part}")
        stem = part.split(".", 1)[0].upper()
        if part.upper() in _WINDOWS_RESERVED_DEVICE_NAMES or stem in _WINDOWS_RESERVED_DEVICE_NAMES:
            raise ValueError(f"目标路径包含 Windows 保留设备名: {part}")
    return "/".join(parts)


def resolve_download_target(
    category: str,
    relative_subpath: str,
    path_index: int | None = None,
) -> tuple[str, str, str]:
    """Validate category & relative_subpath and return (canonical_category, clean_rel, abs_dest_path)."""
    canonical = normalize_category(category)
    categories = list_available_categories()
    cat_map = {c["name"]: c for c in categories}
    if canonical not in cat_map:
        raise ValueError(f"不支持的模型分类目录: {category}")

    clean_rel = _sanitize_relative_subpath(relative_subpath)
    cat_info = cat_map[canonical]
    folders = cat_info["folders"]
    if path_index is not None:
        if isinstance(path_index, bool) or not isinstance(path_index, int) or path_index < 0 or path_index >= len(folders):
            raise ValueError(f"无效的目录索引 path_index={path_index}")
        base_dir = folders[path_index]
    else:
        base_dir = cat_info["default_folder"]

    base_dir = os.path.abspath(base_dir)
    if _is_controlled_path(base_dir):
        raise ValueError("拒绝写入受控目录 (output/temp/user)")
    dest_path = os.path.abspath(os.path.join(base_dir, *clean_rel.split("/")))

    if not folder_paths.is_within_directory(base_dir, dest_path) or _is_controlled_path(dest_path):
        raise ValueError("检测到非法路径穿越，已拒绝写入目标路径")
    return canonical, clean_rel, dest_path


def _resolve_local_model_with_base(
    category: str,
    relative_path: str,
    path_index: int | None = None,
) -> tuple[str, str, str, str]:
    canonical = normalize_category(category)
    valid_names = {c["name"] for c in list_available_categories()}
    if canonical not in valid_names:
        raise ValueError(f"不支持的模型分类目录: {category}")

    clean_rel = _sanitize_relative_subpath(relative_path)
    folders = get_safe_category_folders(canonical)
    if path_index is not None:
        if isinstance(path_index, bool) or not isinstance(path_index, int) or path_index < 0 or path_index >= len(folders):
            raise ValueError(f"无效的目录索引 path_index={path_index}")
        search_dirs = [folders[path_index]]
    else:
        search_dirs = folders

    for root_dir in search_dirs:
        base_dir = os.path.abspath(root_dir)
        if _is_controlled_path(base_dir):
            continue
        candidate = os.path.abspath(os.path.join(base_dir, *clean_rel.split("/")))
        if (
            folder_paths.is_within_directory(base_dir, candidate)
            and not _is_controlled_path(candidate)
            and os.path.isfile(candidate)
        ):
            return canonical, clean_rel, candidate, base_dir

    raise FileNotFoundError(f"本地未找到模型文件: {canonical}/{clean_rel}")


def resolve_local_model_path(
    category: str,
    relative_path: str,
    path_index: int | None = None,
) -> tuple[str, str, str]:
    """Locate an existing local model file safely within configured ComfyUI model directories."""
    canonical, clean_rel, candidate, _ = _resolve_local_model_with_base(
        category, relative_path, path_index=path_index
    )
    return canonical, clean_rel, candidate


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
    direction: str  # "download" | "upload" | "move"
    status: str  # queued | encrypting | downloading | uploading | moving_remote | moving_local | completed | failed | cancelled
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
    source_url: str | None = None
    display_path: str | None = None
    dst_category: str | None = None
    dst_relative_path: str | None = None
    src_path_index: int | None = None
    dst_path_index: int | None = None
    partial: bool = False
    local_moved: bool | None = None
    remote_moved: bool | None = None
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
        self._key: tuple[str, str, str, str] | None = None
        self._result: RepoInspectResult | None = None
        self._fetched_at: float = 0.0
        self._error: str | None = None
        self._epoch: int = 0

    def invalidate(self) -> None:
        with self._lock:
            self._epoch += 1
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

        cache_key = (info["repo"], info["provider"], info["revision"], info["hf_endpoint"])
        last_res: RepoInspectResult | None = None

        for attempt in range(3):
            now = time.monotonic()
            with self._lock:
                if (
                    not force_refresh
                    and attempt == 0
                    and self._key == cache_key
                    and self._result is not None
                    and (now - self._fetched_at) < self._ttl
                ):
                    return self._result, None
                req_epoch = self._epoch

            try:
                res = await inspect_repository(
                    info["repo"],
                    provider=info["provider"],
                    mode="scy_models",
                    revision=info["revision"] or None,
                    endpoint=info["hf_endpoint"] or None,
                    session=session,
                )
            except Exception as exc:
                err_msg = str(exc)
                logger.warning("Primary remote repository inspection failed: %s", err_msg)
                with self._lock:
                    if req_epoch == self._epoch:
                        self._key = cache_key
                        self._result = None
                        self._fetched_at = 0.0
                        self._error = err_msg
                        return None, err_msg
                if attempt < 2:
                    continue
                return None, err_msg

            last_res = res
            with self._lock:
                if req_epoch == self._epoch:
                    self._key = cache_key
                    self._result = res
                    self._fetched_at = time.monotonic()
                    self._error = None
                    return res, None
            force_refresh = True

        return last_res, None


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

    # Index remote files by (category, relative_subpath) and normcase fallback
    remote_map: dict[tuple[str, str], tuple[str, RepoFile]] = {}
    remote_norm_map: dict[tuple[str, str], tuple[str, RepoFile]] = {}
    if primary_result is not None:
        for rf in primary_result.files:
            cat = rf.category or rf.recommended_category
            sub = (rf.relative_subpath or rf.name).replace("\\", "/").lstrip("/")
            remote_map[(cat, sub)] = (sub, rf)
            remote_norm_map.setdefault((cat, os.path.normcase(sub)), (sub, rf))

    def _lookup_remote(cat_name: str, sub_path: str) -> tuple[str, RepoFile] | None:
        hit = remote_map.get((cat_name, sub_path))
        if hit is not None:
            return hit
        return remote_norm_map.get((cat_name, os.path.normcase(sub_path)))

    merged_categories: list[dict[str, Any]] = []
    counts = {"total": 0, "local": 0, "synced": 0, "local_only": 0, "remote_only": 0}
    has_primary_index = primary_result is not None

    for cat_info in categories_meta:
        cat = cat_info["name"]
        local_items = list(local_by_cat.get(cat, []))
        local_rel_norm_set = {os.path.normcase(item["relative_path"]) for item in local_items}
        matched_remote_keys: set[tuple[str, str]] = set()
        merged_items: list[dict[str, Any]] = []

        for item in local_items:
            rel_path = item["relative_path"]
            if has_primary_index:
                matched = _lookup_remote(cat, rel_path)
                if matched is not None:
                    rf_sub, rf = matched
                    item["sync_status"] = "synced"
                    item["sync_status_detail"] = "synced_exact"
                    item["remote_path"] = rf.path
                    item["remote_relative_path"] = rf_sub
                    matched_remote_keys.add((cat, rf_sub))
                    matched_remote_keys.add((cat, os.path.normcase(rf_sub)))
                    counts["synced"] += 1
                else:
                    enc_matched: tuple[str, RepoFile] | None = None
                    if not item["is_encrypted"]:
                        enc_rel = posixpath.splitext(rel_path)[0] + ".senc"
                        if os.path.normcase(enc_rel) not in local_rel_norm_set:
                            enc_matched = _lookup_remote(cat, enc_rel)
                    if enc_matched is not None:
                        rf_sub, rf = enc_matched
                        item["sync_status"] = "synced"
                        item["sync_status_detail"] = "synced_encrypted"
                        item["remote_path"] = rf.path
                        item["remote_relative_path"] = rf_sub
                        item["encrypted_remote_path"] = rf.path
                        matched_remote_keys.add((cat, rf_sub))
                        matched_remote_keys.add((cat, os.path.normcase(rf_sub)))
                        counts["synced"] += 1
                    else:
                        item["sync_status"] = "local_only"
                        item["sync_status_detail"] = "local_only"
                        item["remote_path"] = f"scy_models/{cat}/{rel_path}"
                        item["remote_relative_path"] = None
                        counts["local_only"] += 1
            else:
                item["sync_status"] = "local"
                item["sync_status_detail"] = "local"
            merged_items.append(item)

        if has_primary_index:
            for (rcat, rsub), (_sub, rf) in remote_map.items():
                if rcat != cat:
                    continue
                if (rcat, rsub) in matched_remote_keys or (rcat, os.path.normcase(rsub)) in matched_remote_keys:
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
                    "sync_status_detail": "remote_only",
                    "download_url": rf.download_url,
                    "provider": rf.provider,
                    "remote_path": rf.path,
                    "remote_relative_path": rsub,
                    "repo_id": primary_result.repo_id,
                    "revision": primary_result.revision,
                    "endpoint": primary_result.endpoint,
                })
                counts["remote_only"] += 1

        merged_items.sort(key=lambda x: (x["relative_path"].lower(), x["path_index"]))
        counts["total"] += len(merged_items)
        merged_categories.append({
            "name": cat,
            "folders": cat_info["folders"],
            "default_folder": cat_info["default_folder"],
            "default_path_index": cat_info["default_path_index"],
            "aliases": cat_info["aliases"],
            "display_hint": cat_info["display_hint"],
            "count": len(merged_items),
            "models": merged_items,
        })

    cfg = safe_comfyui.get_config()
    return {
        "categories": merged_categories,
        "available_categories": [c["name"] for c in categories_meta],
        "category_details": categories_meta,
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


def _strip_sensitive_query(url: str) -> str:
    try:
        parsed = urlparse(url)
        if not parsed.query:
            return url
        kept = [
            (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
            if k.lower() not in _SENSITIVE_QUERY_KEYS
        ]
        return urlunparse(parsed._replace(query=urlencode(kept)))
    except Exception:
        return url


def _is_same_local_file_case_rename(src_abs: str, dst_abs: str, clean_src_rel: str, clean_dst_rel: str) -> bool:
    return (
        os.path.normcase(os.path.realpath(src_abs)) == os.path.normcase(os.path.realpath(dst_abs))
        and clean_src_rel != clean_dst_rel
    )


def _is_identical_local_target(src_abs: str, dst_abs: str, clean_src_rel: str, clean_dst_rel: str) -> bool:
    src_real = os.path.realpath(src_abs)
    dst_real = os.path.realpath(dst_abs)
    if os.path.normcase(src_real) != os.path.normcase(dst_real):
        return False
    if clean_src_rel != clean_dst_rel or os.path.basename(src_abs) != os.path.basename(dst_abs):
        return False
    return src_real == dst_real or os.path.abspath(src_abs) == os.path.abspath(dst_abs)


def move_local_model(
    *,
    src_category: str,
    relative_path: str,
    dst_category: str,
    dst_relative_path: str | None = None,
    src_path_index: int | None = None,
    dst_path_index: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Move or rename a local model file safely across or within model directories."""
    target_rel = dst_relative_path if dst_relative_path else relative_path
    norm_src_cat, clean_src_rel, src_abs, src_base_dir = _resolve_local_model_with_base(
        src_category, relative_path, path_index=src_path_index
    )
    norm_dst_cat, clean_dst_rel, dst_abs = resolve_download_target(
        dst_category, target_rel, path_index=dst_path_index
    )

    if _is_controlled_path(src_abs) or _is_controlled_path(dst_abs):
        raise ValueError("禁止移动受控目录 (output/temp/user) 内的文件")

    if _is_identical_local_target(src_abs, dst_abs, clean_src_rel, clean_dst_rel):
        raise ValueError("源路径与目标路径完全相同，无需移动")

    is_case_rename = _is_same_local_file_case_rename(src_abs, dst_abs, clean_src_rel, clean_dst_rel)
    if os.path.exists(dst_abs) and not overwrite and not is_case_rename:
        raise FileExistsError(f"目标路径已存在: {norm_dst_cat}/{clean_dst_rel}")

    os.makedirs(os.path.dirname(dst_abs), exist_ok=True)
    try:
        os.replace(src_abs, dst_abs)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        part_path = dst_abs + ".scymove.part"
        expected_size = os.path.getsize(src_abs)
        copied = 0
        try:
            with open(src_abs, "rb") as src_fh, open(part_path, "wb") as dst_fh:
                while True:
                    buf = src_fh.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    dst_fh.write(buf)
                    copied += len(buf)
                dst_fh.flush()
            if copied != expected_size:
                raise OSError(f"跨卷移动复制字节数不一致: {copied} != {expected_size}")
            os.replace(part_path, dst_abs)
            os.remove(src_abs)
        except Exception:
            try:
                if os.path.exists(part_path):
                    os.remove(part_path)
            except OSError:
                pass
            raise

    # Clean up empty subdirectories under src_base_dir (never remove src_base_dir itself)
    src_base_real = os.path.realpath(src_base_dir)
    cur_dir = os.path.dirname(os.path.realpath(src_abs))
    while cur_dir and os.path.normcase(cur_dir) != os.path.normcase(src_base_real):
        if not folder_paths.is_within_directory(src_base_real, cur_dir):
            break
        try:
            os.rmdir(cur_dir)
        except OSError:
            break
        cur_dir = os.path.dirname(cur_dir)

    invalidate_comfyui_model_caches()
    return {
        "src_category": norm_src_cat,
        "src_relative_path": clean_src_rel,
        "dst_category": norm_dst_cat,
        "dst_relative_path": clean_dst_rel,
        "dst_path": dst_abs,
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

    def _release_lock_keys(self, lock_keys: list[str], owner_id: str) -> None:
        with self._lock:
            for k in lock_keys:
                if self._active_targets.get(k) == owner_id:
                    self._active_targets.pop(k, None)

    @staticmethod
    def _local_lock_key(abs_path: str) -> str:
        return f"local:{os.path.normcase(os.path.realpath(abs_path))}"

    @staticmethod
    def _remote_lock_key(canonical_cat: str, rel_subpath: str) -> str:
        return f"remote:{canonical_cat}/{os.path.normcase(rel_subpath)}"

    def _check_conflicts_locked(self, lock_keys: list[str]) -> list[tuple[str, TransferTask | None]]:
        hits: list[tuple[str, TransferTask | None]] = []
        seen: set[str] = set()
        for k in lock_keys:
            owner_id = self._active_targets.get(k)
            if not owner_id or owner_id in seen:
                continue
            seen.add(owner_id)
            task = self._tasks.get(owner_id)
            if task is None or task.status in _ACTIVE_TASK_STATUSES:
                hits.append((owner_id, task))
        return hits

    async def start_download(
        self,
        *,
        provider: str,
        download_url: str,
        target_category: str,
        relative_subpath: str,
        token: str | None = None,
        expected_size: int | None = None,
        overwrite: bool = True,
        path_index: int | None = None,
        session: aiohttp.ClientSession | None = None,
    ) -> TransferTask:
        canonical_cat, clean_rel, dest_path = resolve_download_target(
            target_category, relative_subpath, path_index=path_index
        )
        local_key = self._local_lock_key(dest_path)
        lock_keys = [local_key]

        with self._lock:
            conflicts = self._check_conflicts_locked(lock_keys)
            if conflicts:
                _owner_id, existing = conflicts[0]
                if existing is not None and existing.direction == "download":
                    return existing
                raise TransferConflictError("目标路径存在正在进行的传输或迁移任务，请稍后再试")

            if not overwrite and os.path.exists(dest_path):
                raise FileExistsError(f"本地目标文件已存在: {canonical_cat}/{clean_rel}")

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
                source_url=_strip_sensitive_query(download_url),
                display_path=f"{canonical_cat}/{clean_rel}",
                dst_path_index=path_index,
            )
            self._tasks[task_id] = task
            self._active_targets[local_key] = task_id

        eff_token = resolve_effective_token(provider, token)
        handle = asyncio.create_task(
            self._run_download_task(task, lock_keys, download_url, eff_token, session)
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
        path_index: int | None = None,
    ) -> TransferTask:
        primary_info = safe_comfyui.get_primary_repo_info()
        if not primary_info["configured"]:
            raise RuntimeError("未通过启动参数 --safe-primary-repo 配置主远程仓库。")

        mode = (upload_mode or "raw").strip().lower()
        if mode not in ("raw", "encrypt_senc"):
            raise ValueError(f"不支持的上传模式: {upload_mode}")

        canonical_cat, clean_rel, src_path = resolve_local_model_path(
            category, relative_path, path_index=path_index
        )
        local_key = self._local_lock_key(src_path)
        if mode == "encrypt_senc" and not src_path.lower().endswith(".senc"):
            remote_sub = f"{posixpath.splitext(clean_rel)[0]}.senc"
        else:
            remote_sub = clean_rel
        remote_key = self._remote_lock_key(canonical_cat, remote_sub)
        lock_keys = list(dict.fromkeys([local_key, remote_key]))

        with self._lock:
            conflicts = self._check_conflicts_locked(lock_keys)
            if conflicts:
                if len(conflicts) == 1:
                    existing_id, existing = conflicts[0]
                    if (
                        existing is not None
                        and existing.direction == "upload"
                        and existing.upload_mode == mode
                        and self._active_targets.get(local_key) == existing_id
                        and self._active_targets.get(remote_key) == existing_id
                    ):
                        return existing
                raise TransferConflictError("文件存在正在进行的传输或迁移任务，请稍后再试")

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
                display_path=f"{canonical_cat}/{clean_rel}",
                src_path_index=path_index,
            )
            self._tasks[task_id] = task
            for k in lock_keys:
                self._active_targets[k] = task_id

        handle = asyncio.create_task(
            self._run_upload_task(task, lock_keys, primary_info, mode, commit_message)
        )
        with self._lock:
            self._async_handles[task_id] = handle
        self._notify(task)
        return task

    async def start_move(
        self,
        *,
        scope: str,
        src_category: str,
        relative_path: str,
        dst_category: str,
        dst_relative_path: str | None = None,
        src_path_index: int | None = None,
        dst_path_index: int | None = None,
        remote_relative_path: str | None = None,
        dst_remote_relative_path: str | None = None,
        overwrite: bool = False,
        commit_message: str | None = None,
    ) -> dict[str, Any] | TransferTask:
        norm_scope = (scope or "").strip().lower()
        if norm_scope not in ("local", "remote", "both"):
            raise ValueError(f"不支持的目录移动作用域 scope: {scope}")

        valid_names = {c["name"] for c in list_available_categories()}
        norm_src_cat = normalize_category(src_category)
        norm_dst_cat = normalize_category(dst_category)
        if norm_src_cat not in valid_names:
            raise ValueError(f"不支持的源模型分类目录: {src_category}")
        if norm_dst_cat not in valid_names:
            raise ValueError(f"不支持的目标模型分类目录: {dst_category}")

        clean_src_rel = _sanitize_relative_subpath(relative_path)
        target_rel = dst_relative_path if dst_relative_path else clean_src_rel
        clean_dst_rel = _sanitize_relative_subpath(target_rel)
        clean_remote_src_rel = (
            _sanitize_relative_subpath(remote_relative_path) if remote_relative_path else None
        )
        clean_remote_dst_rel = (
            _sanitize_relative_subpath(dst_remote_relative_path) if dst_remote_relative_path else None
        )

        primary_info = safe_comfyui.get_primary_repo_info()
        cache = self._primary_cache or _primary_repo_cache

        if not primary_info["configured"]:
            if norm_scope in ("remote", "both"):
                raise ValueError("未配置主远程仓库，仅支持 scope='local'")

            _, _, src_abs, _ = _resolve_local_model_with_base(
                norm_src_cat, clean_src_rel, path_index=src_path_index
            )
            _, _, dst_abs = resolve_download_target(
                norm_dst_cat, clean_dst_rel, path_index=dst_path_index
            )
            if _is_controlled_path(src_abs) or _is_controlled_path(dst_abs):
                raise ValueError("禁止移动受控目录 (output/temp/user) 内的文件")
            if _is_identical_local_target(src_abs, dst_abs, clean_src_rel, clean_dst_rel):
                raise ValueError("源路径与目标路径完全相同，无需移动")
            is_case_rename = _is_same_local_file_case_rename(src_abs, dst_abs, clean_src_rel, clean_dst_rel)
            if os.path.exists(dst_abs) and not overwrite and not is_case_rename:
                raise FileExistsError(f"本地目标路径已存在: {norm_dst_cat}/{clean_dst_rel}")

            lock_keys = list(dict.fromkeys([
                self._local_lock_key(src_abs),
                self._local_lock_key(dst_abs),
            ]))
            sync_lock_id = f"sync_move_{uuid.uuid4().hex[:10]}"
            with self._lock:
                if self._check_conflicts_locked(lock_keys):
                    raise TransferConflictError("源或目标路径存在正在进行的传输或迁移任务，请稍后再试")
                for k in lock_keys:
                    self._active_targets[k] = sync_lock_id
            try:
                moved = await asyncio.to_thread(
                    move_local_model,
                    src_category=norm_src_cat,
                    relative_path=clean_src_rel,
                    dst_category=norm_dst_cat,
                    dst_relative_path=clean_dst_rel,
                    src_path_index=src_path_index,
                    dst_path_index=dst_path_index,
                    overwrite=overwrite,
                )
                return {
                    "mode": "sync",
                    "ok": True,
                    "local_moved": True,
                    "remote_moved": False,
                    "target": moved,
                }
            finally:
                self._release_lock_keys(lock_keys, sync_lock_id)

        # Primary repo is configured -> fail-closed index check
        primary_result, primary_error = await cache.get(force_refresh=False)
        if primary_result is None:
            raise PrimaryRepoUnavailableError(
                primary_error or "主远程仓库索引不可用，无法校验模型同步状态（Fail-Closed）"
            )

        remote_map: dict[tuple[str, str], tuple[str, RepoFile]] = {}
        remote_norm_map: dict[tuple[str, str], tuple[str, RepoFile]] = {}
        for rf in primary_result.files:
            rcat = rf.category or rf.recommended_category
            rsub = (rf.relative_subpath or rf.name).replace("\\", "/").lstrip("/")
            remote_map[(rcat, rsub)] = (rsub, rf)
            remote_norm_map.setdefault((rcat, os.path.normcase(rsub)), (rsub, rf))

        def _lookup_remote(cat_name: str, sub_path: str) -> tuple[str, RepoFile] | None:
            hit = remote_map.get((cat_name, sub_path))
            if hit is not None:
                return hit
            return remote_norm_map.get((cat_name, os.path.normcase(sub_path)))

        src_abs: str | None = None
        local_exists = False
        try:
            _, _, src_abs, _ = _resolve_local_model_with_base(
                norm_src_cat, clean_src_rel, path_index=src_path_index
            )
            local_exists = True
        except FileNotFoundError:
            local_exists = False

        canonical_remote_match = _lookup_remote(norm_src_cat, clean_src_rel)
        if canonical_remote_match is None and local_exists and not clean_src_rel.lower().endswith(".senc"):
            enc_rel = posixpath.splitext(clean_src_rel)[0] + ".senc"
            local_senc_exists = False
            try:
                resolve_local_model_path(norm_src_cat, enc_rel)
                local_senc_exists = True
            except FileNotFoundError:
                local_senc_exists = False
            if not local_senc_exists:
                canonical_remote_match = _lookup_remote(norm_src_cat, enc_rel)

        if clean_remote_src_rel is not None:
            explicit_remote_match = _lookup_remote(norm_src_cat, clean_remote_src_rel)
            if local_exists and (explicit_remote_match is not None or canonical_remote_match is not None):
                if norm_scope != "both":
                    raise ValueError("该模型已在本地与主远程仓库同步，必须选择 scope='both' 同时修改双侧目录")
            if explicit_remote_match is None:
                if norm_scope in ("remote", "both"):
                    raise FileNotFoundError(
                        f"主远程仓库未找到指定的远端模型文件: scy_models/{norm_src_cat}/{clean_remote_src_rel}"
                    )
                remote_match = None
            else:
                remote_match = explicit_remote_match
        else:
            remote_match = canonical_remote_match

        remote_exists = remote_match is not None

        if not local_exists and not remote_exists:
            raise FileNotFoundError(f"本地与主远程仓库均未找到模型文件: {norm_src_cat}/{clean_src_rel}")
        if local_exists and remote_exists:
            if norm_scope != "both":
                raise ValueError("该模型已在本地与主远程仓库同步，必须选择 scope='both' 同时修改双侧目录")
        elif local_exists and not remote_exists:
            if norm_scope != "local":
                raise ValueError("该模型仅存在于本地，仅支持 scope='local'")
        elif remote_exists and not local_exists:
            if norm_scope != "remote":
                raise ValueError("该模型仅存在于主远程仓库，仅支持 scope='remote'")

        dst_abs: str | None = None
        if norm_scope in ("local", "both"):
            assert src_abs is not None
            _, _, dst_abs = resolve_download_target(
                norm_dst_cat, clean_dst_rel, path_index=dst_path_index
            )
            if _is_controlled_path(src_abs) or _is_controlled_path(dst_abs):
                raise ValueError("禁止移动受控目录 (output/temp/user) 内的文件")
            if _is_identical_local_target(src_abs, dst_abs, clean_src_rel, clean_dst_rel):
                raise ValueError("源路径与目标路径完全相同，无需移动")
            is_case_rename = _is_same_local_file_case_rename(src_abs, dst_abs, clean_src_rel, clean_dst_rel)
            if os.path.exists(dst_abs) and not overwrite and not is_case_rename:
                raise FileExistsError(f"本地目标路径已存在: {norm_dst_cat}/{clean_dst_rel}")

        effective_remote_src_sub = ""
        effective_remote_dst_sub = ""
        if norm_scope in ("remote", "both"):
            assert remote_match is not None
            effective_remote_src_sub = remote_match[0]
            if clean_remote_dst_rel is not None:
                effective_remote_dst_sub = clean_remote_dst_rel
            elif (
                norm_scope == "both"
                and effective_remote_src_sub.lower().endswith(".senc")
                and not clean_dst_rel.lower().endswith(".senc")
            ):
                effective_remote_dst_sub = f"{posixpath.splitext(clean_dst_rel)[0]}.senc"
            else:
                effective_remote_dst_sub = clean_dst_rel

            if (norm_src_cat, effective_remote_src_sub) == (norm_dst_cat, effective_remote_dst_sub):
                raise ValueError("远端源路径与目标路径完全相同，无需移动")
            if (norm_dst_cat, effective_remote_dst_sub) in remote_map and not overwrite:
                raise FileExistsError(
                    f"主远程仓库目标路径已存在: scy_models/{norm_dst_cat}/{effective_remote_dst_sub}"
                )

        if norm_scope == "local":
            assert src_abs is not None and dst_abs is not None
            lock_keys = list(dict.fromkeys([
                self._local_lock_key(src_abs),
                self._local_lock_key(dst_abs),
            ]))
            sync_lock_id = f"sync_move_{uuid.uuid4().hex[:10]}"
            with self._lock:
                if self._check_conflicts_locked(lock_keys):
                    raise TransferConflictError("源或目标路径存在正在进行的传输或迁移任务，请稍后再试")
                for k in lock_keys:
                    self._active_targets[k] = sync_lock_id
            try:
                moved = await asyncio.to_thread(
                    move_local_model,
                    src_category=norm_src_cat,
                    relative_path=clean_src_rel,
                    dst_category=norm_dst_cat,
                    dst_relative_path=clean_dst_rel,
                    src_path_index=src_path_index,
                    dst_path_index=dst_path_index,
                    overwrite=overwrite,
                )
                return {
                    "mode": "sync",
                    "ok": True,
                    "local_moved": True,
                    "remote_moved": False,
                    "target": moved,
                }
            finally:
                self._release_lock_keys(lock_keys, sync_lock_id)

        # Async move for scope == "remote" | "both"
        lock_keys = [
            self._remote_lock_key(norm_src_cat, effective_remote_src_sub),
            self._remote_lock_key(norm_dst_cat, effective_remote_dst_sub),
        ]
        if norm_scope == "both":
            assert src_abs is not None and dst_abs is not None
            lock_keys.extend([
                self._local_lock_key(src_abs),
                self._local_lock_key(dst_abs),
            ])
        lock_keys = list(dict.fromkeys(lock_keys))

        with self._lock:
            if self._check_conflicts_locked(lock_keys):
                raise TransferConflictError("源或目标路径存在正在进行的传输或迁移任务，请稍后再试")

            task_id = uuid.uuid4().hex[:12]
            task = TransferTask(
                task_id=task_id,
                direction="move",
                status="queued",
                provider=primary_info["provider"],
                name=os.path.basename(clean_dst_rel),
                category=norm_src_cat,
                relative_path=clean_src_rel,
                target_path=(dst_abs if dst_abs is not None else f"scy_models/{norm_dst_cat}/{effective_remote_dst_sub}"),
                remote_path=f"scy_models/{norm_dst_cat}/{effective_remote_dst_sub}",
                display_path=f"{norm_src_cat}/{clean_src_rel} -> {norm_dst_cat}/{clean_dst_rel}",
                dst_category=norm_dst_cat,
                dst_relative_path=clean_dst_rel,
                src_path_index=src_path_index,
                dst_path_index=dst_path_index,
                partial=False,
                local_moved=(False if norm_scope == "both" else None),
                remote_moved=False,
            )
            self._tasks[task_id] = task
            for k in lock_keys:
                self._active_targets[k] = task_id

        handle = asyncio.create_task(
            self._run_move_task(
                task=task,
                lock_keys=lock_keys,
                primary_info=primary_info,
                scope=norm_scope,
                src_category=norm_src_cat,
                clean_src_rel=clean_src_rel,
                dst_category=norm_dst_cat,
                clean_dst_rel=clean_dst_rel,
                src_path_index=src_path_index,
                dst_path_index=dst_path_index,
                remote_src_sub=effective_remote_src_sub,
                remote_dst_sub=effective_remote_dst_sub,
                overwrite=overwrite,
                commit_message=commit_message,
            )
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
        lock_keys: list[str],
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
            self._release_lock_keys(lock_keys, task.task_id)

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
                task.transferred_bytes = max(task.transferred_bytes, total_done)
                elapsed = max(0.05, now - start_time)
                task.speed_bps = task.transferred_bytes / elapsed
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
        lock_keys: list[str],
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
            self._release_lock_keys(lock_keys, task.task_id)

    async def _run_move_task(
        self,
        *,
        task: TransferTask,
        lock_keys: list[str],
        primary_info: dict[str, Any],
        scope: str,
        src_category: str,
        clean_src_rel: str,
        dst_category: str,
        clean_dst_rel: str,
        src_path_index: int | None,
        dst_path_index: int | None,
        remote_src_sub: str,
        remote_dst_sub: str,
        overwrite: bool,
        commit_message: str | None,
    ) -> None:
        sem = self._get_upload_sem()
        cache = self._primary_cache or _primary_repo_cache
        try:
            async with sem:
                task.status = "moving_remote"
                self._notify(task)

                remote_res = await move_file_in_repo(
                    repo_input=primary_info["repo"],
                    provider=primary_info["provider"],
                    revision=primary_info["revision"] or None,
                    endpoint=primary_info["hf_endpoint"] or None,
                    src_category=src_category,
                    src_relative_subpath=remote_src_sub,
                    dst_category=dst_category,
                    dst_relative_subpath=remote_dst_sub,
                    overwrite=overwrite,
                    commit_message=commit_message,
                )
                task.remote_moved = True
                task.remote_path = remote_res.get("dst_remote_path") or task.remote_path
                cache.invalidate()

                if scope == "both":
                    task.status = "moving_local"
                    self._notify(task)
                    try:
                        local_res = await asyncio.to_thread(
                            move_local_model,
                            src_category=src_category,
                            relative_path=clean_src_rel,
                            dst_category=dst_category,
                            dst_relative_path=clean_dst_rel,
                            src_path_index=src_path_index,
                            dst_path_index=dst_path_index,
                            overwrite=overwrite,
                        )
                        task.local_moved = True
                        task.target_path = local_res.get("dst_path") or task.target_path
                    except Exception as local_exc:
                        task.status = "failed"
                        task.partial = True
                        task.remote_moved = True
                        task.local_moved = False
                        task.error = f"主仓库已迁移，本地迁移失败，请刷新后重试: {local_exc}"
                        self._notify(task)
                        logger.error("Partial move failure (%s): %s", task.name, local_exc)
                        return

                task.status = "completed"
                self._notify(task)
        except asyncio.CancelledError:
            task.status = "cancelled"
            task.error = "已取消迁移"
            self._notify(task)
            raise
        except Exception as exc:
            task.status = "failed"
            task.error = str(exc)
            self._notify(task)
            logger.error("Model move failed (%s): %s", task.name, exc)
        finally:
            self._release_lock_keys(lock_keys, task.task_id)


_primary_repo_cache = PrimaryRepoCache()
transfer_manager = ModelTransferManager(primary_cache=_primary_repo_cache)


def get_primary_repo_cache() -> PrimaryRepoCache:
    return _primary_repo_cache
