"""Multi-platform model repository & Civitai providers for Safe-ComfyUI.

Supports:
- HuggingFace (official & custom endpoints/mirrors such as hf-mirror.com)
- ModelScope (modelscope.cn)
- GitHub (with automatic Git LFS media URL resolution)
- Generic Git platforms (GitLab, Gitea, self-hosted Git via git + git-lfs)
- Civitai (civitai.com & civitai.red; auto-detects Model page vs specific weight/version URL)
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
from dataclasses import asdict, dataclass, field
import logging
import os
import posixpath
import re
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Iterator
from urllib.parse import parse_qs, quote, urlparse

import aiohttp

import folder_paths
import safe_comfyui

logger = logging.getLogger("safe_comfyui.repo_providers")

DEFAULT_HF_ENDPOINT = "https://huggingface.co"
MODELSCOPE_HOST = "https://modelscope.cn"
GITHUB_API_BASE = "https://api.github.com"

# Mode 1 ("extensions"): common weight formats + Safe-ComfyUI encrypted .senc
COMMON_WEIGHT_EXTENSIONS: frozenset[str] = frozenset({
    ".safetensors",
    ".safetensor",
    ".gguf",
    ".ckpt",
    ".senc",
})

# Mode 2 ("scy_models") & local scan: also accept all ComfyUI native pt extensions + .gguf
ALL_MODEL_EXTENSIONS: frozenset[str] = frozenset(
    set(folder_paths.supported_pt_extensions) | COMMON_WEIGHT_EXTENSIONS
)

# Normalized category aliases (singular/legacy -> canonical ComfyUI folder name)
_CATEGORY_ALIASES: dict[str, str] = {
    "checkpoint": "checkpoints",
    "checkpoints": "checkpoints",
    "ckpt": "checkpoints",
    "lora": "loras",
    "loras": "loras",
    "locon": "loras",
    "dora": "loras",
    "lycoris": "loras",
    "controlnet": "controlnet",
    "controlnets": "controlnet",
    "t2i_adapter": "controlnet",
    "vae": "vae",
    "vaes": "vae",
    "vae_approx": "vae_approx",
    "clip": "text_encoders",
    "text_encoder": "text_encoders",
    "text_encoders": "text_encoders",
    "unet": "diffusion_models",
    "unets": "diffusion_models",
    "diffusion_model": "diffusion_models",
    "diffusion_models": "diffusion_models",
    "clip_vision": "clip_vision",
    "clip_visions": "clip_vision",
    "style_model": "style_models",
    "style_models": "style_models",
    "embedding": "embeddings",
    "embeddings": "embeddings",
    "textualinversion": "embeddings",
    "textual_inversion": "embeddings",
    "textual_inversions": "embeddings",
    "upscale": "upscale_models",
    "upscaler": "upscale_models",
    "upscalers": "upscale_models",
    "upscale_model": "upscale_models",
    "upscale_models": "upscale_models",
    "latent_upscale_model": "latent_upscale_models",
    "latent_upscale_models": "latent_upscale_models",
    "hypernetwork": "hypernetworks",
    "hypernetworks": "hypernetworks",
    "gligen": "gligen",
    "gligens": "gligen",
    "photomaker": "photomaker",
    "photomakers": "photomaker",
    "model_patch": "model_patches",
    "model_patches": "model_patches",
    "audio_encoder": "audio_encoders",
    "audio_encoders": "audio_encoders",
    "diffusers": "diffusers",
    "llm": "LLM",
}

_CIVITAI_TYPE_TO_CATEGORY: dict[str, str] = {
    "checkpoint": "checkpoints",
    "lora": "loras",
    "locon": "loras",
    "dora": "loras",
    "controlnet": "controlnet",
    "vae": "vae",
    "textualinversion": "embeddings",
    "upscaler": "upscale_models",
    "hypernetwork": "hypernetworks",
    "aestheticgradient": "embeddings",
    "motionmodule": "diffusion_models",
    "poses": "controlnet",
    "other": "checkpoints",
}

_SCY_MODELS_PREFIXES = ("scy_models/", "scy_model/")


@dataclass
class RepoFile:
    path: str
    name: str
    size: int | None
    ext: str
    is_encrypted: bool
    download_url: str
    provider: str
    category: str | None = None
    recommended_category: str = "checkpoints"
    relative_subpath: str = ""
    lfs: bool = False
    sha: str | None = None
    # Extra metadata (primarily for Civitai versions/variants)
    version_id: str | None = None
    version_name: str | None = None
    base_model: str | None = None
    is_primary: bool = False
    file_type: str | None = None
    file_format: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RepoTarget:
    provider: str  # huggingface | modelscope | github | git | civitai
    repo_id: str  # owner/repo, git url, or civitai id
    revision: str | None = None
    endpoint: str | None = None
    raw_input: str = ""
    # Civitai-specific parsed fields
    civitai_host: str | None = None  # civitai.com | civitai.red
    civitai_kind: str | None = None  # model | version
    civitai_model_id: str | None = None
    civitai_version_id: str | None = None
    civitai_query: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RepoInspectResult:
    provider: str
    repo_id: str
    revision: str
    endpoint: str
    mode: str  # extensions | scy_models | civitai_model | civitai_version
    files: list[RepoFile]
    categories: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Civitai metadata
    civitai_kind: str | None = None
    civitai_host: str | None = None
    model_name: str | None = None
    model_type: str | None = None
    recommended_category: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "repo_id": self.repo_id,
            "revision": self.revision,
            "endpoint": self.endpoint,
            "mode": self.mode,
            "files": [f.to_dict() for f in self.files],
            "categories": self.categories,
            "warnings": self.warnings,
            "civitai_kind": self.civitai_kind,
            "civitai_host": self.civitai_host,
            "model_name": self.model_name,
            "model_type": self.model_type,
            "recommended_category": self.recommended_category,
        }


def normalize_category(raw_category: str) -> str:
    """Map legacy/singular/variant category names to canonical ComfyUI folder names."""
    cleaned = (raw_category or "").strip().strip("/\\")
    if not cleaned:
        return "checkpoints"
    lower = cleaned.lower()
    if lower in _CATEGORY_ALIASES:
        mapped = _CATEGORY_ALIASES[lower]
    else:
        mapped = folder_paths.map_legacy(cleaned)
    if mapped in folder_paths.folder_names_and_paths:
        return mapped
    if lower in folder_paths.folder_names_and_paths:
        return lower
    return mapped


def guess_category_from_path(rel_path: str) -> str:
    """Heuristically recommend a ComfyUI model folder category from a repository file path."""
    lower = (rel_path or "").replace("\\", "/").lower()
    parts = [p for p in lower.split("/") if p]
    for part in parts[:-1]:
        if part in _CATEGORY_ALIASES:
            return _CATEGORY_ALIASES[part]
        if part in folder_paths.folder_names_and_paths:
            return part

    fname = parts[-1] if parts else lower
    if "lora" in lower or "lycoris" in lower or "dora" in lower:
        return "loras"
    if "controlnet" in lower or "t2i-adapter" in lower or "t2i_adapter" in lower:
        return "controlnet"
    if "clip_vision" in lower or "sigclip" in lower:
        return "clip_vision"
    if "text_encoder" in lower or "t5xxl" in fname or "umt5" in fname or "clip_l" in fname or "clip_g" in fname:
        return "text_encoders"
    if "vae" in lower or fname in ("ae.safetensors", "ae.senc"):
        return "vae"
    if "upscale" in lower or "esrgan" in fname or "realesrgan" in fname or "4x-" in fname or "4x_" in fname:
        return "upscale_models"
    if "embedding" in lower or "ti_" in fname:
        return "embeddings"
    if "unet" in lower or "diffusion_model" in lower or fname.endswith(".gguf"):
        return "diffusion_models"
    return "checkpoints"


def _extract_scy_category_and_subpath(rel_path: str) -> tuple[str, str] | None:
    """Extract (canonical_category, relative_subpath) if rel_path is inside scy_models/ or scy_model/."""
    norm = (rel_path or "").replace("\\", "/").lstrip("/")
    remainder: str | None = None
    for prefix in _SCY_MODELS_PREFIXES:
        if norm.startswith(prefix):
            remainder = norm[len(prefix):]
            break
    if not remainder:
        return None
    parts = [p for p in remainder.split("/") if p]
    if len(parts) < 2:
        return None
    raw_cat = parts[0]
    subpath = "/".join(parts[1:])
    return normalize_category(raw_cat), subpath


def _resolve_hf_endpoint(explicit_endpoint: str | None = None) -> str:
    if explicit_endpoint and explicit_endpoint.strip():
        return explicit_endpoint.strip().rstrip("/")
    cfg = safe_comfyui.get_config()
    if cfg.hf_endpoint:
        return cfg.hf_endpoint.rstrip("/")
    return DEFAULT_HF_ENDPOINT


def resolve_effective_token(provider: str, explicit_token: str | None = None) -> str | None:
    if explicit_token and explicit_token.strip():
        return explicit_token.strip()
    return safe_comfyui.get_repo_token(provider)


def parse_repo_input(
    raw_input: str,
    provider: str = "auto",
    revision: str | None = None,
    endpoint: str | None = None,
) -> RepoTarget:
    """Parse a user-supplied repository ID or URL into a normalized RepoTarget."""
    text = (raw_input or "").strip()
    if not text:
        raise ValueError("请输入仓库地址或 Civitai 链接")

    prov = (provider or "auto").strip().lower()
    if prov in ("hf",):
        prov = "huggingface"
    elif prov in ("ms",):
        prov = "modelscope"
    elif prov in ("gh",):
        prov = "github"

    parsed_url = urlparse(text) if re.match(r"^https?://", text, flags=re.IGNORECASE) else None

    if parsed_url is not None:
        host = (parsed_url.netloc or "").lower()
        base_host = host.split(":")[0]
        path_clean = parsed_url.path.strip("/")
        path_parts = [p for p in path_clean.split("/") if p]
        query_raw = parse_qs(parsed_url.query)
        query_flat = {k: v[0] for k, v in query_raw.items() if v}

        # 1. Civitai (.com and .red)
        if prov == "civitai" or base_host in ("civitai.com", "www.civitai.com", "civitai.red", "www.civitai.red"):
            civitai_host = "civitai.red" if base_host.endswith("civitai.red") else "civitai.com"
            return _parse_civitai_url(text, civitai_host, path_parts, query_flat)

        # 2. ModelScope
        if prov == "modelscope" or base_host in ("modelscope.cn", "www.modelscope.cn"):
            # https://modelscope.cn/models/{owner}/{repo}[/files|/tree/{rev}]
            idx = 1 if (len(path_parts) >= 3 and path_parts[0] in ("models", "datasets")) else 0
            if len(path_parts) < idx + 2:
                raise ValueError(f"无法解析 ModelScope 仓库地址: {text}")
            owner, repo = path_parts[idx], path_parts[idx + 1]
            if repo.endswith(".git"):
                repo = repo[:-4]
            rev = revision
            if not rev and len(path_parts) >= idx + 4 and path_parts[idx + 2] in ("tree", "branch"):
                rev = "/".join(path_parts[idx + 3:])
            return RepoTarget(
                provider="modelscope",
                repo_id=f"{owner}/{repo}",
                revision=rev,
                endpoint=MODELSCOPE_HOST,
                raw_input=text,
            )

        # 3. GitHub
        if prov == "github" or base_host in ("github.com", "www.github.com"):
            if len(path_parts) < 2:
                raise ValueError(f"无法解析 GitHub 仓库地址: {text}")
            owner, repo = path_parts[0], path_parts[1]
            if repo.endswith(".git"):
                repo = repo[:-4]
            rev = revision
            if not rev and len(path_parts) >= 4 and path_parts[2] in ("tree", "blob"):
                rev = "/".join(path_parts[3:])
            return RepoTarget(
                provider="github",
                repo_id=f"{owner}/{repo}",
                revision=rev,
                endpoint="https://github.com",
                raw_input=text,
            )

        # 4. HuggingFace (official or mirror like hf-mirror.com or matching configured hf_endpoint)
        cfg_hf_ep = _resolve_hf_endpoint(endpoint)
        cfg_hf_host = urlparse(cfg_hf_ep).netloc.lower().split(":")[0]
        is_hf_host = (
            prov == "huggingface"
            or base_host in ("huggingface.co", "www.huggingface.co", "hf-mirror.com", "www.hf-mirror.com", cfg_hf_host)
        )
        if is_hf_host and not path_clean.endswith(".git"):
            # Handle optional /models/ prefix if someone pastes API-like path
            idx = 1 if (len(path_parts) >= 3 and path_parts[0] == "models") else 0
            if len(path_parts) < idx + 2:
                raise ValueError(f"无法解析 HuggingFace 仓库地址: {text}")
            owner, repo = path_parts[idx], path_parts[idx + 1]
            rev = revision
            if not rev and len(path_parts) >= idx + 4 and path_parts[idx + 2] in ("tree", "resolve", "blob"):
                rev = "/".join(path_parts[idx + 3:])
            ep = f"{parsed_url.scheme}://{parsed_url.netloc}".rstrip("/")
            target_warnings: list[str] = []
            if endpoint and endpoint.strip():
                ep = endpoint.strip().rstrip("/")
            elif base_host in ("huggingface.co", "www.huggingface.co"):
                global_hf_ep = (safe_comfyui.get_config().hf_endpoint or "").strip().rstrip("/")
                if global_hf_ep and global_hf_ep != DEFAULT_HF_ENDPOINT:
                    target_warnings.append(
                        f"已将官方 HuggingFace 地址 ({ep}) 自动重写为配置的镜像 Endpoint: {global_hf_ep}"
                    )
                    ep = global_hf_ep
            return RepoTarget(
                provider="huggingface",
                repo_id=f"{owner}/{repo}",
                revision=rev or "main",
                endpoint=ep,
                raw_input=text,
                warnings=target_warnings,
            )

        # 5. Generic Git URL (GitLab / Gitea / custom Git / .git URL)
        return RepoTarget(
            provider="git",
            repo_id=text,
            revision=revision,
            endpoint=f"{parsed_url.scheme}://{parsed_url.netloc}",
            raw_input=text,
        )

    # Non-URL shorthand (e.g. "owner/repo")
    if prov == "civitai":
        if text.isdigit():
            return RepoTarget(
                provider="civitai",
                repo_id=text,
                endpoint="https://civitai.com",
                raw_input=text,
                civitai_host="civitai.com",
                civitai_kind="model",
                civitai_model_id=text,
            )
        raise ValueError("请输入完整的 Civitai 模型或下载链接（支持 civitai.com 与 civitai.red）")

    if prov == "git":
        return RepoTarget(
            provider="git",
            repo_id=text,
            revision=revision,
            endpoint="",
            raw_input=text,
        )

    parts = [p for p in text.strip("/").split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"仓库格式应为 owner/repo 或完整 URL，收到: {text}")
    repo_id = f"{parts[0]}/{parts[1]}"
    if repo_id.endswith(".git"):
        repo_id = repo_id[:-4]

    if prov == "modelscope":
        return RepoTarget(
            provider="modelscope",
            repo_id=repo_id,
            revision=revision or "master",
            endpoint=MODELSCOPE_HOST,
            raw_input=text,
        )
    if prov == "github":
        return RepoTarget(
            provider="github",
            repo_id=repo_id,
            revision=revision,
            endpoint="https://github.com",
            raw_input=text,
        )

    # Default shorthand -> HuggingFace
    return RepoTarget(
        provider="huggingface",
        repo_id=repo_id,
        revision=revision or "main",
        endpoint=_resolve_hf_endpoint(endpoint),
        raw_input=text,
    )


def _parse_civitai_url(
    raw_url: str,
    civitai_host: str,
    path_parts: list[str],
    query: dict[str, str],
) -> RepoTarget:
    endpoint = f"https://{civitai_host}"

    # Case A: /api/download/models/{version_id}
    if len(path_parts) >= 4 and path_parts[0] == "api" and path_parts[1] == "download" and path_parts[2] == "models":
        version_id = path_parts[3]
        return RepoTarget(
            provider="civitai",
            repo_id=version_id,
            endpoint=endpoint,
            raw_input=raw_url,
            civitai_host=civitai_host,
            civitai_kind="version",
            civitai_version_id=version_id,
            civitai_query=query,
        )

    # Case B: /api/v1/model-versions/{version_id}
    if len(path_parts) >= 4 and path_parts[0] == "api" and path_parts[1] == "v1" and path_parts[2] == "model-versions":
        version_id = path_parts[3]
        return RepoTarget(
            provider="civitai",
            repo_id=version_id,
            endpoint=endpoint,
            raw_input=raw_url,
            civitai_host=civitai_host,
            civitai_kind="version",
            civitai_version_id=version_id,
            civitai_query=query,
        )

    # Case C: /api/v1/models/{model_id}
    if len(path_parts) >= 4 and path_parts[0] == "api" and path_parts[1] == "v1" and path_parts[2] == "models":
        model_id = path_parts[3]
        return RepoTarget(
            provider="civitai",
            repo_id=model_id,
            endpoint=endpoint,
            raw_input=raw_url,
            civitai_host=civitai_host,
            civitai_kind="model",
            civitai_model_id=model_id,
            civitai_query=query,
        )

    # Case D: /models/{model_id}[/{slug}][?modelVersionId={version_id}]
    if len(path_parts) >= 2 and path_parts[0] == "models":
        model_id = path_parts[1]
        version_id = query.get("modelVersionId") or query.get("modelversionid")
        if version_id:
            return RepoTarget(
                provider="civitai",
                repo_id=f"{model_id}@{version_id}",
                endpoint=endpoint,
                raw_input=raw_url,
                civitai_host=civitai_host,
                civitai_kind="version",
                civitai_model_id=model_id,
                civitai_version_id=version_id,
                civitai_query=query,
            )
        return RepoTarget(
            provider="civitai",
            repo_id=model_id,
            endpoint=endpoint,
            raw_input=raw_url,
            civitai_host=civitai_host,
            civitai_kind="model",
            civitai_model_id=model_id,
            civitai_query=query,
        )

    raise ValueError(f"无法识别的 Civitai 链接格式: {raw_url}")


def build_auth_headers(provider: str, token: str | None) -> dict[str, str]:
    headers: dict[str, str] = {
        "User-Agent": f"Safe-ComfyUI/{safe_comfyui.__version__}",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if provider == "github":
        headers["Accept"] = "application/vnd.github+json"
    return headers


def _filter_entries_by_mode(
    raw_entries: list[dict[str, Any]],
    mode: str,
    provider: str,
    url_builder: Callable[[str, dict[str, Any]], str],
) -> tuple[list[RepoFile], list[str], list[str]]:
    """Apply Mode 1 ('extensions') or Mode 2 ('scy_models') filtering over normalized file entries."""
    files: list[RepoFile] = []
    categories_set: set[str] = set()
    warnings: list[str] = []

    norm_mode = (mode or "extensions").strip().lower()
    if norm_mode not in ("extensions", "scy_models"):
        raise ValueError(f"不支持的读取模式: {mode}")

    ext_candidates: list[tuple[str, str, int | None, bool, str | None, dict[str, Any]]] = []
    ext_name_counts: dict[str, int] = {}

    for entry in raw_entries:
        rel_path = str(entry.get("path") or "").replace("\\", "/").lstrip("/")
        if not rel_path or rel_path.endswith("/"):
            continue
        name = posixpath.basename(rel_path)
        ext = os.path.splitext(name)[1].lower()
        size_val = entry.get("size")
        size = int(size_val) if isinstance(size_val, (int, float)) and size_val >= 0 else None
        is_lfs = bool(entry.get("lfs", False))
        sha = entry.get("sha")

        if norm_mode == "extensions":
            if ext not in COMMON_WEIGHT_EXTENSIONS:
                continue
            key = name.lower()
            ext_name_counts[key] = ext_name_counts.get(key, 0) + 1
            ext_candidates.append((rel_path, name, size, is_lfs, sha, entry))
        else:
            extracted = _extract_scy_category_and_subpath(rel_path)
            if extracted is None:
                continue
            if ext not in ALL_MODEL_EXTENSIONS:
                continue
            category, subpath = extracted
            categories_set.add(category)
            files.append(
                RepoFile(
                    path=rel_path,
                    name=name,
                    size=size,
                    ext=ext,
                    is_encrypted=(ext == ".senc"),
                    download_url=url_builder(rel_path, entry),
                    provider=provider,
                    category=category,
                    recommended_category=category,
                    relative_subpath=subpath,
                    lfs=is_lfs,
                    sha=sha,
                )
            )

    if norm_mode == "extensions":
        for rel_path, name, size, is_lfs, sha, entry in ext_candidates:
            ext = os.path.splitext(name)[1].lower()
            recommended = guess_category_from_path(rel_path)
            subpath = rel_path if ext_name_counts.get(name.lower(), 0) > 1 else name
            files.append(
                RepoFile(
                    path=rel_path,
                    name=name,
                    size=size,
                    ext=ext,
                    is_encrypted=(ext == ".senc"),
                    download_url=url_builder(rel_path, entry),
                    provider=provider,
                    category=None,
                    recommended_category=recommended,
                    relative_subpath=subpath,
                    lfs=is_lfs,
                    sha=sha,
                )
            )

    files.sort(key=lambda item: (item.category or "", item.path.lower()))
    if norm_mode == "scy_models" and not files:
        warnings.append("未在仓库的 scy_models/（或 scy_model/）目录下找到权重文件。")
    return files, sorted(categories_set), warnings


async def inspect_repository(
    raw_input: str,
    *,
    provider: str = "auto",
    mode: str = "extensions",
    revision: str | None = None,
    endpoint: str | None = None,
    token: str | None = None,
    session: aiohttp.ClientSession | None = None,
) -> RepoInspectResult:
    """Inspect a remote model repository or Civitai URL and return discovered weight files."""
    target = parse_repo_input(raw_input, provider=provider, revision=revision, endpoint=endpoint)
    eff_token = resolve_effective_token(target.provider, token)

    owns_session = session is None
    if session is None:
        session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60))

    try:
        if target.provider == "civitai":
            return await _inspect_civitai(target, eff_token, session)
        if target.provider == "huggingface":
            return await _inspect_huggingface(target, mode, eff_token, session)
        if target.provider == "modelscope":
            return await _inspect_modelscope(target, mode, eff_token, session)
        if target.provider == "github":
            return await _inspect_github(target, mode, eff_token, session)
        if target.provider == "git":
            return await _inspect_generic_git(target, mode, eff_token)
        raise ValueError(f"不支持的仓库平台: {target.provider}")
    finally:
        if owns_session:
            await session.close()


async def _inspect_huggingface(
    target: RepoTarget,
    mode: str,
    token: str | None,
    session: aiohttp.ClientSession,
) -> RepoInspectResult:
    ep = (target.endpoint or _resolve_hf_endpoint()).rstrip("/")
    rev = target.revision or "main"
    api_url = f"{ep}/api/models/{target.repo_id}/tree/{quote(rev, safe='')}?recursive=true"
    headers = build_auth_headers("huggingface", token)

    raw_entries: list[dict[str, Any]] = []
    async with session.get(api_url, headers=headers) as resp:
        if resp.status == 401 or resp.status == 403:
            raise RuntimeError(f"HuggingFace 访问受限 (HTTP {resp.status})，请检查 --safe-hf-token 或 Access Token 权限。")
        if resp.status == 404:
            raise RuntimeError(f"未找到 HuggingFace 仓库或分支: {target.repo_id}@{rev}")
        if resp.status >= 400:
            body = await resp.text()
            raise RuntimeError(f"HuggingFace API 错误 (HTTP {resp.status}): {body[:200]}")
        data = await resp.json()

    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict) or item.get("type") != "file":
                continue
            lfs_info = item.get("lfs") if isinstance(item.get("lfs"), dict) else None
            size = lfs_info.get("size") if lfs_info and lfs_info.get("size") is not None else item.get("size")
            raw_entries.append({
                "path": item.get("path", ""),
                "size": size,
                "lfs": bool(lfs_info),
                "sha": (lfs_info.get("oid") if lfs_info else item.get("oid")),
            })

    def _hf_url(rel_path: str, _entry: dict[str, Any]) -> str:
        encoded = quote(rel_path, safe="/")
        return f"{ep}/{target.repo_id}/resolve/{quote(rev, safe='')}/{encoded}"

    files, categories, warnings = _filter_entries_by_mode(raw_entries, mode, "huggingface", _hf_url)
    if target.warnings:
        warnings = [*target.warnings, *warnings]
    return RepoInspectResult(
        provider="huggingface",
        repo_id=target.repo_id,
        revision=rev,
        endpoint=ep,
        mode=mode,
        files=files,
        categories=categories,
        warnings=warnings,
    )


async def _inspect_modelscope(
    target: RepoTarget,
    mode: str,
    token: str | None,
    session: aiohttp.ClientSession,
) -> RepoInspectResult:
    ep = MODELSCOPE_HOST
    rev = target.revision or "master"
    api_url = f"{ep}/api/v1/models/{target.repo_id}/repo/files?Revision={quote(rev, safe='')}&Recursive=True"
    headers = build_auth_headers("modelscope", token)

    raw_entries: list[dict[str, Any]] = []
    async with session.get(api_url, headers=headers) as resp:
        if resp.status in (401, 403):
            raise RuntimeError(f"ModelScope 访问受限 (HTTP {resp.status})，请检查 --safe-ms-token。")
        if resp.status == 404:
            raise RuntimeError(f"未找到 ModelScope 仓库或分支: {target.repo_id}@{rev}")
        if resp.status >= 400:
            body = await resp.text()
            raise RuntimeError(f"ModelScope API 错误 (HTTP {resp.status}): {body[:200]}")
        payload = await resp.json()

    files_list = []
    if isinstance(payload, dict):
        data_obj = payload.get("Data")
        if isinstance(data_obj, dict) and isinstance(data_obj.get("Files"), list):
            files_list = data_obj["Files"]
        elif isinstance(data_obj, list):
            files_list = data_obj

    for item in files_list:
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("Type") or item.get("type") or "").lower()
        if item_type == "tree":
            continue
        rel_path = item.get("Path") or item.get("path") or item.get("Name") or ""
        raw_entries.append({
            "path": rel_path,
            "size": item.get("Size") if item.get("Size") is not None else item.get("size"),
            "lfs": bool(item.get("IsLFS", False)),
            "sha": item.get("Sha256") or item.get("Revision"),
        })

    def _ms_url(rel_path: str, _entry: dict[str, Any]) -> str:
        encoded = quote(rel_path, safe="/")
        return f"{ep}/models/{target.repo_id}/resolve/{quote(rev, safe='')}/{encoded}"

    files, categories, warnings = _filter_entries_by_mode(raw_entries, mode, "modelscope", _ms_url)
    return RepoInspectResult(
        provider="modelscope",
        repo_id=target.repo_id,
        revision=rev,
        endpoint=ep,
        mode=mode,
        files=files,
        categories=categories,
        warnings=warnings,
    )


async def _inspect_github(
    target: RepoTarget,
    mode: str,
    token: str | None,
    session: aiohttp.ClientSession,
) -> RepoInspectResult:
    headers = build_auth_headers("github", token)
    rev = target.revision
    if not rev:
        meta_url = f"{GITHUB_API_BASE}/repos/{target.repo_id}"
        async with session.get(meta_url, headers=headers) as resp:
            if resp.status in (401, 403):
                raise RuntimeError(f"GitHub 访问受限 (HTTP {resp.status})，请检查 --safe-github-token 或速率限制。")
            if resp.status == 404:
                raise RuntimeError(f"未找到 GitHub 仓库: {target.repo_id}")
            if resp.status >= 400:
                body = await resp.text()
                raise RuntimeError(f"GitHub API 错误 (HTTP {resp.status}): {body[:200]}")
            meta = await resp.json()
            rev = str(meta.get("default_branch") or "main")

    tree_url = f"{GITHUB_API_BASE}/repos/{target.repo_id}/git/trees/{quote(rev, safe='')}?recursive=1"
    async with session.get(tree_url, headers=headers) as resp:
        if resp.status in (401, 403):
            raise RuntimeError(f"GitHub 目录树访问受限 (HTTP {resp.status})。")
        if resp.status == 404:
            raise RuntimeError(f"未找到 GitHub 分支或目录树: {target.repo_id}@{rev}")
        if resp.status >= 400:
            body = await resp.text()
            raise RuntimeError(f"GitHub API 错误 (HTTP {resp.status}): {body[:200]}")
        tree_data = await resp.json()

    raw_entries: list[dict[str, Any]] = []
    for item in tree_data.get("tree", []) if isinstance(tree_data, dict) else []:
        if not isinstance(item, dict) or item.get("type") != "blob":
            continue
        size = item.get("size")
        # Small blobs (< 1KB) with weight extensions on GitHub are almost always Git LFS pointers
        is_potential_lfs = isinstance(size, int) and 0 < size < 1024
        raw_entries.append({
            "path": item.get("path", ""),
            "size": None if is_potential_lfs else size,
            "lfs": is_potential_lfs,
            "sha": item.get("sha"),
        })

    def _gh_url(rel_path: str, entry: dict[str, Any]) -> str:
        encoded = quote(rel_path, safe="/")
        if entry.get("lfs"):
            return f"https://media.githubusercontent.com/media/{target.repo_id}/{quote(rev, safe='')}/{encoded}"
        return f"https://raw.githubusercontent.com/{target.repo_id}/{quote(rev, safe='')}/{encoded}"

    files, categories, warnings = _filter_entries_by_mode(raw_entries, mode, "github", _gh_url)
    if isinstance(tree_data, dict) and tree_data.get("truncated"):
        warnings.append("GitHub 目录树过大被截断，部分深层文件可能未完整显示。")
    return RepoInspectResult(
        provider="github",
        repo_id=target.repo_id,
        revision=rev,
        endpoint="https://github.com",
        mode=mode,
        files=files,
        categories=categories,
        warnings=warnings,
    )


def _register_git_token_secrets(token: str | None) -> None:
    if not token:
        return
    try:
        from safe_comfyui.redactor import redactor

        redactor.register_secret(token)
        basic = base64.b64encode(f"oauth2:{token}".encode("utf-8")).decode("ascii")
        redactor.register_secret(basic)
    except Exception:
        pass


def _redact_git_text(text: str) -> str:
    try:
        from safe_comfyui.redactor import redactor

        return redactor.redact_text(text)
    except Exception:
        return text


@contextlib.contextmanager
def _git_askpass_env(
    token: str | None,
    *,
    extra_env: dict[str, str] | None = None,
) -> Iterator[dict[str, str]]:
    """Create a temporary GIT_ASKPASS script without writing the token literal to disk."""
    env_overrides: dict[str, str] = {
        "GIT_TERMINAL_PROMPT": "0",
        "GCM_INTERACTIVE": "never",
    }
    if extra_env:
        env_overrides.update(extra_env)

    script_path: str | None = None
    try:
        if token:
            _register_git_token_secrets(token)
            if os.name == "nt":
                fd, script_path = tempfile.mkstemp(prefix="scy_askpass_", suffix=".bat")
                script_body = (
                    "@echo off\r\n"
                    "setlocal enabledelayedexpansion\r\n"
                    'set "_p=%~1"\r\n'
                    'if not "!_p:Username=!"=="!_p!" (\r\n'
                    "  echo(oauth2\r\n"
                    ") else (\r\n"
                    "  echo(!_SCY_GIT_TOKEN!\r\n"
                    ")\r\n"
                )
            else:
                fd, script_path = tempfile.mkstemp(prefix="scy_askpass_", suffix=".sh")
                script_body = (
                    "#!/bin/sh\n"
                    'case "$1" in\n'
                    '  *[Uu]sername*) printf \'%s\\n\' "oauth2" ;;\n'
                    '  *) printf \'%s\\n\' "$_SCY_GIT_TOKEN" ;;\n'
                    "esac\n"
                )
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(script_body)
            if os.name != "nt":
                os.chmod(script_path, 0o700)
            env_overrides["GIT_ASKPASS"] = script_path
            env_overrides["SSH_ASKPASS"] = script_path
            env_overrides["_SCY_GIT_TOKEN"] = token
        yield env_overrides
    finally:
        if script_path:
            try:
                if os.path.exists(script_path):
                    os.remove(script_path)
            except OSError:
                pass


def _run_git_sync(
    args: list[str],
    cwd: str | None = None,
    timeout: int = 120,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    if not shutil.which("git"):
        raise RuntimeError("宿主机未安装 git，无法读取或上传通用 Git 仓库。")
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GCM_INTERACTIVE"] = "never"
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.run(
        ["git", "-c", "credential.helper=", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        proc = subprocess.CompletedProcess(
            args=proc.args,
            returncode=proc.returncode,
            stdout=_redact_git_text(proc.stdout or ""),
            stderr=_redact_git_text(proc.stderr or ""),
        )
    return proc


async def _inspect_generic_git(
    target: RepoTarget,
    mode: str,
    token: str | None,
) -> RepoInspectResult:
    def _do_inspect() -> tuple[str, list[dict[str, Any]]]:
        with tempfile.TemporaryDirectory(prefix="scy_git_inspect_") as tmpdir:
            with _git_askpass_env(token) as git_env:
                clone_args = ["clone", "--filter=blob:none", "--no-checkout", "--depth=1"]
                if target.revision:
                    clone_args.extend(["--branch", target.revision])
                clone_args.extend([target.repo_id, tmpdir])
                res = _run_git_sync(clone_args, timeout=120, env_overrides=git_env)
                if res.returncode != 0:
                    raise RuntimeError(_redact_git_text(f"Git 读取仓库失败: {(res.stderr or res.stdout).strip()[:300]}"))

                rev_res = _run_git_sync(["rev-parse", "--abbrev-ref", "HEAD"], cwd=tmpdir, timeout=30, env_overrides=git_env)
                actual_rev = (rev_res.stdout.strip() if rev_res.returncode == 0 else "") or (target.revision or "HEAD")

                tree_res = _run_git_sync(["ls-tree", "-r", "-l", "HEAD"], cwd=tmpdir, timeout=60, env_overrides=git_env)
                if tree_res.returncode != 0:
                    raise RuntimeError(_redact_git_text(f"Git 读取文件树失败: {tree_res.stderr.strip()[:200]}"))

                entries: list[dict[str, Any]] = []
                for line in tree_res.stdout.splitlines():
                    # Format: "<mode> <type> <object> <size>\t<path>"
                    if "\t" not in line:
                        continue
                    meta_part, rel_path = line.split("\t", 1)
                    cols = meta_part.split()
                    if len(cols) < 4 or cols[1] != "blob":
                        continue
                    size_str = cols[3]
                    size = int(size_str) if size_str.isdigit() else None
                    entries.append({
                        "path": rel_path.strip(),
                        "size": size,
                        "lfs": False,
                        "sha": cols[2],
                    })
                return actual_rev, entries

    rev, raw_entries = await asyncio.to_thread(_do_inspect)

    # For generic git downloads, encode a git://-style pseudo marker handled by ModelTransferManager
    def _git_url(rel_path: str, _entry: dict[str, Any]) -> str:
        return f"git+file://{quote(target.repo_id, safe=':/@')}#{quote(rev, safe='')}::{quote(rel_path, safe='/')}"

    files, categories, warnings = _filter_entries_by_mode(raw_entries, mode, "git", _git_url)
    return RepoInspectResult(
        provider="git",
        repo_id=target.repo_id,
        revision=rev,
        endpoint=target.endpoint or target.repo_id,
        mode=mode,
        files=files,
        categories=categories,
        warnings=warnings,
    )


def _civitai_category_for_type(model_type: str | None) -> str:
    if not model_type:
        return "checkpoints"
    return _CIVITAI_TYPE_TO_CATEGORY.get(model_type.strip().lower(), "checkpoints")


def _extract_civitai_version_files(
    version_obj: dict[str, Any],
    civitai_host: str,
    recommended_category: str,
    query_filter: dict[str, str] | None = None,
) -> list[RepoFile]:
    version_id = str(version_obj.get("id") or "")
    version_name = str(version_obj.get("name") or f"v{version_id}")
    base_model = str(version_obj.get("baseModel") or "")
    raw_files = version_obj.get("files") if isinstance(version_obj.get("files"), list) else []

    out: list[RepoFile] = []
    for fobj in raw_files:
        if not isinstance(fobj, dict):
            continue
        name = str(fobj.get("name") or "").strip()
        if not name:
            continue
        ext = os.path.splitext(name)[1].lower()
        size_kb = fobj.get("sizeKB")
        size = int(float(size_kb) * 1024) if isinstance(size_kb, (int, float)) and size_kb >= 0 else None
        dl_url = str(fobj.get("downloadUrl") or f"https://{civitai_host}/api/download/models/{version_id}")
        # Keep the same domain (.com vs .red) the user requested
        parsed_dl = urlparse(dl_url)
        if parsed_dl.netloc and parsed_dl.netloc.lower() != civitai_host:
            dl_url = f"https://{civitai_host}{parsed_dl.path}" + (f"?{parsed_dl.query}" if parsed_dl.query else "")

        meta = fobj.get("metadata") if isinstance(fobj.get("metadata"), dict) else {}
        file_format = str(meta.get("format") or "")
        file_type = str(fobj.get("type") or "")
        hashes = fobj.get("hashes") if isinstance(fobj.get("hashes"), dict) else {}
        is_primary = bool(fobj.get("primary", False))

        # Check if query params explicitly match this file variant
        if query_filter:
            q_type = (query_filter.get("type") or "").lower()
            q_fmt = (query_filter.get("format") or "").lower()
            if q_type and file_type.lower() == q_type:
                is_primary = True
            if q_fmt and file_format.lower() == q_fmt:
                is_primary = True

        out.append(
            RepoFile(
                path=f"{version_name}/{name}",
                name=name,
                size=size,
                ext=ext,
                is_encrypted=(ext == ".senc"),
                download_url=dl_url,
                provider="civitai",
                category=None,
                recommended_category=recommended_category,
                relative_subpath=name,
                lfs=False,
                sha=hashes.get("SHA256"),
                version_id=version_id,
                version_name=version_name,
                base_model=base_model or None,
                is_primary=is_primary,
                file_type=file_type or None,
                file_format=file_format or None,
            )
        )

    out.sort(key=lambda item: (not item.is_primary, item.name.lower()))
    return out


async def _inspect_civitai(
    target: RepoTarget,
    token: str | None,
    session: aiohttp.ClientSession,
) -> RepoInspectResult:
    host = target.civitai_host or "civitai.com"
    headers = build_auth_headers("civitai", token)

    if target.civitai_kind == "version" and target.civitai_version_id:
        api_url = f"https://{host}/api/v1/model-versions/{target.civitai_version_id}"
        async with session.get(api_url, headers=headers) as resp:
            if resp.status in (401, 403):
                raise RuntimeError(f"Civitai 访问受限 (HTTP {resp.status})，请配置 --safe-civitai-token。")
            if resp.status == 404:
                raise RuntimeError(f"未找到 Civitai 模型版本: {target.civitai_version_id} ({host})")
            if resp.status >= 400:
                body = await resp.text()
                raise RuntimeError(f"Civitai API 错误 (HTTP {resp.status}): {body[:200]}")
            ver_data = await resp.json()

        model_info = ver_data.get("model") if isinstance(ver_data.get("model"), dict) else {}
        model_name = str(model_info.get("name") or ver_data.get("name") or f"Version {target.civitai_version_id}")
        model_type = str(model_info.get("type") or "")
        recommended = _civitai_category_for_type(model_type)
        files = _extract_civitai_version_files(ver_data, host, recommended, query_filter=target.civitai_query)
        return RepoInspectResult(
            provider="civitai",
            repo_id=str(target.civitai_version_id),
            revision=str(ver_data.get("name") or target.civitai_version_id),
            endpoint=f"https://{host}",
            mode="civitai_version",
            files=files,
            categories=[recommended],
            warnings=[] if files else ["该 Civitai 版本未返回可下载文件。"],
            civitai_kind="version",
            civitai_host=host,
            model_name=model_name,
            model_type=model_type or None,
            recommended_category=recommended,
        )

    # Otherwise: Model page -> list all versions and their weights
    model_id = target.civitai_model_id or target.repo_id
    api_url = f"https://{host}/api/v1/models/{model_id}"
    async with session.get(api_url, headers=headers) as resp:
        if resp.status in (401, 403):
            raise RuntimeError(f"Civitai 访问受限 (HTTP {resp.status})，请配置 --safe-civitai-token。")
        if resp.status == 404:
            raise RuntimeError(f"未找到 Civitai 模型: {model_id} ({host})")
        if resp.status >= 400:
            body = await resp.text()
            raise RuntimeError(f"Civitai API 错误 (HTTP {resp.status}): {body[:200]}")
        model_data = await resp.json()

    model_name = str(model_data.get("name") or f"Model {model_id}")
    model_type = str(model_data.get("type") or "")
    recommended = _civitai_category_for_type(model_type)

    versions = model_data.get("modelVersions") if isinstance(model_data.get("modelVersions"), list) else []
    all_files: list[RepoFile] = []
    for ver_obj in versions:
        if isinstance(ver_obj, dict):
            all_files.extend(_extract_civitai_version_files(ver_obj, host, recommended))

    return RepoInspectResult(
        provider="civitai",
        repo_id=str(model_id),
        revision="all-versions",
        endpoint=f"https://{host}",
        mode="civitai_model",
        files=all_files,
        categories=[recommended],
        warnings=[] if all_files else ["该 Civitai 模型下暂无可下载的权重文件。"],
        civitai_kind="model",
        civitai_host=host,
        model_name=model_name,
        model_type=model_type or None,
        recommended_category=recommended,
    )


def build_git_clone_url(target: RepoTarget) -> str:
    if target.provider == "git":
        return target.repo_id
    if target.provider == "github":
        return f"https://github.com/{target.repo_id}.git"
    if target.provider == "modelscope":
        return f"{MODELSCOPE_HOST}/{target.repo_id}.git"
    if target.provider == "huggingface":
        ep = (target.endpoint or _resolve_hf_endpoint()).rstrip("/")
        return f"{ep}/{target.repo_id}.git"
    raise ValueError(f"平台 {target.provider} 不支持 Git 推送。")


async def extract_single_file_from_git(
    repo_url: str,
    revision: str,
    remote_path: str,
    dest_path: str,
    token: str | None = None,
) -> int:
    """Download a single file from a generic Git repository into dest_path using sparse checkout."""
    def _do_extract() -> int:
        with tempfile.TemporaryDirectory(prefix="scy_git_dl_") as tmpdir:
            with _git_askpass_env(token) as git_env:
                clone_args = ["clone", "--filter=blob:none", "--no-checkout", "--depth=1"]
                if revision and revision != "HEAD":
                    clone_args.extend(["--branch", revision])
                clone_args.extend([repo_url, tmpdir])
                res = _run_git_sync(clone_args, timeout=180, env_overrides=git_env)
                if res.returncode != 0:
                    raise RuntimeError(_redact_git_text(f"Git 拉取仓库失败: {(res.stderr or res.stdout).strip()[:300]}"))

                co_res = _run_git_sync(["checkout", "HEAD", "--", remote_path], cwd=tmpdir, timeout=600, env_overrides=git_env)
                if co_res.returncode != 0:
                    raise RuntimeError(_redact_git_text(f"Git 检出文件失败: {(co_res.stderr or co_res.stdout).strip()[:300]}"))

                src = os.path.join(tmpdir, *remote_path.split("/"))
                if not os.path.isfile(src):
                    raise FileNotFoundError(f"Git 仓库中未找到文件: {remote_path}")

                os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                shutil.copyfile(src, dest_path)
                return os.path.getsize(dest_path)

    return await asyncio.to_thread(_do_extract)


async def upload_file_to_repo(
    local_file_path: str,
    *,
    repo_input: str,
    provider: str = "auto",
    revision: str | None = None,
    endpoint: str | None = None,
    token: str | None = None,
    category: str,
    relative_subpath: str,
    commit_message: str | None = None,
) -> dict[str, Any]:
    """Upload a local weight file to scy_models/<category>/<relative_subpath> in the target repository."""
    if not os.path.isfile(local_file_path):
        raise FileNotFoundError(f"本地文件不存在: {local_file_path}")

    target = parse_repo_input(repo_input, provider=provider, revision=revision, endpoint=endpoint)
    if target.provider == "civitai":
        raise ValueError("Civitai 不支持作为主远程仓库执行一键上传。")

    eff_token = resolve_effective_token(target.provider, token)
    if not eff_token:
        raise RuntimeError(f"上传到 {target.provider} 需要配置对应平台的 Access Token 启动参数。")

    norm_cat = normalize_category(category)
    clean_sub = relative_subpath.replace("\\", "/").lstrip("/")
    remote_path = f"scy_models/{norm_cat}/{clean_sub}"
    msg = commit_message or f"Upload {clean_sub} to {remote_path} via Safe-ComfyUI"

    if target.provider == "huggingface":
        return await _upload_huggingface(local_file_path, target, eff_token, remote_path, msg)

    return await _upload_via_git_lfs(local_file_path, target, eff_token, remote_path, msg)


async def _upload_huggingface(
    local_file_path: str,
    target: RepoTarget,
    token: str,
    remote_path: str,
    commit_message: str,
) -> dict[str, Any]:
    def _do_upload() -> dict[str, Any]:
        from huggingface_hub import HfApi

        ep = (target.endpoint or _resolve_hf_endpoint()).rstrip("/")
        api = HfApi(endpoint=ep, token=token)
        info = api.upload_file(
            path_or_fileobj=local_file_path,
            path_in_repo=remote_path,
            repo_id=target.repo_id,
            repo_type="model",
            revision=target.revision or "main",
            commit_message=commit_message,
        )
        return {
            "provider": "huggingface",
            "repo_id": target.repo_id,
            "remote_path": remote_path,
            "commit_url": str(getattr(info, "commit_url", "") or ""),
        }

    return await asyncio.to_thread(_do_upload)


async def _upload_via_git_lfs(
    local_file_path: str,
    target: RepoTarget,
    token: str,
    remote_path: str,
    commit_message: str,
) -> dict[str, Any]:
    def _do_push() -> dict[str, Any]:
        clone_url = build_git_clone_url(target)
        with tempfile.TemporaryDirectory(prefix="scy_git_push_") as tmpdir:
            with _git_askpass_env(token) as git_env:
                clone_args = ["clone", "--filter=blob:none", "--no-checkout", "--depth=1"]
                if target.revision:
                    clone_args.extend(["--branch", target.revision])
                clone_args.extend([clone_url, tmpdir])
                res = _run_git_sync(clone_args, timeout=180, env_overrides=git_env)
                if res.returncode != 0:
                    raise RuntimeError(_redact_git_text(f"Git 克隆目标仓库失败: {(res.stderr or res.stdout).strip()[:300]}"))

                _run_git_sync(["config", "user.name", "Safe-ComfyUI"], cwd=tmpdir, timeout=30, env_overrides=git_env)
                _run_git_sync(["config", "user.email", "safe-comfyui@localhost"], cwd=tmpdir, timeout=30, env_overrides=git_env)

                ext = os.path.splitext(remote_path)[1].lower()
                if shutil.which("git-lfs") and ext:
                    _run_git_sync(["lfs", "install", "--local"], cwd=tmpdir, timeout=30, env_overrides=git_env)
                    _run_git_sync(["lfs", "track", f"*{ext}"], cwd=tmpdir, timeout=30, env_overrides=git_env)
                    if os.path.isfile(os.path.join(tmpdir, ".gitattributes")):
                        _run_git_sync(["add", ".gitattributes"], cwd=tmpdir, timeout=30, env_overrides=git_env)

                dest = os.path.join(tmpdir, *remote_path.split("/"))
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                shutil.copyfile(local_file_path, dest)

                add_res = _run_git_sync(["add", remote_path], cwd=tmpdir, timeout=180, env_overrides=git_env)
                if add_res.returncode != 0:
                    raise RuntimeError(_redact_git_text(f"Git add 失败: {add_res.stderr.strip()[:200]}"))

                commit_res = _run_git_sync(["commit", "-m", commit_message], cwd=tmpdir, timeout=180, env_overrides=git_env)
                if commit_res.returncode != 0:
                    err = (commit_res.stderr or commit_res.stdout).strip()
                    if "nothing to commit" not in err.lower():
                        raise RuntimeError(_redact_git_text(f"Git commit 失败: {err[:200]}"))

                push_res = _run_git_sync(["push", "origin", "HEAD"], cwd=tmpdir, timeout=1800, env_overrides=git_env)
                if push_res.returncode != 0:
                    raise RuntimeError(_redact_git_text(f"Git push 失败: {(push_res.stderr or push_res.stdout).strip()[:300]}"))

                return {
                    "provider": target.provider,
                    "repo_id": target.repo_id,
                    "remote_path": remote_path,
                    "commit_url": "",
                }

    return await asyncio.to_thread(_do_push)


def _clean_repo_subpath(raw_subpath: str) -> str:
    cleaned = (raw_subpath or "").replace("\\", "/").strip("/")
    if not cleaned:
        raise ValueError("远端模型相对路径不能为空")
    parts = cleaned.split("/")
    for part in parts:
        if not part or part in (".", "..") or "\x00" in part:
            raise ValueError(f"非法的远端路径片段: {part}")
    return "/".join(parts)


async def move_file_in_repo(
    *,
    repo_input: str,
    provider: str = "auto",
    revision: str | None = None,
    endpoint: str | None = None,
    token: str | None = None,
    src_category: str,
    src_relative_subpath: str,
    dst_category: str,
    dst_relative_subpath: str,
    overwrite: bool = False,
    commit_message: str | None = None,
) -> dict[str, Any]:
    """Move or rename a model file inside scy_models/ in the target remote repository."""
    target = parse_repo_input(repo_input, provider=provider, revision=revision, endpoint=endpoint)
    if target.provider == "civitai":
        raise ValueError("Civitai 不支持作为主远程仓库执行目录迁移。")

    eff_token = resolve_effective_token(target.provider, token)
    if not eff_token:
        raise RuntimeError(f"迁移 {target.provider} 仓库模型需要配置对应平台的 Access Token 启动参数。")

    clean_src_sub = _clean_repo_subpath(src_relative_subpath)
    clean_dst_sub = _clean_repo_subpath(dst_relative_subpath)
    norm_src_cat = normalize_category(src_category)
    norm_dst_cat = normalize_category(dst_category)

    src_remote = f"scy_models/{norm_src_cat}/{clean_src_sub}"
    dst_remote = f"scy_models/{norm_dst_cat}/{clean_dst_sub}"
    if src_remote == dst_remote:
        raise ValueError("远端源路径与目标路径完全相同，无需移动。")

    inspect_res = await inspect_repository(
        repo_input,
        provider=provider,
        mode="scy_models",
        revision=revision,
        endpoint=endpoint,
        token=eff_token,
    )
    src_entry = next((f for f in inspect_res.files if f.path == src_remote), None)
    if src_entry is None:
        raise FileNotFoundError(f"主远程仓库未找到源文件: {src_remote}")

    dst_entry = next((f for f in inspect_res.files if f.path == dst_remote), None)
    if dst_entry is not None and not overwrite:
        raise FileExistsError(f"主远程仓库目标路径已存在: {dst_remote}")

    msg = commit_message or f"Move {src_remote} to {dst_remote} via Safe-ComfyUI"
    if target.provider == "huggingface":
        return await _move_huggingface(target, eff_token, src_remote, dst_remote, overwrite, msg)

    return await _move_via_git_lfs(target, eff_token, src_remote, dst_remote, overwrite, msg)


async def _move_huggingface(
    target: RepoTarget,
    token: str,
    src_remote: str,
    dst_remote: str,
    overwrite: bool,
    commit_message: str,
) -> dict[str, Any]:
    def _do_move() -> dict[str, Any]:
        from huggingface_hub import CommitOperationCopy, CommitOperationDelete, HfApi

        ep = (target.endpoint or _resolve_hf_endpoint()).rstrip("/")
        api = HfApi(endpoint=ep, token=token)
        operations = [
            CommitOperationCopy(src_path_in_repo=src_remote, path_in_repo=dst_remote),
            CommitOperationDelete(path_in_repo=src_remote),
        ]
        try:
            info = api.create_commit(
                repo_id=target.repo_id,
                repo_type="model",
                revision=target.revision or "main",
                operations=operations,
                commit_message=commit_message,
            )
        except Exception as exc:
            err_text = _redact_git_text(str(exc))
            raise RuntimeError(
                f"HuggingFace 远端目录迁移失败（端点 {ep} 可能不支持 CommitOperationCopy 或权限不足）: {err_text}"
            ) from exc

        return {
            "provider": "huggingface",
            "repo_id": target.repo_id,
            "src_remote_path": src_remote,
            "dst_remote_path": dst_remote,
            "commit_url": str(getattr(info, "commit_url", "") or ""),
        }

    return await asyncio.to_thread(_do_move)


async def _move_via_git_lfs(
    target: RepoTarget,
    token: str,
    src_remote: str,
    dst_remote: str,
    overwrite: bool,
    commit_message: str,
) -> dict[str, Any]:
    def _do_move() -> dict[str, Any]:
        clone_url = build_git_clone_url(target)
        with tempfile.TemporaryDirectory(prefix="scy_git_move_") as tmpdir:
            with _git_askpass_env(token, extra_env={"GIT_LFS_SKIP_SMUDGE": "1"}) as git_env:
                clone_args = ["clone", "--filter=blob:none", "--no-checkout", "--depth=1"]
                if target.revision:
                    clone_args.extend(["--branch", target.revision])
                clone_args.extend([clone_url, tmpdir])
                res = _run_git_sync(clone_args, timeout=300, env_overrides=git_env)
                if res.returncode != 0:
                    raise RuntimeError(_redact_git_text(f"Git 克隆目标仓库失败: {(res.stderr or res.stdout).strip()[:300]}"))

                rt_res = _run_git_sync(["read-tree", "HEAD"], cwd=tmpdir, timeout=60, env_overrides=git_env)
                if rt_res.returncode != 0:
                    raise RuntimeError(_redact_git_text(f"Git 读取索引树失败: {(rt_res.stderr or rt_res.stdout).strip()[:200]}"))

                src_tree_res = _run_git_sync(["ls-tree", "HEAD", "--", src_remote], cwd=tmpdir, timeout=30, env_overrides=git_env)
                if src_tree_res.returncode != 0 or not src_tree_res.stdout.strip():
                    raise FileNotFoundError(f"Git 仓库未找到源文件: {src_remote}")

                dst_tree_res = _run_git_sync(["ls-tree", "HEAD", "--", dst_remote], cwd=tmpdir, timeout=30, env_overrides=git_env)
                dst_exists = dst_tree_res.returncode == 0 and bool(dst_tree_res.stdout.strip())
                if dst_exists and not overwrite:
                    raise FileExistsError(f"Git 仓库目标路径已存在: {dst_remote}")

                co_res = _run_git_sync(["checkout", "HEAD", "--", src_remote], cwd=tmpdir, timeout=180, env_overrides=git_env)
                if co_res.returncode != 0:
                    raise RuntimeError(_redact_git_text(f"Git 检出源文件失败: {(co_res.stderr or co_res.stdout).strip()[:200]}"))

                src_abs = os.path.join(tmpdir, *src_remote.split("/"))
                if not os.path.isfile(src_abs):
                    raise FileNotFoundError(f"Git 工作区未检出源文件: {src_remote}")

                if dst_exists and overwrite:
                    rm_res = _run_git_sync(["rm", "--cached", "-f", "--", dst_remote], cwd=tmpdir, timeout=60, env_overrides=git_env)
                    if rm_res.returncode != 0:
                        raise RuntimeError(_redact_git_text(f"Git 清理覆盖目标失败: {(rm_res.stderr or rm_res.stdout).strip()[:200]}"))

                dst_abs = os.path.join(tmpdir, *dst_remote.split("/"))
                os.makedirs(os.path.dirname(dst_abs), exist_ok=True)

                mv_res = _run_git_sync(["mv", src_remote, dst_remote], cwd=tmpdir, timeout=120, env_overrides=git_env)
                if mv_res.returncode != 0:
                    raise RuntimeError(_redact_git_text(f"Git mv 失败: {(mv_res.stderr or mv_res.stdout).strip()[:200]}"))

                _run_git_sync(["config", "user.name", "Safe-ComfyUI"], cwd=tmpdir, timeout=30, env_overrides=git_env)
                _run_git_sync(["config", "user.email", "safe-comfyui@localhost"], cwd=tmpdir, timeout=30, env_overrides=git_env)

                commit_res = _run_git_sync(["commit", "-m", commit_message], cwd=tmpdir, timeout=180, env_overrides=git_env)
                if commit_res.returncode != 0:
                    err = (commit_res.stderr or commit_res.stdout).strip()
                    if "nothing to commit" not in err.lower():
                        raise RuntimeError(_redact_git_text(f"Git commit 失败: {err[:200]}"))

                push_res = _run_git_sync(["push", "origin", "HEAD"], cwd=tmpdir, timeout=300, env_overrides=git_env)
                if push_res.returncode != 0:
                    raise RuntimeError(_redact_git_text(f"Git push 失败: {(push_res.stderr or push_res.stdout).strip()[:300]}"))

                return {
                    "provider": target.provider,
                    "repo_id": target.repo_id,
                    "src_remote_path": src_remote,
                    "dst_remote_path": dst_remote,
                    "commit_url": "",
                }

    return await asyncio.to_thread(_do_move)
