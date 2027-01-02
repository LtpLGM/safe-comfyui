"""Core hardening package for Safe-ComfyUI."""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
import sys
import threading
from typing import Any, Literal

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

__version__ = "1.1.0"


def get_comfyui_version() -> str:
    """Return the underlying upstream ComfyUI version string."""
    try:
        import comfyui_version

        return str(comfyui_version.__version__)
    except Exception:
        return "unknown"


def format_version_banner() -> str:
    """Format a human-readable banner showing both Safe-ComfyUI and upstream ComfyUI versions."""
    return f"Safe-ComfyUI {__version__} (ComfyUI {get_comfyui_version()})"

DEFAULT_SAFE_PASSPHRASE = "114514"
_STATIC_KDF_SALT = b"Safe-ComfyUI-static-salt-v1"
SCFS_KEY_DOMAIN = b"safe-comfyui-scfs-v1"
SCLG_KEY_DOMAIN = b"safe-comfyui-sclg-v1"

IOMode = Literal["encrypted", "memory"]


def derive_domain_key(passphrase: str | bytes | bytearray, domain: bytes) -> bytes:
    """Deterministically derive a 32-byte symmetric key for a given Safe-ComfyUI domain."""
    raw = passphrase.encode("utf-8") if isinstance(passphrase, str) else bytes(passphrase)
    if not raw:
        raise ValueError("Safe-ComfyUI passphrase cannot be empty")
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=_STATIC_KDF_SALT,
        info=domain,
    ).derive(raw)


@dataclass
class SafeModeConfig:
    enabled: bool = False
    io_mode: IOMode = "encrypted"
    memory_temp: bool = True
    strip_metadata: bool = False
    redact_prompts: bool = True
    enforce_https: bool = True
    encrypted_disk_log: bool = True
    store_passphrase: str = DEFAULT_SAFE_PASSPHRASE
    tls_dir: str | None = None
    weight_key_file: str | None = None
    hf_token: str | None = None
    hf_endpoint: str | None = None
    ms_token: str | None = None
    github_token: str | None = None
    git_token: str | None = None
    civitai_token: str | None = None
    primary_repo: str | None = None
    primary_repo_provider: str = "auto"
    primary_repo_revision: str | None = None
    download_concurrency: int = 3
    download_chunks: int = 6


_config_lock = threading.RLock()
_config = SafeModeConfig()


def get_config() -> SafeModeConfig:
    """Return a snapshot copy of the active SafeModeConfig."""
    with _config_lock:
        return replace(_config)


def is_safe_mode() -> bool:
    """Return True if Safe-ComfyUI hardening is currently active."""
    with _config_lock:
        return bool(_config.enabled)


def should_strip_metadata() -> bool:
    """Return True only when Safe Mode is active and metadata stripping is explicitly enabled."""
    with _config_lock:
        return bool(_config.enabled and _config.strip_metadata)


def _extract_attr(args: Any, *names: str, default: Any = None) -> tuple[bool, Any]:
    for name in names:
        if hasattr(args, name):
            val = getattr(args, name)
            if val is not None:
                return True, val
    return False, default


def configure(args: Any = None, **overrides: Any) -> SafeModeConfig:
    """Configure Safe-ComfyUI from parsed CLI args and/or keyword overrides."""
    global _config
    with _config_lock:
        cfg = replace(_config)

        if args is not None:
            if getattr(args, "disable_safe_mode", False):
                cfg.enabled = False
            elif getattr(args, "enable_safe_mode", False):
                cfg.enabled = True
            else:
                found, val = _extract_attr(args, "safe_mode")
                if found:
                    cfg.enabled = bool(val)

            found, val = _extract_attr(args, "safe_io_mode", "io_mode")
            if found:
                cfg.io_mode = val

            found, val = _extract_attr(args, "safe_memory_temp", "memory_temp")
            if found:
                cfg.memory_temp = bool(val)

            found, val = _extract_attr(args, "safe_strip_metadata", "strip_metadata")
            if found:
                cfg.strip_metadata = bool(val)

            found, val = _extract_attr(args, "safe_redact_prompts", "redact_prompts")
            if found:
                cfg.redact_prompts = bool(val)

            found, val = _extract_attr(args, "safe_enforce_https", "enforce_https")
            if found:
                cfg.enforce_https = bool(val)

            found, val = _extract_attr(args, "safe_encrypted_disk_log", "encrypted_disk_log")
            if found:
                cfg.encrypted_disk_log = bool(val)

            found, val = _extract_attr(args, "safe_store_key", "store_passphrase")
            if found and str(val):
                cfg.store_passphrase = str(val)

            found, val = _extract_attr(args, "safe_tls_dir", "tls_dir")
            if found:
                cfg.tls_dir = str(val)

            found, val = _extract_attr(args, "safe_weight_key_file", "weight_key_file")
            if found:
                cfg.weight_key_file = str(val)

            found, val = _extract_attr(args, "safe_hf_token", "hf_token")
            if found and str(val).strip():
                cfg.hf_token = str(val).strip()

            found, val = _extract_attr(args, "safe_hf_endpoint", "hf_endpoint")
            if found and str(val).strip():
                cfg.hf_endpoint = str(val).strip().rstrip("/")

            found, val = _extract_attr(args, "safe_ms_token", "ms_token")
            if found and str(val).strip():
                cfg.ms_token = str(val).strip()

            found, val = _extract_attr(args, "safe_github_token", "github_token")
            if found and str(val).strip():
                cfg.github_token = str(val).strip()

            found, val = _extract_attr(args, "safe_git_token", "git_token")
            if found and str(val).strip():
                cfg.git_token = str(val).strip()

            found, val = _extract_attr(args, "safe_civitai_token", "civitai_token")
            if found and str(val).strip():
                cfg.civitai_token = str(val).strip()

            found, val = _extract_attr(args, "safe_primary_repo", "primary_repo")
            if found and str(val).strip():
                cfg.primary_repo = str(val).strip()

            found, val = _extract_attr(args, "safe_primary_repo_provider", "primary_repo_provider")
            if found and str(val).strip():
                cfg.primary_repo_provider = str(val).strip().lower()

            found, val = _extract_attr(args, "safe_primary_repo_revision", "primary_repo_revision")
            if found and str(val).strip():
                cfg.primary_repo_revision = str(val).strip()

            found, val = _extract_attr(args, "safe_download_concurrency", "download_concurrency")
            if found:
                cfg.download_concurrency = int(val)

            found, val = _extract_attr(args, "safe_download_chunks", "download_chunks")
            if found:
                cfg.download_chunks = int(val)

        valid_fields = {
            "enabled",
            "io_mode",
            "memory_temp",
            "strip_metadata",
            "redact_prompts",
            "enforce_https",
            "encrypted_disk_log",
            "store_passphrase",
            "tls_dir",
            "weight_key_file",
            "hf_token",
            "hf_endpoint",
            "ms_token",
            "github_token",
            "git_token",
            "civitai_token",
            "primary_repo",
            "primary_repo_provider",
            "primary_repo_revision",
            "download_concurrency",
            "download_chunks",
        }
        for key, value in overrides.items():
            if key not in valid_fields:
                raise ValueError(f"Unknown SafeModeConfig field: {key}")
            setattr(cfg, key, value)

        if cfg.io_mode not in ("encrypted", "memory"):
            raise ValueError(f"Invalid io_mode '{cfg.io_mode}'; expected 'encrypted' or 'memory'")

        if cfg.download_concurrency < 1:
            raise ValueError("download_concurrency must be >= 1")
        if cfg.download_chunks < 1:
            raise ValueError("download_chunks must be >= 1")
        if cfg.primary_repo_provider not in ("auto", "huggingface", "modelscope", "github", "git"):
            raise ValueError(f"Invalid primary_repo_provider: {cfg.primary_repo_provider}")

        # Environment variable fallbacks when not explicitly passed via CLI/overrides
        if not cfg.hf_token:
            env_hf = os.environ.get("HF_TOKEN", "").strip()
            if env_hf:
                cfg.hf_token = env_hf
        if not cfg.hf_endpoint:
            env_ep = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
            if env_ep:
                cfg.hf_endpoint = env_ep
        if not cfg.ms_token:
            env_ms = os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
            if env_ms:
                cfg.ms_token = env_ms
        if not cfg.github_token:
            env_gh = os.environ.get("GITHUB_TOKEN", "").strip()
            if env_gh:
                cfg.github_token = env_gh
        if not cfg.civitai_token:
            env_civ = (os.environ.get("CIVITAI_API_KEY") or os.environ.get("CIVITAI_TOKEN") or "").strip()
            if env_civ:
                cfg.civitai_token = env_civ

        if cfg.weight_key_file:
            key_path = os.path.abspath(cfg.weight_key_file)
            if not os.path.isfile(key_path):
                raise FileNotFoundError(f"Weight key file not found: {key_path}")
            with open(key_path, "r", encoding="utf-8") as fh:
                secret_text = fh.read().rstrip("\r\n")
            if not secret_text:
                raise ValueError(f"Weight key file is empty: {key_path}")
            from . import senc_weights

            senc_weights.set_weight_passphrase(bytearray(secret_text.encode("utf-8")))

        _config = cfg
        from . import encrypted_store as _es_mod
        from . import redactor as _redactor_mod

        _es_mod.encrypted_store.set_passphrase(cfg.store_passphrase)
        for _secret in (cfg.hf_token, cfg.ms_token, cfg.github_token, cfg.git_token, cfg.civitai_token):
            if _secret:
                _redactor_mod.redactor.register_secret(_secret)
        return replace(_config)


def get_repo_token(provider: str) -> str | None:
    """Return the configured access token for a given model repository provider."""
    cfg = get_config()
    key = (provider or "").strip().lower()
    if key in ("hf", "huggingface"):
        return cfg.hf_token
    if key in ("ms", "modelscope"):
        return cfg.ms_token
    if key in ("gh", "github"):
        return cfg.github_token
    if key == "git":
        return cfg.git_token
    if key == "civitai":
        return cfg.civitai_token
    return None


def get_configured_token_flags() -> dict[str, bool]:
    """Return boolean flags indicating which providers have CLI/env tokens configured (never exposes secrets)."""
    cfg = get_config()
    return {
        "huggingface": bool(cfg.hf_token),
        "modelscope": bool(cfg.ms_token),
        "github": bool(cfg.github_token),
        "git": bool(cfg.git_token),
        "civitai": bool(cfg.civitai_token),
    }


def get_primary_repo_info() -> dict[str, Any]:
    """Return read-only metadata about the configured primary remote repository."""
    cfg = get_config()
    return {
        "configured": bool(cfg.primary_repo),
        "repo": cfg.primary_repo or "",
        "provider": cfg.primary_repo_provider,
        "revision": cfg.primary_repo_revision or "",
        "hf_endpoint": cfg.hf_endpoint or "",
    }


def reset_config() -> None:
    """Reset configuration and in-memory secrets/stores (primarily for tests)."""
    global _config
    with _config_lock:
        _config = SafeModeConfig()
        from . import encrypted_store, redactor, senc_weights

        redactor.redactor.clear()
        encrypted_store.encrypted_store.clear_memory()
        encrypted_store.encrypted_store.set_passphrase(DEFAULT_SAFE_PASSPHRASE)
        senc_weights.clear_weight_passphrase()

        vg_mod = sys.modules.get(f"{__name__}.vfs_guard")
        if vg_mod is None:
            try:
                from . import vfs_guard as vg_mod
            except ImportError:
                vg_mod = None
        if vg_mod is not None and hasattr(vg_mod, "reset_vfs_guard"):
            vg_mod.reset_vfs_guard()


__all__ = [
    "__version__",
    "get_comfyui_version",
    "format_version_banner",
    "DEFAULT_SAFE_PASSPHRASE",
    "SCFS_KEY_DOMAIN",
    "SCLG_KEY_DOMAIN",
    "derive_domain_key",
    "IOMode",
    "SafeModeConfig",
    "configure",
    "get_config",
    "is_safe_mode",
    "should_strip_metadata",
    "get_repo_token",
    "get_configured_token_flags",
    "get_primary_repo_info",
    "reset_config",
]
