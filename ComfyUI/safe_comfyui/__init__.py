"""Core hardening package for Safe-ComfyUI."""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
import threading
from typing import Any, Literal

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

__version__ = "0.3.0"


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
        }
        for key, value in overrides.items():
            if key not in valid_fields:
                raise ValueError(f"Unknown SafeModeConfig field: {key}")
            setattr(cfg, key, value)

        if cfg.io_mode not in ("encrypted", "memory"):
            raise ValueError(f"Invalid io_mode '{cfg.io_mode}'; expected 'encrypted' or 'memory'")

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

        _es_mod.encrypted_store.set_passphrase(cfg.store_passphrase)
        return replace(_config)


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
    "reset_config",
]
