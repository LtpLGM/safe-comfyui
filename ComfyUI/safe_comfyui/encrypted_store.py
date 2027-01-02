"""AEAD-encrypted & memory-backed file store (SCFS v1.0.0) and image metadata stripping."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import struct
import sys
import threading
import time
from typing import Any, Callable, Literal
import uuid

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from PIL import Image

from . import (
    DEFAULT_SAFE_PASSPHRASE,
    SCFS_KEY_DOMAIN,
    derive_domain_key,
    get_config,
    is_safe_mode,
    should_strip_metadata,
)

SCFS_MAGIC = b"SCFS"
SCFS_VERSION = (1, 0, 0)
SCFS_VERSION_BYTES = b"\x01\x00\x00"
SCFS_FLAGS_DEFAULT = 0x00
SCFS_PREFIX = SCFS_MAGIC + SCFS_VERSION_BYTES + bytes([SCFS_FLAGS_DEFAULT])  # 8 bytes
SCFS_NONCE_LEN = 12
SCFS_TAG_LEN = 16
SCFS_OVERHEAD = len(SCFS_PREFIX) + SCFS_NONCE_LEN + SCFS_TAG_LEN  # 36 bytes

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_STRIP_CHUNKS = frozenset({
    b"tEXt",
    b"iTXt",
    b"zTXt",
    b"eXIf",
    b"comf",
    b"caNv",
    b"mkBF",
    b"mkBS",
    b"mkBT",
    b"mkTS",
})

_SVG_METADATA_RE = re.compile(
    rb"<metadata\b[^>]*>.*?</metadata\s*>|<metadata\b[^>]*/\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
_SVG_COMMENT_RE = re.compile(rb"<!--.*?-->", flags=re.DOTALL)


_ORIG_OS_PATH_EXISTS = os.path.exists


@contextlib.contextmanager
def _vfs_bypass_ctx():
    """Enter vfs_guard_bypass() if safe_comfyui.vfs_guard is loaded, avoiding circular imports."""
    mod = sys.modules.get("safe_comfyui.vfs_guard")
    if mod is not None:
        bypass = getattr(mod, "vfs_guard_bypass", None)
        if bypass is not None:
            with bypass():
                yield
            return
    yield


@contextlib.contextmanager
def _vfs_staging_ctx(path: str):
    """Register an internal staging temp file with vfs_guard if loaded, avoiding circular imports."""
    mod = sys.modules.get("safe_comfyui.vfs_guard")
    reg = getattr(mod, "register_internal_staging", None) if mod is not None else None
    unreg = getattr(mod, "unregister_internal_staging", None) if mod is not None else None
    if reg is not None:
        reg(path)
    try:
        yield
    finally:
        if unreg is not None:
            unreg(path)


def is_scfs_data(data: bytes) -> bool:
    """Return True if raw bytes begin with a valid SCFS v1 header prefix."""
    return len(data) >= len(SCFS_PREFIX) + SCFS_NONCE_LEN + SCFS_TAG_LEN and data[:4] == SCFS_MAGIC


def is_scfs_file(path: str) -> bool:
    """Return True if the file at path starts with SCFS magic bytes."""
    try:
        with _vfs_bypass_ctx():
            with open(path, "rb") as fh:
                return fh.read(4) == SCFS_MAGIC
    except OSError:
        return False


def strip_image_metadata_bytes(raw_bytes: bytes, filename: str = "") -> bytes:
    """Strip prompt/workflow/EXIF/XMP/comment metadata from PNG, JPEG, WebP, or SVG bytes."""
    if not raw_bytes:
        return raw_bytes

    if raw_bytes.startswith(_PNG_SIGNATURE):
        return _strip_png_metadata(raw_bytes)

    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return _strip_webp_metadata(raw_bytes)

    if len(raw_bytes) >= 2 and raw_bytes[:2] == b"\xff\xd8":
        return _strip_jpeg_metadata(raw_bytes)

    lower_name = (filename or "").lower()
    head = raw_bytes[:1024].lstrip()
    if lower_name.endswith(".svg") or head.startswith(b"<svg") or (head.startswith(b"<?xml") and b"<svg" in raw_bytes[:4096].lower()):
        return _strip_svg_metadata(raw_bytes)

    return raw_bytes


def _strip_png_metadata(raw_bytes: bytes) -> bytes:
    pos = len(_PNG_SIGNATURE)
    n = len(raw_bytes)
    out = bytearray(_PNG_SIGNATURE)
    while pos + 12 <= n:
        chunk_len = struct.unpack(">I", raw_bytes[pos : pos + 4])[0]
        chunk_type = raw_bytes[pos + 4 : pos + 8]
        total_chunk = 12 + chunk_len
        if pos + total_chunk > n:
            return raw_bytes
        if chunk_type not in _PNG_STRIP_CHUNKS:
            out.extend(raw_bytes[pos : pos + total_chunk])
        pos += total_chunk
        if chunk_type == b"IEND":
            break
    if pos < n:
        # Corrupt or trailing bytes; if IEND wasn't reached cleanly keep original
        if out == bytearray(_PNG_SIGNATURE):
            return raw_bytes
    return bytes(out)


def _strip_webp_metadata(raw_bytes: bytes) -> bytes:
    n = len(raw_bytes)
    pos = 12
    chunks: list[tuple[bytes, bytes]] = []
    while pos + 8 <= n:
        fourcc = raw_bytes[pos : pos + 4]
        chunk_size = struct.unpack("<I", raw_bytes[pos + 4 : pos + 8])[0]
        data_start = pos + 8
        data_end = data_start + chunk_size
        if data_end > n:
            return raw_bytes
        payload = raw_bytes[data_start:data_end]
        padded_end = data_end + (chunk_size & 1)
        pos = min(n, padded_end)
        if fourcc in (b"EXIF", b"XMP "):
            continue
        if fourcc == b"VP8X" and len(payload) >= 1:
            flags = payload[0] & ~(0x08 | 0x04)  # Clear EXIF (0x08) and XMP (0x04) flags
            payload = bytes([flags]) + payload[1:]
        chunks.append((fourcc, payload))

    body = bytearray()
    for fourcc, payload in chunks:
        body.extend(fourcc)
        body.extend(struct.pack("<I", len(payload)))
        body.extend(payload)
        if len(payload) & 1:
            body.append(0)

    riff_size = 4 + len(body)
    return b"RIFF" + struct.pack("<I", riff_size) + b"WEBP" + bytes(body)


def _strip_jpeg_metadata(raw_bytes: bytes) -> bytes:
    n = len(raw_bytes)
    if n < 4 or raw_bytes[:2] != b"\xff\xd8":
        return raw_bytes
    out = bytearray(b"\xff\xd8")
    pos = 2
    while pos < n:
        if raw_bytes[pos] != 0xFF:
            return raw_bytes
        # Skip fill 0xFF bytes
        while pos < n and raw_bytes[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = raw_bytes[pos]
        pos += 1

        # Standalone markers without length
        if marker == 0xD9:  # EOI
            out.extend((0xFF, 0xD9))
            break
        if marker == 0x00 or (0xD0 <= marker <= 0xD7) or marker == 0x01:
            out.extend((0xFF, marker))
            continue

        if marker == 0xDA:  # SOS: copy marker + length + rest of entropy scan until EOI
            if pos + 2 > n:
                return raw_bytes
            seg_len = struct.unpack(">H", raw_bytes[pos : pos + 2])[0]
            if pos + seg_len > n:
                return raw_bytes
            out.extend((0xFF, marker))
            out.extend(raw_bytes[pos:])
            break

        if pos + 2 > n:
            return raw_bytes
        seg_len = struct.unpack(">H", raw_bytes[pos : pos + 2])[0]
        if seg_len < 2 or pos + seg_len > n:
            return raw_bytes

        # Strip APP1 (0xE1: EXIF/XMP), APP12 (0xEC), APP13 (0xED: IPTC), COM (0xFE)
        if marker in (0xE1, 0xEC, 0xED, 0xFE):
            pos += seg_len
            continue

        out.extend((0xFF, marker))
        out.extend(raw_bytes[pos : pos + seg_len])
        pos += seg_len

    return bytes(out)


def _strip_svg_metadata(raw_bytes: bytes) -> bytes:
    cleaned = _SVG_METADATA_RE.sub(b"", raw_bytes)
    cleaned = _SVG_COMMENT_RE.sub(b"", cleaned)
    return cleaned


class StoreKeyManager:
    """In-memory 256-bit key manager for SCFS store encryption (deterministic default for cross-restart persistence)."""

    def __init__(
        self,
        initial_key: bytes | bytearray | None = None,
        *,
        passphrase: str | bytes | bytearray | None = None,
    ) -> None:
        self._lock = threading.Lock()
        if initial_key is not None:
            if len(initial_key) != 32:
                raise ValueError("SCFS master key must be exactly 32 bytes")
            self._key = bytearray(initial_key)
        else:
            secret = DEFAULT_SAFE_PASSPHRASE if passphrase is None else passphrase
            self._key = bytearray(derive_domain_key(secret, SCFS_KEY_DOMAIN))

    def get_aead(self) -> ChaCha20Poly1305:
        with self._lock:
            if len(self._key) != 32:
                self._key = bytearray(derive_domain_key(DEFAULT_SAFE_PASSPHRASE, SCFS_KEY_DOMAIN))
            return ChaCha20Poly1305(bytes(self._key))

    def set_key(self, key: bytes | bytearray) -> None:
        if len(key) != 32:
            raise ValueError("SCFS master key must be exactly 32 bytes")
        with self._lock:
            self._wipe_locked()
            self._key = bytearray(key)

    def set_passphrase(self, passphrase: str | bytes | bytearray) -> None:
        derived = derive_domain_key(passphrase, SCFS_KEY_DOMAIN)
        self.set_key(derived)

    def rotate(self) -> None:
        with self._lock:
            self._wipe_locked()
            self._key = bytearray(os.urandom(32))

    def _wipe_locked(self) -> None:
        for i in range(len(self._key)):
            self._key[i] = 0

    def wipe(self) -> None:
        with self._lock:
            self._wipe_locked()
            self._key = bytearray()


def _strip_win_extended_prefix(p: str) -> str:
    if p[:8].lower() == "\\\\?\\unc\\":
        return "\\\\" + p[8:]
    if p.startswith("\\\\?\\"):
        return p[4:]
    return p


def _normalize_path(path: os.PathLike | str) -> str:
    p = _strip_win_extended_prefix(os.fsdecode(os.fspath(path)))
    abs_p = os.path.abspath(p)
    try:
        if _ORIG_OS_PATH_EXISTS(abs_p):
            resolved = os.path.realpath(abs_p)
        else:
            tail: list[str] = []
            cur = abs_p
            while cur:
                parent, name = os.path.split(cur)
                if not name or parent == cur:
                    break
                tail.append(name)
                cur = parent
                if _ORIG_OS_PATH_EXISTS(cur):
                    break
            real_cur = os.path.realpath(cur) if cur else abs_p
            resolved = os.path.join(real_cur, *reversed(tail)) if tail else real_cur
    except (OSError, ValueError):
        resolved = abs_p
    resolved = _strip_win_extended_prefix(resolved)
    return os.path.normcase(resolved)


class EncryptedFileStore:
    """Dual-backend (SCFS AEAD disk / pure RAM) store with memory-temp enforcement."""

    def __init__(
        self,
        key_manager: StoreKeyManager | None = None,
        *,
        mode: Literal["encrypted", "memory"] | None = None,
        memory_temp: bool | None = None,
    ) -> None:
        self._key_manager = key_manager or StoreKeyManager()
        self._mode_override = mode
        self._memory_temp_override = memory_temp
        self._lock = threading.RLock()
        # norm_path -> (orig_basename, scfs_envelope_bytes, mtime_ns_int)
        self._mem_blobs: dict[str, tuple[str, bytes, int]] = {}
        # norm_dir -> orig_dirname
        self._mem_dirs: dict[str, str] = {}
        # Normalized directory prefixes that ALWAYS stay in RAM when memory_temp is True
        self._memory_prefixes: list[str] = []
        # Normalized protected directories managed by the encrypted store (writes are encrypted; reads accept both SCFS and imported plaintext)
        self._protected_dirs: list[str] = []

    def _effective_mode(self) -> Literal["encrypted", "memory"]:
        if self._mode_override is not None:
            return self._mode_override
        return get_config().io_mode

    def _effective_memory_temp(self) -> bool:
        if self._memory_temp_override is not None:
            return self._memory_temp_override
        return get_config().memory_temp

    @staticmethod
    def _is_within_prefix(norm_path: str, norm_prefix: str) -> bool:
        if norm_path == norm_prefix:
            return True
        prefix_slash = norm_prefix if norm_prefix.endswith(os.sep) else norm_prefix + os.sep
        return norm_path.startswith(prefix_slash)

    def _is_memory_path_locked(self, norm_path: str) -> bool:
        if self._effective_mode() == "memory":
            return True
        if self._effective_memory_temp():
            for prefix in self._memory_prefixes:
                if self._is_within_prefix(norm_path, prefix):
                    return True
        return False

    def _is_protected_path_locked(self, norm_path: str) -> bool:
        for prefix in self._protected_dirs:
            if self._is_within_prefix(norm_path, prefix):
                return True
        return False

    def register_memory_prefix(self, dir_path: os.PathLike | str) -> None:
        norm = _normalize_path(dir_path)
        with self._lock:
            if norm not in self._memory_prefixes:
                self._memory_prefixes.append(norm)

    def register_protected_dir(self, dir_path: os.PathLike | str) -> None:
        norm = _normalize_path(dir_path)
        with self._lock:
            if norm not in self._protected_dirs:
                self._protected_dirs.append(norm)

    def clear_memory(self) -> None:
        with self._lock:
            self._mem_blobs.clear()
            self._mem_dirs.clear()

    def set_passphrase(self, passphrase: str | bytes | bytearray) -> None:
        self._key_manager.set_passphrase(passphrase)

    def encrypt_bytes(self, data: bytes) -> bytes:
        """Encrypt plaintext bytes into an SCFS v1.0.0 ChaCha20-Poly1305 envelope."""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(f"Expected bytes-like object, got {type(data).__name__}")
        nonce = os.urandom(SCFS_NONCE_LEN)
        aead = self._key_manager.get_aead()
        ct = aead.encrypt(nonce, bytes(data), SCFS_PREFIX)
        return SCFS_PREFIX + nonce + ct

    def decrypt_bytes(self, envelope: bytes) -> bytes:
        """Verify and decrypt an SCFS v1.0.0 envelope."""
        if len(envelope) < SCFS_OVERHEAD:
            raise ValueError("Invalid SCFS envelope: data too short")
        if envelope[:4] != SCFS_MAGIC:
            raise ValueError("Invalid SCFS envelope: bad magic")
        version = tuple(envelope[4:7])
        if version != SCFS_VERSION:
            raise ValueError(f"Unsupported SCFS version: {version}")
        header = envelope[: len(SCFS_PREFIX)]
        nonce = envelope[len(SCFS_PREFIX) : len(SCFS_PREFIX) + SCFS_NONCE_LEN]
        ct = envelope[len(SCFS_PREFIX) + SCFS_NONCE_LEN :]
        aead = self._key_manager.get_aead()
        try:
            return aead.decrypt(nonce, ct, header)
        except InvalidTag as exc:
            raise ValueError("SCFS authentication failed: file corrupted or wrong key") from exc

    def _ensure_mem_parents_locked(self, orig_abs_path: str) -> None:
        parent = os.path.dirname(orig_abs_path)
        while parent and parent != os.path.dirname(parent):
            norm_parent = _normalize_path(parent)
            if norm_parent not in self._mem_dirs:
                self._mem_dirs[norm_parent] = os.path.basename(parent)
            if os.path.isdir(parent):
                break
            parent = os.path.dirname(parent)

    def write_bytes(
        self,
        path: os.PathLike | str,
        data: bytes,
        *,
        force_memory: bool = False,
    ) -> None:
        """Encrypt in memory first, then store in RAM or write SCFS ciphertext atomically."""
        orig_abs = os.path.abspath(os.fspath(path))
        norm = _normalize_path(orig_abs)
        envelope = self.encrypt_bytes(data)

        with self._lock:
            if force_memory or self._is_memory_path_locked(norm):
                self._ensure_mem_parents_locked(orig_abs)
                self._mem_blobs[norm] = (os.path.basename(orig_abs), envelope, time.time_ns())
                return
            self._mem_blobs.pop(norm, None)

        with _vfs_bypass_ctx():
            parent = os.path.dirname(orig_abs)
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp_path = f"{orig_abs}.{uuid.uuid4().hex}.scfs.tmp"
            with _vfs_staging_ctx(tmp_path):
                try:
                    with open(tmp_path, "wb") as fh:
                        fh.write(envelope)
                        fh.flush()
                    os.replace(tmp_path, orig_abs)
                except Exception:
                    try:
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)
                    except OSError:
                        pass
                    raise

    def read_bytes(
        self,
        path: os.PathLike | str,
        *,
        allow_plaintext: bool | None = None,
    ) -> bytes:
        """Read and decrypt bytes from RAM store or disk (supports both SCFS ciphertext and plaintext)."""
        orig_abs = os.path.abspath(os.fspath(path))
        norm = _normalize_path(orig_abs)

        with self._lock:
            mem_entry = self._mem_blobs.get(norm)
            if mem_entry is not None:
                return self.decrypt_bytes(mem_entry[1])

        with _vfs_bypass_ctx():
            with open(orig_abs, "rb") as fh:
                raw = fh.read()

        if len(raw) >= 4 and raw[:4] == SCFS_MAGIC:
            return self.decrypt_bytes(raw)

        if allow_plaintext is False:
            raise ValueError(f"Refusing to read unencrypted file: {orig_abs}")
        return raw

    def is_in_memory(self, path: os.PathLike | str) -> bool:
        """Return True if path currently resides in the in-memory encrypted blob store."""
        norm = _normalize_path(path)
        with self._lock:
            return norm in self._mem_blobs

    def is_protected_path(self, path: os.PathLike | str) -> bool:
        """Return True if path lies inside any registered protected directory."""
        norm = _normalize_path(path)
        with self._lock:
            return self._is_protected_path_locked(norm)

    def exists(self, path: os.PathLike | str) -> bool:
        orig_abs = os.path.abspath(os.fspath(path))
        norm = _normalize_path(orig_abs)
        with self._lock:
            if norm in self._mem_blobs or norm in self._mem_dirs:
                return True
        return os.path.exists(orig_abs)

    def isfile(self, path: os.PathLike | str) -> bool:
        orig_abs = os.path.abspath(os.fspath(path))
        norm = _normalize_path(orig_abs)
        with self._lock:
            if norm in self._mem_blobs:
                return True
            if norm in self._mem_dirs:
                return False
        return os.path.isfile(orig_abs)

    def isdir(self, path: os.PathLike | str) -> bool:
        orig_abs = os.path.abspath(os.fspath(path))
        norm = _normalize_path(orig_abs)
        with self._lock:
            if norm in self._mem_dirs:
                return True
            if norm in self._mem_blobs:
                return False
        return os.path.isdir(orig_abs)

    def getsize(self, path: os.PathLike | str) -> int:
        orig_abs = os.path.abspath(os.fspath(path))
        norm = _normalize_path(orig_abs)
        with self._lock:
            mem_entry = self._mem_blobs.get(norm)
            if mem_entry is not None:
                return max(0, len(mem_entry[1]) - SCFS_OVERHEAD)

        size = os.path.getsize(orig_abs)
        if is_scfs_file(orig_abs):
            return max(0, size - SCFS_OVERHEAD)
        return size

    def getmtime_ns(self, path: os.PathLike | str) -> int:
        orig_abs = os.path.abspath(os.fspath(path))
        norm = _normalize_path(orig_abs)
        with self._lock:
            mem_entry = self._mem_blobs.get(norm)
            if mem_entry is not None:
                return mem_entry[2]
            if norm in self._mem_dirs:
                return time.time_ns()
        return os.stat(orig_abs, follow_symlinks=True).st_mtime_ns

    def getmtime(self, path: os.PathLike | str) -> float:
        orig_abs = os.path.abspath(os.fspath(path))
        norm = _normalize_path(orig_abs)
        with self._lock:
            mem_entry = self._mem_blobs.get(norm)
            if mem_entry is not None:
                return mem_entry[2] / 1_000_000_000
            if norm in self._mem_dirs:
                return time.time()
        return os.path.getmtime(orig_abs)

    def listdir(self, dir_path: os.PathLike | str) -> list[str]:
        orig_abs = os.path.abspath(os.fspath(dir_path))
        norm_dir = _normalize_path(orig_abs)
        dir_prefix = norm_dir if norm_dir.endswith(os.sep) else norm_dir + os.sep
        seen: dict[str, str] = {}
        exists_in_mem = False

        with self._lock:
            if norm_dir in self._mem_dirs:
                exists_in_mem = True
            for norm_path, (orig_name, _, _) in self._mem_blobs.items():
                if norm_path.startswith(dir_prefix):
                    rel = norm_path[len(dir_prefix) :]
                    if rel and os.sep not in rel:
                        seen.setdefault(rel, orig_name)
                        exists_in_mem = True
            for sub_norm, orig_name in self._mem_dirs.items():
                if sub_norm.startswith(dir_prefix):
                    rel = sub_norm[len(dir_prefix) :]
                    if rel and os.sep not in rel:
                        seen.setdefault(rel, orig_name)
                        exists_in_mem = True

        disk_exists = os.path.isdir(orig_abs)
        if disk_exists:
            for entry in os.listdir(orig_abs):
                if entry.endswith(".scfs.tmp"):
                    continue
                seen.setdefault(os.path.normcase(entry), entry)
        elif not exists_in_mem:
            raise FileNotFoundError(f"Directory not found: {orig_abs}")

        return list(seen.values())

    def scandir_names(self, dir_path: os.PathLike | str, *, files_only: bool = False) -> list[str]:
        """Return sorted entry names (RAM + disk), skipping internal .scfs.tmp files."""
        orig_abs = os.path.abspath(os.fspath(dir_path))
        if not self.exists(orig_abs):
            return []
        if not files_only:
            return sorted(self.listdir(orig_abs))

        names: list[str] = []
        for name in self.listdir(orig_abs):
            if self.isfile(os.path.join(orig_abs, name)):
                names.append(name)
        return sorted(names)

    def remove(self, path: os.PathLike | str) -> None:
        orig_abs = os.path.abspath(os.fspath(path))
        norm = _normalize_path(orig_abs)
        removed = False
        with self._lock:
            if norm in self._mem_blobs:
                del self._mem_blobs[norm]
                removed = True
        with _vfs_bypass_ctx():
            if os.path.exists(orig_abs):
                os.remove(orig_abs)
                removed = True
        if not removed:
            raise FileNotFoundError(f"File not found: {orig_abs}")

    def makedirs(
        self,
        dir_path: os.PathLike | str,
        exist_ok: bool = True,
        *,
        force_memory: bool = False,
    ) -> None:
        orig_abs = os.path.abspath(os.fspath(dir_path))
        norm = _normalize_path(orig_abs)
        with self._lock:
            if force_memory or self._is_memory_path_locked(norm):
                if not exist_ok and norm in self._mem_dirs:
                    raise FileExistsError(f"Virtual directory already exists: {orig_abs}")
                self._ensure_mem_parents_locked(os.path.join(orig_abs, "_placeholder"))
                self._mem_dirs[norm] = os.path.basename(orig_abs)
                return
        with _vfs_bypass_ctx():
            os.makedirs(orig_abs, exist_ok=exist_ok)

    def move(self, src: os.PathLike | str, dst: os.PathLike | str) -> None:
        data = self.read_bytes(src, allow_plaintext=True)
        self.write_bytes(dst, data)
        if _normalize_path(src) != _normalize_path(dst):
            self.remove(src)

    def hash_matches(
        self,
        path: os.PathLike | str,
        raw_bytes: bytes,
        hasher_fn: Callable[[bytes], Any] | None = None,
    ) -> bool:
        if not self.isfile(path):
            return False
        if hasher_fn is None:
            hasher_fn = lambda b: hashlib.sha256(b).hexdigest()
        try:
            existing = self.read_bytes(path)
        except Exception:
            return False
        return hasher_fn(existing) == hasher_fn(raw_bytes)

    def save_pil_image(
        self,
        img: Image.Image,
        path: os.PathLike | str,
        format: str = "PNG",
        **save_kwargs: Any,
    ) -> None:
        """Encode PIL image in RAM (stripping metadata only if configured), then write encrypted/memory bytes."""
        kwargs = dict(save_kwargs)
        strip = should_strip_metadata()
        if strip:
            fmt_upper = (format or "PNG").upper()
            kwargs.pop("pnginfo", None)
            kwargs.pop("exif", None)
            if fmt_upper == "PNG":
                kwargs["pnginfo"] = None
            elif fmt_upper in ("JPEG", "JPG", "WEBP"):
                kwargs["exif"] = b""

        buf = io.BytesIO()
        img.save(buf, format=format, **kwargs)
        raw_bytes = buf.getvalue()
        if strip:
            raw_bytes = strip_image_metadata_bytes(raw_bytes, os.fspath(path))
        self.write_bytes(path, raw_bytes)

    def open_pil_image(self, path: os.PathLike | str) -> Image.Image:
        """Read decrypted image bytes in RAM and eagerly decode with PIL."""
        raw = self.read_bytes(path)
        img = Image.open(io.BytesIO(raw))
        img.load()
        return img

    def write_text(self, path: os.PathLike | str, text: str, encoding: str = "utf-8") -> None:
        self.write_bytes(path, text.encode(encoding))

    def read_text(self, path: os.PathLike | str, encoding: str = "utf-8") -> str:
        return self.read_bytes(path).decode(encoding)

    def write_json(self, path: os.PathLike | str, obj: Any, **json_kwargs: Any) -> None:
        self.write_text(path, json.dumps(obj, **json_kwargs))

    def read_json(self, path: os.PathLike | str) -> Any:
        return json.loads(self.read_text(path))


encrypted_store = EncryptedFileStore()


def encrypt_file_scfs(
    src: os.PathLike | str,
    dst: os.PathLike | str | None = None,
    *,
    passphrase: str | bytes | bytearray = DEFAULT_SAFE_PASSPHRASE,
) -> bool:
    """Encrypt a plaintext file into SCFS v1.0.0 format. Returns False if already SCFS."""
    src_abs = os.path.abspath(os.fspath(src))
    dst_abs = os.path.abspath(os.fspath(dst)) if dst is not None else src_abs
    with _vfs_bypass_ctx():
        with open(src_abs, "rb") as fh:
            raw = fh.read()
        if is_scfs_data(raw):
            return False
        store = EncryptedFileStore(StoreKeyManager(passphrase=passphrase), mode="encrypted", memory_temp=False)
        envelope = store.encrypt_bytes(raw)
        parent = os.path.dirname(dst_abs)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{dst_abs}.{uuid.uuid4().hex}.scfs.tmp"
        with _vfs_staging_ctx(tmp_path):
            try:
                with open(tmp_path, "wb") as fh:
                    fh.write(envelope)
                    fh.flush()
                os.replace(tmp_path, dst_abs)
            except Exception:
                try:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                except OSError:
                    pass
                raise
        return True


def decrypt_file_scfs(
    src: os.PathLike | str,
    dst: os.PathLike | str | None = None,
    *,
    passphrase: str | bytes | bytearray = DEFAULT_SAFE_PASSPHRASE,
) -> bool:
    """Decrypt an SCFS v1.0.0 file to plaintext. Returns False if not SCFS."""
    src_abs = os.path.abspath(os.fspath(src))
    dst_abs = os.path.abspath(os.fspath(dst)) if dst is not None else src_abs
    with _vfs_bypass_ctx():
        with open(src_abs, "rb") as fh:
            raw = fh.read()
        if not is_scfs_data(raw):
            return False
        store = EncryptedFileStore(StoreKeyManager(passphrase=passphrase), mode="encrypted", memory_temp=False)
        plain = store.decrypt_bytes(raw)
        parent = os.path.dirname(dst_abs)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{dst_abs}.{uuid.uuid4().hex}.plain.tmp"
        try:
            with open(tmp_path, "wb") as fh:
                fh.write(plain)
                fh.flush()
            os.replace(tmp_path, dst_abs)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            raise
        return True


__all__ = [
    "SCFS_MAGIC",
    "SCFS_VERSION",
    "SCFS_OVERHEAD",
    "StoreKeyManager",
    "EncryptedFileStore",
    "encrypted_store",
    "is_scfs_data",
    "is_scfs_file",
    "encrypt_file_scfs",
    "decrypt_file_scfs",
    "strip_image_metadata_bytes",
]
