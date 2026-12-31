"""Framed AEAD-encrypted disk log format (SCLG v1.0.0) and logging handler."""

from __future__ import annotations

import logging
import os
import struct
import threading
import uuid

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

from . import (
    DEFAULT_SAFE_PASSPHRASE,
    SCLG_KEY_DOMAIN,
    derive_domain_key,
    get_config,
)

SCLG_MAGIC = b"SCLG"
SCLG_VERSION = (1, 0, 0)
SCLG_VERSION_BYTES = b"\x01\x00\x00"
SCLG_FLAGS_DEFAULT = 0x00
SCLG_PREFIX = SCLG_MAGIC + SCLG_VERSION_BYTES + bytes([SCLG_FLAGS_DEFAULT])  # 8 bytes
SCLG_NONCE_LEN = 12
SCLG_TAG_LEN = 16
_FRAME_LEN_STRUCT = struct.Struct(">I")


def is_sclg_data(data: bytes) -> bool:
    """Return True if raw bytes begin with a valid SCLG v1 header prefix."""
    return len(data) >= len(SCLG_PREFIX) and data[:4] == SCLG_MAGIC


def is_sclg_file(path: os.PathLike | str) -> bool:
    """Return True if the file at path begins with SCLG magic bytes."""
    try:
        with open(os.fspath(path), "rb") as fh:
            return fh.read(4) == SCLG_MAGIC
    except OSError:
        return False


def _make_log_aead(passphrase: str | bytes | bytearray | None = None) -> ChaCha20Poly1305:
    secret = get_config().store_passphrase if passphrase is None else passphrase
    if not secret:
        secret = DEFAULT_SAFE_PASSPHRASE
    return ChaCha20Poly1305(derive_domain_key(secret, SCLG_KEY_DOMAIN))


def encrypt_log_frame(
    payload: bytes,
    *,
    aead: ChaCha20Poly1305 | None = None,
    passphrase: str | bytes | bytearray | None = None,
) -> bytes:
    """Encrypt a single log payload into a length-prefixed SCLG v1.0.0 frame."""
    cipher = aead or _make_log_aead(passphrase)
    nonce = os.urandom(SCLG_NONCE_LEN)
    ct = cipher.encrypt(nonce, payload, SCLG_PREFIX)
    body = nonce + ct
    return _FRAME_LEN_STRUCT.pack(len(body)) + body


def decrypt_log_bytes(
    raw: bytes,
    *,
    passphrase: str | bytes | bytearray = DEFAULT_SAFE_PASSPHRASE,
) -> bytes:
    """Decrypt an entire SCLG v1.0.0 framed log buffer back into UTF-8 plaintext bytes."""
    if len(raw) < len(SCLG_PREFIX) or raw[:4] != SCLG_MAGIC:
        raise ValueError("Invalid SCLG log file: bad magic")
    version = tuple(raw[4:7])
    if version != SCLG_VERSION:
        raise ValueError(f"Unsupported SCLG log version: {version}")
    header = raw[: len(SCLG_PREFIX)]
    cipher = _make_log_aead(passphrase)

    pos = len(SCLG_PREFIX)
    total = len(raw)
    out = bytearray()
    while pos < total:
        if pos + _FRAME_LEN_STRUCT.size > total:
            raise ValueError("Truncated SCLG frame header")
        (frame_len,) = _FRAME_LEN_STRUCT.unpack(raw[pos : pos + _FRAME_LEN_STRUCT.size])
        pos += _FRAME_LEN_STRUCT.size
        if frame_len < SCLG_NONCE_LEN + SCLG_TAG_LEN or pos + frame_len > total:
            raise ValueError("Truncated or invalid SCLG frame body")
        nonce = raw[pos : pos + SCLG_NONCE_LEN]
        ct = raw[pos + SCLG_NONCE_LEN : pos + frame_len]
        pos += frame_len
        try:
            out.extend(cipher.decrypt(nonce, ct, header))
        except InvalidTag as exc:
            raise ValueError("SCLG log authentication failed: corrupted frame or wrong key") from exc
    return bytes(out)


def decrypt_log_file(
    src: os.PathLike | str,
    dst: os.PathLike | str | None = None,
    *,
    passphrase: str | bytes | bytearray = DEFAULT_SAFE_PASSPHRASE,
) -> bool:
    """Decrypt an SCLG v1.0.0 log file to plaintext. Returns False if not SCLG."""
    src_abs = os.path.abspath(os.fspath(src))
    dst_abs = os.path.abspath(os.fspath(dst)) if dst is not None else src_abs
    with open(src_abs, "rb") as fh:
        raw = fh.read()
    if not is_sclg_data(raw):
        return False
    plain = decrypt_log_bytes(raw, passphrase=passphrase)
    parent = os.path.dirname(dst_abs)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{dst_abs}.{uuid.uuid4().hex}.log.tmp"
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


class EncryptedLogFileHandler(logging.Handler):
    """Logging handler that persists full unredacted logs to disk as SCLG AEAD ciphertext."""

    def __init__(
        self,
        filename: os.PathLike | str,
        *,
        passphrase: str | bytes | bytearray | None = None,
        encoding: str = "utf-8",
    ) -> None:
        super().__init__()
        self.baseFilename = os.path.abspath(os.fspath(filename))
        self.encoding = encoding
        self._passphrase_override = passphrase
        self._io_lock = threading.Lock()
        self._stream = None
        self._open_stream_locked()

    def _open_stream_locked(self) -> None:
        parent = os.path.dirname(self.baseFilename)
        if parent:
            os.makedirs(parent, exist_ok=True)
        need_header = True
        mode = "ab"
        if os.path.isfile(self.baseFilename) and os.path.getsize(self.baseFilename) > 0:
            if is_sclg_file(self.baseFilename):
                need_header = False
            else:
                # Never append encrypted frames onto an old plaintext log file
                mode = "wb"
                need_header = True
        self._stream = open(self.baseFilename, mode)
        if need_header:
            self._stream.write(SCLG_PREFIX)
            self._stream.flush()

    def write_raw_text(self, text: str) -> None:
        """Encrypt and append a raw text chunk directly as an SCLG frame."""
        if not text:
            return
        payload = text.encode(self.encoding, errors="replace")
        frame = encrypt_log_frame(payload, passphrase=self._passphrase_override)
        with self._io_lock:
            if self._stream is None or self._stream.closed:
                self._open_stream_locked()
            self._stream.write(frame)
            self._stream.flush()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            if not msg.endswith("\n"):
                msg += "\n"
            self.write_raw_text(msg)
        except Exception:
            self.handleError(record)

    def flush(self) -> None:
        with self._io_lock:
            if self._stream is not None and not self._stream.closed:
                self._stream.flush()

    def close(self) -> None:
        with self._io_lock:
            try:
                if self._stream is not None and not self._stream.closed:
                    self._stream.flush()
                    self._stream.close()
            finally:
                self._stream = None
        super().close()


__all__ = [
    "SCLG_MAGIC",
    "SCLG_VERSION",
    "SCLG_PREFIX",
    "is_sclg_data",
    "is_sclg_file",
    "encrypt_log_frame",
    "decrypt_log_bytes",
    "decrypt_log_file",
    "EncryptedLogFileHandler",
]
