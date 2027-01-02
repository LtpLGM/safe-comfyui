"""Encrypted model weight container format (SENC v1.0.0) and CLI."""

from __future__ import annotations

import argparse
import ctypes
import getpass
import hashlib
import io
import json
import os
import secrets
import struct
import sys
import threading
from typing import Any, Callable
import uuid

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
import safetensors
import safetensors.torch
import torch

__format_version__ = "1.0.0"

SENC_MAGIC = b"SENC"
SENC_VERSION = (1, 0, 0)
GGUF_MAGIC = b"GGUF"
GGUF_CHUNK_SIZE = 16 * 1024 * 1024  # 16 MiB shuffled AEAD chunks for GGUF containers
DEFAULT_WEIGHT_PASSPHRASE = "114514"
KDF_SCRYPT = 1
KDF_RAW_32B = 2

_HEADER_PREFIX_STRUCT = struct.Struct("<4s8B")  # 12 bytes
_HEADER_STRUCT = struct.Struct("<4s8B32s12s48s12sQ")  # 124 bytes

_ALLOWED_DTYPES: dict[str, torch.dtype] = {}
for _name in (
    "float32",
    "float16",
    "bfloat16",
    "float64",
    "int8",
    "uint8",
    "int16",
    "int32",
    "int64",
    "bool",
    "float8_e4m3fn",
    "float8_e5m2",
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
    "float8_e8m0fnu",
    "complex64",
    "complex128",
):
    _dt = getattr(torch, _name, None)
    if isinstance(_dt, torch.dtype):
        _ALLOWED_DTYPES[_name] = _dt

_passphrase_lock = threading.Lock()
_weight_passphrase: bytearray | None = None
_key_provider: Callable[[str | None], bytes | str | bytearray | None] | None = None


def set_weight_passphrase(secret: str | bytes | bytearray) -> None:
    """Register the weight decryption/encryption passphrase in process memory."""
    global _weight_passphrase
    raw = secret.encode("utf-8") if isinstance(secret, str) else bytes(secret)
    if not raw:
        raise ValueError("Weight passphrase cannot be empty")
    with _passphrase_lock:
        _wipe_bytearray(_weight_passphrase)
        _weight_passphrase = bytearray(raw)


def set_weight_passphrase_from_file(key_file: os.PathLike | str) -> None:
    """Load passphrase from a UTF-8 file (stripping trailing CR/LF) into memory."""
    path = os.path.abspath(os.fspath(key_file))
    with open(path, "r", encoding="utf-8") as fh:
        secret_text = fh.read().rstrip("\r\n")
    if not secret_text:
        raise ValueError(f"Weight key file is empty: {path}")
    set_weight_passphrase(bytearray(secret_text.encode("utf-8")))


def clear_weight_passphrase() -> None:
    """Zero and clear any registered weight passphrase from memory."""
    global _weight_passphrase
    with _passphrase_lock:
        _wipe_bytearray(_weight_passphrase)
        _weight_passphrase = None


def set_key_provider(provider: Callable[[str | None], bytes | str | bytearray | None] | None) -> None:
    """Register an optional callback used when no explicit or stored passphrase is set."""
    global _key_provider
    with _passphrase_lock:
        _key_provider = provider


def _wipe_bytearray(buf: bytearray | None) -> None:
    if buf is not None:
        for i in range(len(buf)):
            buf[i] = 0


def _to_secret_bytes(secret: str | bytes | bytearray) -> bytes:
    if isinstance(secret, str):
        return secret.encode("utf-8")
    if isinstance(secret, (bytes, bytearray, memoryview)):
        return bytes(secret)
    raise TypeError(f"Expected str or bytes-like passphrase, got {type(secret).__name__}")


def resolve_weight_passphrase(
    passphrase: str | bytes | bytearray | None = None,
    *,
    path: str | None = None,
) -> bytes:
    """Resolve passphrase via arg -> in-memory key -> provider -> built-in default ('114514')."""
    if passphrase is not None:
        out = _to_secret_bytes(passphrase)
        if not out:
            raise ValueError("Passphrase cannot be empty")
        return out

    with _passphrase_lock:
        if _weight_passphrase is not None and len(_weight_passphrase) > 0:
            return bytes(_weight_passphrase)
        provider = _key_provider

    if provider is not None:
        provided = provider(path)
        if provided is not None:
            out = _to_secret_bytes(provided)
            if out:
                return out

    return DEFAULT_WEIGHT_PASSPHRASE.encode("utf-8")


def is_senc_file(path: os.PathLike | str) -> bool:
    """Return True if path has .senc extension or begins with SENC magic bytes."""
    p = os.fspath(path)
    if p.lower().endswith(".senc"):
        return True
    try:
        if os.path.isfile(p):
            with open(p, "rb") as fh:
                return fh.read(4) == SENC_MAGIC
    except OSError:
        pass
    return False


def is_gguf_file(path: os.PathLike | str) -> bool:
    """Return True if path has .gguf extension or begins with GGUF magic bytes."""
    p = os.fspath(path)
    if p.lower().endswith(".gguf"):
        return True
    try:
        if os.path.isfile(p):
            with open(p, "rb") as fh:
                return fh.read(4) == GGUF_MAGIC
    except OSError:
        pass
    return False


def peek_senc_container_kind(
    senc_path: os.PathLike | str,
    passphrase: str | bytes | bytearray | None = None,
) -> str:
    """Decrypt only the SENC index header and return its container_kind ('state_dict' or 'gguf')."""
    path = os.fspath(senc_path)
    secret_bytes = resolve_weight_passphrase(passphrase, path=path)
    kek = bytearray()
    dek = bytearray()
    k_hdr = bytearray()
    try:
        with open(path, "rb") as fh:
            _, _, kek, dek, k_hdr, index_json_bytes = _parse_and_unwrap_header(fh, secret_bytes)
        index_obj = json.loads(index_json_bytes.decode("utf-8"))
        return str(index_obj.get("container_kind", "state_dict"))
    finally:
        _wipe_bytearray(kek)
        _wipe_bytearray(dek)
        _wipe_bytearray(k_hdr)


def _derive_kek(
    secret_bytes: bytes,
    salt: bytes,
    *,
    kdf_id: int,
    kdf_n_log2: int,
    kdf_r: int,
    kdf_p: int,
) -> bytes:
    if kdf_id == KDF_SCRYPT:
        if kdf_n_log2 < 1 or kdf_n_log2 > 22:
            raise ValueError(f"Unsupported scrypt N_log2: {kdf_n_log2}")
        if kdf_r < 1 or kdf_p < 1:
            raise ValueError("Invalid scrypt r/p parameters")
        n = 1 << kdf_n_log2
        maxmem = max(64 * 1024 * 1024, 256 * kdf_r * n)
        return hashlib.scrypt(
            secret_bytes,
            salt=salt,
            n=n,
            r=kdf_r,
            p=kdf_p,
            maxmem=maxmem,
            dklen=32,
        )
    if kdf_id == KDF_RAW_32B:
        if len(secret_bytes) != 32:
            raise ValueError("KDF_RAW_32B requires a 32-byte key")
        return secret_bytes
    raise ValueError(f"Unsupported SENC kdf_id: {kdf_id}")


def _derive_subkeys(dek: bytes, salt: bytes) -> tuple[bytes, bytes]:
    k_hdr = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        info=b"senc-hdr-v1",
    ).derive(dek)
    k_enc = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        info=b"senc-enc-v1",
    ).derive(dek)
    return k_hdr, k_enc


def _tensor_to_raw_bytes(tensor: torch.Tensor) -> tuple[str, list[int], bytes]:
    tc = tensor.detach().cpu().contiguous()
    dtype_str = str(tc.dtype).removeprefix("torch.")
    if dtype_str not in _ALLOWED_DTYPES:
        raise ValueError(f"Unsupported tensor dtype for SENC: {tc.dtype}")
    shape = list(tc.shape)
    if tc.numel() == 0:
        return dtype_str, shape, b""
    nbytes = tc.numel() * tc.element_size()
    raw = ctypes.string_at(tc.data_ptr(), nbytes)
    return dtype_str, shape, raw


def _raw_bytes_to_tensor(raw: bytes, dtype_str: str, shape: list[int]) -> torch.Tensor:
    dt = _ALLOWED_DTYPES.get(dtype_str)
    if dt is None:
        raise ValueError(f"Unsupported tensor dtype in SENC index: {dtype_str}")
    numel = 1
    for dim in shape:
        if not isinstance(dim, int) or dim < 0:
            raise ValueError(f"Invalid tensor shape in SENC index: {shape}")
        numel *= dim
    if numel == 0:
        if raw:
            raise ValueError("Non-empty payload for 0-element tensor")
        return torch.empty(shape, dtype=dt, device="cpu")
    expected_bytes = numel * torch.empty((), dtype=dt).element_size()
    if len(raw) != expected_bytes:
        raise ValueError(f"Tensor byte length mismatch: expected {expected_bytes}, got {len(raw)}")

    buf = bytearray(raw)
    try:
        u8 = torch.frombuffer(buf, dtype=torch.uint8).clone()
        return u8.view(dt).reshape(shape)
    finally:
        _wipe_bytearray(buf)


def _looks_like_safetensors_bytes(raw: bytes) -> bool:
    if len(raw) < 10:
        return False
    header_len = struct.unpack("<Q", raw[:8])[0]
    if header_len < 2 or 8 + header_len > len(raw):
        return False
    try:
        hdr = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
        return isinstance(hdr, dict)
    except Exception:
        return False


def _extract_safetensors_metadata(raw: bytes) -> dict[str, str]:
    if len(raw) < 10:
        return {}
    header_len = struct.unpack("<Q", raw[:8])[0]
    if header_len < 2 or 8 + header_len > len(raw):
        return {}
    try:
        hdr = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
        raw_meta = hdr.get("__metadata__") if isinstance(hdr, dict) else None
        if isinstance(raw_meta, dict):
            return {str(k): str(v) for k, v in raw_meta.items()}
    except Exception:
        pass
    return {}


def _extract_state_dict_from_loaded(pl_sd: Any, path: str) -> dict[str, torch.Tensor]:
    if not isinstance(pl_sd, dict):
        raise ValueError(f"Expected dict state_dict in {path}, got {type(pl_sd).__name__}")
    if "state_dict" in pl_sd and isinstance(pl_sd["state_dict"], dict):
        sd = pl_sd["state_dict"]
    elif len(pl_sd) == 1:
        only_val = next(iter(pl_sd.values()))
        sd = only_val if isinstance(only_val, dict) else pl_sd
    else:
        sd = pl_sd
    return {str(k): v for k, v in sd.items() if isinstance(v, torch.Tensor)}


def _load_reference_weights(src_path: os.PathLike | str) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    path = os.fspath(src_path)
    lower = path.lower()
    from safe_comfyui import encrypted_store as _es_mod

    if _es_mod.is_scfs_file(path) or _es_mod.encrypted_store.is_in_memory(path):
        raw = _es_mod.encrypted_store.read_bytes(path)
        if lower.endswith((".safetensors", ".sft")) or _looks_like_safetensors_bytes(raw):
            sd = safetensors.torch.load(raw)
            meta = _extract_safetensors_metadata(raw)
            return sd, meta
        pl_sd = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        return _extract_state_dict_from_loaded(pl_sd, path), {}

    if lower.endswith(".safetensors") or lower.endswith(".sft"):
        with safetensors.safe_open(path, framework="pt", device="cpu") as f:
            sd = {k: f.get_tensor(k) for k in f.keys()}
            meta = {str(k): str(v) for k, v in (f.metadata() or {}).items()}
        return sd, meta

    pl_sd = torch.load(path, map_location="cpu", weights_only=True)
    return _extract_state_dict_from_loaded(pl_sd, path), {}


def encrypt_state_dict(
    state_dict: dict[str, torch.Tensor],
    dst_path: os.PathLike | str,
    passphrase: str | bytes | bytearray | None = None,
    metadata: dict[str, str] | None = None,
    *,
    kdf_n_log2: int = 14,
    kdf_r: int = 8,
    kdf_p: int = 1,
    kdf_id: int = KDF_SCRYPT,
) -> None:
    """Encrypt a PyTorch state_dict into an SENC v1.0.0 container atomically."""
    secret_bytes = resolve_weight_passphrase(passphrase, path=os.fspath(dst_path))
    salt = os.urandom(32)
    dek = bytearray(os.urandom(32))
    kek_nonce = os.urandom(12)
    index_nonce = os.urandom(12)

    kek = bytearray()
    k_hdr = bytearray()
    k_enc = bytearray()
    try:
        kek = bytearray(
            _derive_kek(
                secret_bytes,
                salt,
                kdf_id=kdf_id,
                kdf_n_log2=kdf_n_log2,
                kdf_r=kdf_r,
                kdf_p=kdf_p,
            )
        )
        header_prefix = _HEADER_PREFIX_STRUCT.pack(
            SENC_MAGIC,
            SENC_VERSION[0],
            SENC_VERSION[1],
            SENC_VERSION[2],
            kdf_id,
            kdf_n_log2,
            kdf_r,
            kdf_p,
            0,
        )
        wrapped_dek = ChaCha20Poly1305(bytes(kek)).encrypt(kek_nonce, bytes(dek), header_prefix)
        hdr_bytes_tuple = _derive_subkeys(bytes(dek), salt)
        k_hdr = bytearray(hdr_bytes_tuple[0])
        k_enc = bytearray(hdr_bytes_tuple[1])
        aead_enc = ChaCha20Poly1305(bytes(k_enc))

        names = list(state_dict.keys())
        secrets.SystemRandom().shuffle(names)

        tensor_entries: list[dict[str, Any]] = []
        tensor_blobs: list[bytes] = []
        offset = 0
        for name in names:
            tensor = state_dict[name]
            dtype_str, shape, raw_bytes = _tensor_to_raw_bytes(tensor)
            t_nonce = os.urandom(12)
            t_aad = f"{name}:{dtype_str}:{shape}".encode("utf-8")
            ct = aead_enc.encrypt(t_nonce, raw_bytes, t_aad)
            tensor_entries.append({
                "name": name,
                "dtype": dtype_str,
                "shape": shape,
                "offset": offset,
                "length": len(ct),
                "nonce": t_nonce.hex(),
            })
            tensor_blobs.append(ct)
            offset += len(ct)

        norm_meta = {str(k): str(v) for k, v in (metadata or {}).items()}
        index_obj = {
            "format_version": __format_version__,
            "metadata": norm_meta,
            "tensors": tensor_entries,
        }
        index_json_bytes = json.dumps(index_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        index_len = len(index_json_bytes) + 16  # Poly1305 tag length

        header_bytes = _HEADER_STRUCT.pack(
            SENC_MAGIC,
            SENC_VERSION[0],
            SENC_VERSION[1],
            SENC_VERSION[2],
            kdf_id,
            kdf_n_log2,
            kdf_r,
            kdf_p,
            0,
            salt,
            kek_nonce,
            wrapped_dek,
            index_nonce,
            index_len,
        )
        encrypted_index = ChaCha20Poly1305(bytes(k_hdr)).encrypt(index_nonce, index_json_bytes, header_bytes)
        if len(encrypted_index) != index_len:
            raise RuntimeError("Unexpected encrypted index length")

        dst_abs = os.path.abspath(os.fspath(dst_path))
        parent = os.path.dirname(dst_abs)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{dst_abs}.{uuid.uuid4().hex}.senc.tmp"
        try:
            with open(tmp_path, "wb") as fh:
                fh.write(header_bytes)
                fh.write(encrypted_index)
                for blob in tensor_blobs:
                    fh.write(blob)
                fh.flush()
            os.replace(tmp_path, dst_abs)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            raise
    finally:
        _wipe_bytearray(dek)
        _wipe_bytearray(kek)
        _wipe_bytearray(k_hdr)
        _wipe_bytearray(k_enc)


def encrypt_gguf_file(
    src_path: os.PathLike | str,
    dst_path: os.PathLike | str,
    passphrase: str | bytes | bytearray | None = None,
    *,
    kdf_n_log2: int = 14,
    kdf_r: int = 8,
    kdf_p: int = 1,
    kdf_id: int = KDF_SCRYPT,
    chunk_size: int = GGUF_CHUNK_SIZE,
) -> None:
    """Stream-encrypt a GGUF model file into a shuffled-chunk SENC v1.0.0 container."""
    src_abs = os.path.abspath(os.fspath(src_path))
    if not os.path.isfile(src_abs):
        raise FileNotFoundError(f"GGUF source file not found: {src_abs}")
    total_size = os.path.getsize(src_abs)
    if total_size < 4:
        raise ValueError(f"Invalid GGUF file (too small): {src_abs}")
    with open(src_abs, "rb") as fh:
        if fh.read(4) != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF file (missing GGUF magic): {src_abs}")

    if chunk_size < 4096:
        raise ValueError("chunk_size must be >= 4096")

    secret_bytes = resolve_weight_passphrase(passphrase, path=os.fspath(dst_path))
    salt = os.urandom(32)
    dek = bytearray(os.urandom(32))
    kek_nonce = os.urandom(12)
    index_nonce = os.urandom(12)

    kek = bytearray()
    k_hdr = bytearray()
    k_enc = bytearray()
    try:
        kek = bytearray(
            _derive_kek(
                secret_bytes,
                salt,
                kdf_id=kdf_id,
                kdf_n_log2=kdf_n_log2,
                kdf_r=kdf_r,
                kdf_p=kdf_p,
            )
        )
        header_prefix = _HEADER_PREFIX_STRUCT.pack(
            SENC_MAGIC,
            SENC_VERSION[0],
            SENC_VERSION[1],
            SENC_VERSION[2],
            kdf_id,
            kdf_n_log2,
            kdf_r,
            kdf_p,
            0,
        )
        wrapped_dek = ChaCha20Poly1305(bytes(kek)).encrypt(kek_nonce, bytes(dek), header_prefix)
        hdr_bytes_tuple = _derive_subkeys(bytes(dek), salt)
        k_hdr = bytearray(hdr_bytes_tuple[0])
        k_enc = bytearray(hdr_bytes_tuple[1])
        aead_enc = ChaCha20Poly1305(bytes(k_enc))

        raw_chunks: list[tuple[int, int, int]] = []
        pos = 0
        idx = 0
        while pos < total_size:
            plen = min(chunk_size, total_size - pos)
            raw_chunks.append((idx, pos, plen))
            pos += plen
            idx += 1

        secrets.SystemRandom().shuffle(raw_chunks)

        chunk_entries: list[dict[str, Any]] = []
        dst_offset = 0
        for c_idx, src_off, plen in raw_chunks:
            c_nonce = os.urandom(12)
            ct_len = plen + 16
            chunk_entries.append({
                "index": c_idx,
                "src_offset": src_off,
                "plain_length": plen,
                "offset": dst_offset,
                "length": ct_len,
                "nonce": c_nonce.hex(),
            })
            dst_offset += ct_len

        index_obj = {
            "format_version": __format_version__,
            "container_kind": "gguf",
            "original_ext": ".gguf",
            "total_size": total_size,
            "chunk_size": chunk_size,
            "metadata": {"original_filename": os.path.basename(src_abs)},
            "chunks": chunk_entries,
            "tensors": [],
        }
        index_json_bytes = json.dumps(index_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        index_len = len(index_json_bytes) + 16

        header_bytes = _HEADER_STRUCT.pack(
            SENC_MAGIC,
            SENC_VERSION[0],
            SENC_VERSION[1],
            SENC_VERSION[2],
            kdf_id,
            kdf_n_log2,
            kdf_r,
            kdf_p,
            0,
            salt,
            kek_nonce,
            wrapped_dek,
            index_nonce,
            index_len,
        )
        encrypted_index = ChaCha20Poly1305(bytes(k_hdr)).encrypt(index_nonce, index_json_bytes, header_bytes)
        if len(encrypted_index) != index_len:
            raise RuntimeError("Unexpected encrypted index length")

        dst_abs = os.path.abspath(os.fspath(dst_path))
        parent = os.path.dirname(dst_abs)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{dst_abs}.{uuid.uuid4().hex}.senc.tmp"
        try:
            with open(src_abs, "rb") as src_fh, open(tmp_path, "wb") as dst_fh:
                dst_fh.write(header_bytes)
                dst_fh.write(encrypted_index)
                for entry in chunk_entries:
                    src_fh.seek(int(entry["src_offset"]), os.SEEK_SET)
                    pt = src_fh.read(int(entry["plain_length"]))
                    if len(pt) != int(entry["plain_length"]):
                        raise ValueError("Source GGUF file changed size during encryption")
                    c_nonce = bytes.fromhex(str(entry["nonce"]))
                    c_aad = f"gguf-chunk:{entry['index']}:{entry['src_offset']}:{entry['plain_length']}".encode("utf-8")
                    ct = aead_enc.encrypt(c_nonce, pt, c_aad)
                    dst_fh.write(ct)
                dst_fh.flush()
            os.replace(tmp_path, dst_abs)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            raise
    finally:
        _wipe_bytearray(dek)
        _wipe_bytearray(kek)
        _wipe_bytearray(k_hdr)
        _wipe_bytearray(k_enc)


def decrypt_gguf_to_bytearray(
    senc_path: os.PathLike | str,
    passphrase: str | bytes | bytearray | None = None,
) -> bytearray:
    """Verify and decrypt a GGUF SENC container purely in RAM, returning a bytearray."""
    path = os.fspath(senc_path)
    secret_bytes = resolve_weight_passphrase(passphrase, path=path)

    kek = bytearray()
    dek = bytearray()
    k_hdr = bytearray()
    k_enc = bytearray()
    try:
        with open(path, "rb") as fh:
            _, unpacked, kek, dek, k_hdr, index_json_bytes = _parse_and_unwrap_header(fh, secret_bytes)
            salt = unpacked[9]
            _, k_enc_b = _derive_subkeys(bytes(dek), salt)
            k_enc = bytearray(k_enc_b)
            aead_enc = ChaCha20Poly1305(bytes(k_enc))

            index_obj = json.loads(index_json_bytes.decode("utf-8"))
            if index_obj.get("container_kind") != "gguf":
                raise ValueError(f"SENC file is not a GGUF container: {path}")

            total_size = int(index_obj["total_size"])
            entries = index_obj.get("chunks", [])
            data_base = fh.tell()
            fh.seek(0, os.SEEK_END)
            payload_len = fh.tell() - data_base

            out = bytearray(total_size)
            covered = 0
            for entry in entries:
                c_idx = int(entry["index"])
                src_off = int(entry["src_offset"])
                plen = int(entry["plain_length"])
                offset = int(entry["offset"])
                length = int(entry["length"])
                nonce = bytes.fromhex(str(entry["nonce"]))
                if offset < 0 or length < 16 or offset + length > payload_len:
                    raise ValueError(f"Invalid GGUF chunk span for chunk {c_idx}")
                if src_off < 0 or plen < 0 or src_off + plen > total_size:
                    raise ValueError(f"Invalid GGUF output span for chunk {c_idx}")

                fh.seek(data_base + offset, os.SEEK_SET)
                ct = fh.read(length)
                if len(ct) != length:
                    raise ValueError(f"Truncated GGUF chunk ciphertext for chunk {c_idx}")

                c_aad = f"gguf-chunk:{c_idx}:{src_off}:{plen}".encode("utf-8")
                pt = aead_enc.decrypt(nonce, ct, c_aad)
                if len(pt) != plen:
                    raise ValueError(f"GGUF chunk length mismatch for chunk {c_idx}")
                out[src_off : src_off + plen] = pt
                covered += plen

            if covered != total_size:
                raise ValueError(f"GGUF decrypted byte count mismatch: {covered} != {total_size}")
            return out
    finally:
        _wipe_bytearray(kek)
        _wipe_bytearray(dek)
        _wipe_bytearray(k_hdr)
        _wipe_bytearray(k_enc)


def decrypt_gguf_to_file(
    senc_path: os.PathLike | str,
    out_path: os.PathLike | str,
    passphrase: str | bytes | bytearray | None = None,
) -> None:
    """Stream-decrypt a GGUF SENC container back to a standard .gguf file atomically."""
    path = os.fspath(senc_path)
    secret_bytes = resolve_weight_passphrase(passphrase, path=path)

    kek = bytearray()
    dek = bytearray()
    k_hdr = bytearray()
    k_enc = bytearray()
    try:
        with open(path, "rb") as fh:
            _, unpacked, kek, dek, k_hdr, index_json_bytes = _parse_and_unwrap_header(fh, secret_bytes)
            salt = unpacked[9]
            _, k_enc_b = _derive_subkeys(bytes(dek), salt)
            k_enc = bytearray(k_enc_b)
            aead_enc = ChaCha20Poly1305(bytes(k_enc))

            index_obj = json.loads(index_json_bytes.decode("utf-8"))
            if index_obj.get("container_kind") != "gguf":
                raise ValueError(f"SENC file is not a GGUF container: {path}")

            total_size = int(index_obj["total_size"])
            entries = sorted(index_obj.get("chunks", []), key=lambda e: int(e["src_offset"]))
            data_base = fh.tell()
            fh.seek(0, os.SEEK_END)
            payload_len = fh.tell() - data_base

            dst_abs = os.path.abspath(os.fspath(out_path))
            parent = os.path.dirname(dst_abs)
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp_path = f"{dst_abs}.{uuid.uuid4().hex}.gguf.tmp"
            written = 0
            try:
                with open(tmp_path, "wb") as out_fh:
                    for entry in entries:
                        c_idx = int(entry["index"])
                        src_off = int(entry["src_offset"])
                        plen = int(entry["plain_length"])
                        offset = int(entry["offset"])
                        length = int(entry["length"])
                        nonce = bytes.fromhex(str(entry["nonce"]))
                        if src_off != written:
                            raise ValueError(f"Non-contiguous GGUF chunk offset at chunk {c_idx}")
                        if offset < 0 or length < 16 or offset + length > payload_len:
                            raise ValueError(f"Invalid GGUF chunk span for chunk {c_idx}")

                        fh.seek(data_base + offset, os.SEEK_SET)
                        ct = fh.read(length)
                        if len(ct) != length:
                            raise ValueError(f"Truncated GGUF chunk ciphertext for chunk {c_idx}")

                        c_aad = f"gguf-chunk:{c_idx}:{src_off}:{plen}".encode("utf-8")
                        pt = aead_enc.decrypt(nonce, ct, c_aad)
                        if len(pt) != plen:
                            raise ValueError(f"GGUF chunk length mismatch for chunk {c_idx}")
                        out_fh.write(pt)
                        written += plen
                    out_fh.flush()
                if written != total_size:
                    raise ValueError(f"GGUF decrypted byte count mismatch: {written} != {total_size}")
                os.replace(tmp_path, dst_abs)
            except Exception:
                try:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                except OSError:
                    pass
                raise
    finally:
        _wipe_bytearray(kek)
        _wipe_bytearray(dek)
        _wipe_bytearray(k_hdr)
        _wipe_bytearray(k_enc)


def encrypt_weights_file(
    src_path: os.PathLike | str,
    dst_path: os.PathLike | str,
    passphrase: str | bytes | bytearray | None = None,
    kdf_n_log2: int = 14,
) -> None:
    """Load a safetensors, PyTorch checkpoint, or GGUF model and encrypt it into an SENC v1.0.0 file."""
    if is_gguf_file(src_path):
        encrypt_gguf_file(src_path, dst_path, passphrase=passphrase, kdf_n_log2=kdf_n_log2)
        return
    sd, metadata = _load_reference_weights(src_path)
    encrypt_state_dict(
        sd,
        dst_path,
        passphrase=passphrase,
        metadata=metadata,
        kdf_n_log2=kdf_n_log2,
    )


def _parse_and_unwrap_header(
    fh,
    secret_bytes: bytes,
) -> tuple[bytes, tuple[Any, ...], bytearray, bytearray, bytearray, bytes]:
    header_bytes = fh.read(_HEADER_STRUCT.size)
    if len(header_bytes) != _HEADER_STRUCT.size:
        raise ValueError("Invalid SENC file: truncated header")

    unpacked = _HEADER_STRUCT.unpack(header_bytes)
    magic, major, minor, patch, kdf_id, kdf_n_log2, kdf_r, kdf_p, reserved = unpacked[:9]
    salt, kek_nonce, wrapped_dek, index_nonce, index_len = unpacked[9:]

    if magic != SENC_MAGIC:
        raise ValueError("Invalid SENC file: bad magic")
    if (major, minor, patch) != SENC_VERSION:
        raise ValueError(f"Unsupported SENC version: {major}.{minor}.{patch}")

    header_prefix = _HEADER_PREFIX_STRUCT.pack(
        magic, major, minor, patch, kdf_id, kdf_n_log2, kdf_r, kdf_p, reserved
    )
    kek = bytearray(
        _derive_kek(
            secret_bytes,
            salt,
            kdf_id=kdf_id,
            kdf_n_log2=kdf_n_log2,
            kdf_r=kdf_r,
            kdf_p=kdf_p,
        )
    )
    try:
        dek = bytearray(ChaCha20Poly1305(bytes(kek)).decrypt(kek_nonce, wrapped_dek, header_prefix))
    except Exception:
        _wipe_bytearray(kek)
        raise

    k_hdr_b, _ = _derive_subkeys(bytes(dek), salt)
    k_hdr = bytearray(k_hdr_b)

    try:
        cur_pos = fh.tell()
        try:
            file_size = os.fstat(fh.fileno()).st_size
        except (AttributeError, OSError, ValueError):
            fh.seek(0, os.SEEK_END)
            file_size = fh.tell()
            fh.seek(cur_pos, os.SEEK_SET)
        remaining = file_size - cur_pos
        if index_len < 16 or index_len > remaining:
            raise ValueError("Invalid SENC file: invalid index length")

        encrypted_index = fh.read(index_len)
        if len(encrypted_index) != index_len:
            raise ValueError("Invalid SENC file: truncated index")

        index_json_bytes = ChaCha20Poly1305(bytes(k_hdr)).decrypt(index_nonce, encrypted_index, header_bytes)
    except Exception:
        _wipe_bytearray(kek)
        _wipe_bytearray(dek)
        _wipe_bytearray(k_hdr)
        raise
    return header_bytes, unpacked, kek, dek, k_hdr, index_json_bytes


def decrypt_weights_to_state_dict(
    senc_path: os.PathLike | str,
    passphrase: str | bytes | bytearray | None = None,
    device: torch.device | str | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Verify and decrypt an SENC container purely in RAM, returning (state_dict, metadata)."""
    path = os.fspath(senc_path)
    secret_bytes = resolve_weight_passphrase(passphrase, path=path)
    target_device = torch.device(device) if device is not None else None

    kek = bytearray()
    dek = bytearray()
    k_hdr = bytearray()
    k_enc = bytearray()
    try:
        with open(path, "rb") as fh:
            header_bytes, unpacked, kek, dek, k_hdr, index_json_bytes = _parse_and_unwrap_header(fh, secret_bytes)
            salt = unpacked[9]
            _, k_enc_b = _derive_subkeys(bytes(dek), salt)
            k_enc = bytearray(k_enc_b)
            aead_enc = ChaCha20Poly1305(bytes(k_enc))

            index_obj = json.loads(index_json_bytes.decode("utf-8"))
            if index_obj.get("container_kind") == "gguf":
                raise ValueError(
                    f"SENC file '{path}' contains a GGUF model; load it with ComfyUI-GGUF nodes or decrypt_gguf_to_bytearray()"
                )
            metadata = {str(k): str(v) for k, v in index_obj.get("metadata", {}).items()}
            entries = index_obj.get("tensors", [])

            data_base = fh.tell()
            fh.seek(0, os.SEEK_END)
            total_size = fh.tell()
            payload_len = total_size - data_base

            sd: dict[str, torch.Tensor] = {}
            for entry in entries:
                name = str(entry["name"])
                dtype_str = str(entry["dtype"])
                shape = list(entry["shape"])
                offset = int(entry["offset"])
                length = int(entry["length"])
                nonce = bytes.fromhex(str(entry["nonce"]))
                if offset < 0 or length < 16 or offset + length > payload_len:
                    raise ValueError(f"Invalid tensor span in SENC index for '{name}'")

                fh.seek(data_base + offset, os.SEEK_SET)
                ct = fh.read(length)
                if len(ct) != length:
                    raise ValueError(f"Truncated tensor ciphertext for '{name}'")

                t_aad = f"{name}:{dtype_str}:{shape}".encode("utf-8")
                pt = aead_enc.decrypt(nonce, ct, t_aad)
                tensor = _raw_bytes_to_tensor(pt, dtype_str, shape)
                if target_device is not None and target_device.type != "cpu":
                    tensor = tensor.to(device=target_device)
                sd[name] = tensor

        return sd, metadata
    finally:
        _wipe_bytearray(kek)
        _wipe_bytearray(dek)
        _wipe_bytearray(k_hdr)
        _wipe_bytearray(k_enc)


def decrypt_weights_file(
    senc_path: os.PathLike | str,
    out_path: os.PathLike | str,
    passphrase: str | bytes | bytearray | None = None,
) -> None:
    """Decrypt a .senc file and write it out as a standard safetensors or GGUF weight file."""
    if peek_senc_container_kind(senc_path, passphrase=passphrase) == "gguf":
        decrypt_gguf_to_file(senc_path, out_path, passphrase=passphrase)
        return
    from safetensors.torch import save_file

    sd, metadata = decrypt_weights_to_state_dict(senc_path, passphrase=passphrase, device="cpu")
    dst_abs = os.path.abspath(os.fspath(out_path))
    parent = os.path.dirname(dst_abs)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{dst_abs}.{uuid.uuid4().hex}.safetensors.tmp"
    clean_meta = {str(k): str(v) for k, v in metadata.items()} if metadata else None
    try:
        save_file(sd, tmp_path, metadata=clean_meta)
        os.replace(tmp_path, dst_abs)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


def verify_weights_file(
    senc_path: os.PathLike | str,
    ref_path: os.PathLike | str,
    passphrase: str | bytes | bytearray | None = None,
) -> bool:
    """Decrypt senc_path and verify bit-for-bit equality against ref_path."""
    if peek_senc_container_kind(senc_path, passphrase=passphrase) == "gguf":
        ref_abs = os.path.abspath(os.fspath(ref_path))
        if not os.path.isfile(ref_abs):
            return False
        dec = decrypt_gguf_to_bytearray(senc_path, passphrase=passphrase)
        if len(dec) != os.path.getsize(ref_abs):
            return False
        with open(ref_abs, "rb") as fh:
            return fh.read() == dec

    sd_senc, meta_senc = decrypt_weights_to_state_dict(senc_path, passphrase=passphrase)
    sd_ref, meta_ref = _load_reference_weights(ref_path)

    if set(sd_senc.keys()) != set(sd_ref.keys()):
        return False
    if meta_senc != meta_ref:
        return False
    for name, ref_tensor in sd_ref.items():
        dec_tensor = sd_senc[name]
        ref_cpu = ref_tensor.detach().cpu()
        if dec_tensor.dtype != ref_cpu.dtype or dec_tensor.shape != ref_cpu.shape:
            return False
        if not torch.equal(dec_tensor, ref_cpu):
            return False
    return True


def rewrap_weights_file(
    senc_path: os.PathLike | str,
    old_passphrase: str | bytes | bytearray,
    new_passphrase: str | bytes | bytearray,
    *,
    kdf_n_log2: int | None = None,
) -> None:
    """Re-wrap the DEK under a new passphrase without re-encrypting tensor payloads."""
    path = os.path.abspath(os.fspath(senc_path))
    old_secret = _to_secret_bytes(old_passphrase)
    new_secret = _to_secret_bytes(new_passphrase)
    if not old_secret or not new_secret:
        raise ValueError("Passphrases for rewrap cannot be empty")

    kek_old = bytearray()
    kek_new = bytearray()
    dek = bytearray()
    k_hdr = bytearray()
    try:
        with open(path, "rb") as fh:
            _, unpacked, kek_old, dek, k_hdr, index_json_bytes = _parse_and_unwrap_header(fh, old_secret)
            magic, major, minor, patch, kdf_id, old_n_log2, kdf_r, kdf_p, reserved = unpacked[:9]
            salt = unpacked[9]
            index_len = unpacked[13]
            tensor_payload = fh.read()

        new_n_log2 = int(kdf_n_log2) if kdf_n_log2 is not None else old_n_log2
        new_kdf_id = KDF_SCRYPT
        new_kek_nonce = os.urandom(12)
        new_index_nonce = os.urandom(12)

        kek_new = bytearray(
            _derive_kek(
                new_secret,
                salt,
                kdf_id=new_kdf_id,
                kdf_n_log2=new_n_log2,
                kdf_r=kdf_r,
                kdf_p=kdf_p,
            )
        )
        new_header_prefix = _HEADER_PREFIX_STRUCT.pack(
            magic, major, minor, patch, new_kdf_id, new_n_log2, kdf_r, kdf_p, reserved
        )
        new_wrapped_dek = ChaCha20Poly1305(bytes(kek_new)).encrypt(new_kek_nonce, bytes(dek), new_header_prefix)
        new_header_bytes = _HEADER_STRUCT.pack(
            magic,
            major,
            minor,
            patch,
            new_kdf_id,
            new_n_log2,
            kdf_r,
            kdf_p,
            reserved,
            salt,
            new_kek_nonce,
            new_wrapped_dek,
            new_index_nonce,
            index_len,
        )
        new_encrypted_index = ChaCha20Poly1305(bytes(k_hdr)).encrypt(
            new_index_nonce, index_json_bytes, new_header_bytes
        )

        tmp_path = f"{path}.{uuid.uuid4().hex}.senc.tmp"
        try:
            with open(tmp_path, "wb") as fh:
                fh.write(new_header_bytes)
                fh.write(new_encrypted_index)
                fh.write(tensor_payload)
                fh.flush()
            os.replace(tmp_path, path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            raise
    finally:
        _wipe_bytearray(kek_old)
        _wipe_bytearray(kek_new)
        _wipe_bytearray(dek)
        _wipe_bytearray(k_hdr)


def _read_key_file(path: str) -> str:
    with open(os.path.abspath(path), "r", encoding="utf-8") as fh:
        val = fh.read().rstrip("\r\n")
    if not val:
        raise ValueError(f"Key file is empty: {path}")
    return val


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m safe_comfyui.senc_weights",
        description=f"Safe-ComfyUI SENC v{__format_version__} encrypted weight manager",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_enc = sub.add_parser("encrypt", help="Encrypt a safetensors/torch checkpoint to .senc")
    p_enc.add_argument("--in", dest="src", required=True, help="Source weight file")
    p_enc.add_argument("--out", dest="dst", required=True, help="Destination .senc file")
    p_enc.add_argument("--key-file", dest="key_file", default=None, help="UTF-8 key file path")
    p_enc.add_argument("--passphrase", dest="passphrase", default=None, help="Explicit symmetric passphrase (defaults to 114514)")
    p_enc.add_argument("--n-log2", dest="n_log2", type=int, default=14, help="scrypt log2(N) cost")

    p_dec = sub.add_parser("decrypt", help="Decrypt a .senc weight file back to .safetensors")
    p_dec.add_argument("--in", dest="src", required=True, help="Encrypted .senc file")
    p_dec.add_argument("--out", dest="dst", required=True, help="Destination .safetensors file")
    p_dec.add_argument("--key-file", dest="key_file", default=None, help="UTF-8 key file path")
    p_dec.add_argument("--passphrase", dest="passphrase", default=None, help="Explicit symmetric passphrase (defaults to 114514)")

    p_ver = sub.add_parser("verify", help="Verify .senc file against reference weight file")
    p_ver.add_argument("--in", dest="senc", required=True, help="Encrypted .senc file")
    p_ver.add_argument("--ref", dest="ref", required=True, help="Reference plaintext weight file")
    p_ver.add_argument("--key-file", dest="key_file", default=None, help="UTF-8 key file path")
    p_ver.add_argument("--passphrase", dest="passphrase", default=None, help="Explicit symmetric passphrase (defaults to 114514)")

    p_rew = sub.add_parser("rewrap", help="Re-wrap .senc DEK under a new key file")
    p_rew.add_argument("--in", dest="senc", required=True, help="Encrypted .senc file")
    p_rew.add_argument("--old-key-file", dest="old_key_file", required=True, help="Current key file")
    p_rew.add_argument("--new-key-file", dest="new_key_file", required=True, help="New key file")
    p_rew.add_argument("--n-log2", dest="n_log2", type=int, default=None, help="Optional new scrypt log2(N)")

    p_kg = sub.add_parser("keygen", help="Generate a random weight passphrase file")
    p_kg.add_argument("--out", dest="out", required=True, help="Output key file path")
    p_kg.add_argument("--bytes", dest="num_bytes", type=int, default=32, help="Random entropy bytes")

    ns = parser.parse_args(argv)

    if ns.command == "keygen":
        out_abs = os.path.abspath(ns.out)
        parent = os.path.dirname(out_abs)
        if parent:
            os.makedirs(parent, exist_ok=True)
        token = secrets.token_urlsafe(max(16, int(ns.num_bytes)))
        with open(out_abs, "w", encoding="utf-8") as fh:
            fh.write(token + "\n")
        try:
            os.chmod(out_abs, 0o600)
        except OSError:
            pass
        print(f"Generated SENC key file: {out_abs}")
        return 0

    if ns.command == "encrypt":
        secret = ns.passphrase if ns.passphrase is not None else (_read_key_file(ns.key_file) if ns.key_file else None)
        encrypt_weights_file(ns.src, ns.dst, passphrase=secret, kdf_n_log2=ns.n_log2)
        print(f"Encrypted {ns.src} -> {ns.dst}")
        return 0

    if ns.command == "decrypt":
        secret = ns.passphrase if ns.passphrase is not None else (_read_key_file(ns.key_file) if ns.key_file else None)
        decrypt_weights_file(ns.src, ns.dst, passphrase=secret)
        print(f"Decrypted {ns.src} -> {ns.dst}")
        return 0

    if ns.command == "verify":
        secret = ns.passphrase if ns.passphrase is not None else (_read_key_file(ns.key_file) if ns.key_file else None)
        ok = verify_weights_file(ns.senc, ns.ref, passphrase=secret)
        if not ok:
            print("Verification FAILED: decrypted weights differ from reference", file=sys.stderr)
            return 1
        print(f"Verified OK: {ns.senc} matches {ns.ref}")
        return 0

    if ns.command == "rewrap":
        old_secret = _read_key_file(ns.old_key_file)
        new_secret = _read_key_file(ns.new_key_file)
        rewrap_weights_file(ns.senc, old_secret, new_secret, kdf_n_log2=ns.n_log2)
        print(f"Re-wrapped DEK for {ns.senc}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "__format_version__",
    "DEFAULT_WEIGHT_PASSPHRASE",
    "SENC_MAGIC",
    "SENC_VERSION",
    "GGUF_MAGIC",
    "GGUF_CHUNK_SIZE",
    "KDF_SCRYPT",
    "KDF_RAW_32B",
    "set_weight_passphrase",
    "set_weight_passphrase_from_file",
    "clear_weight_passphrase",
    "set_key_provider",
    "resolve_weight_passphrase",
    "is_senc_file",
    "is_gguf_file",
    "peek_senc_container_kind",
    "encrypt_state_dict",
    "encrypt_gguf_file",
    "decrypt_gguf_to_bytearray",
    "decrypt_gguf_to_file",
    "encrypt_weights_file",
    "decrypt_weights_to_state_dict",
    "decrypt_weights_file",
    "verify_weights_file",
    "rewrap_weights_file",
    "main",
]
