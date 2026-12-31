"""Hashes a file and returns the stat it proved describes those exact bytes.
Identity, size and mtime are sampled before the read, on the open handle at
both ends of it, and once more afterwards; if any sample disagrees the file
moved under the reader and the result is discarded rather than returned.
Callers persist the stat that comes back, which is what makes a stored hash and
a stored size describe one observation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from app.assets.services.file_utils import SafeStat, safe_stat
from safe_comfyui import is_safe_mode
from safe_comfyui.encrypted_store import encrypted_store, is_scfs_file

try:
    from blake3 import blake3
except ImportError as error:
    blake3 = None
    _BLAKE3_IMPORT_ERROR: ImportError | None = error
else:
    _BLAKE3_IMPORT_ERROR = None


@dataclass(frozen=True, slots=True)
class _Snapshot:
    dev: int
    ino: int
    mtime_ns: int
    size: int


def _snapshot(stat_result: os.stat_result) -> _Snapshot:
    return _Snapshot(
        dev=stat_result.st_dev,
        ino=stat_result.st_ino,
        mtime_ns=stat_result.st_mtime_ns,
        size=stat_result.st_size,
    )


def snapshot_hash(
    path: str, chunk_size: int = 8 * 1024 * 1024
) -> tuple[str, os.stat_result | SafeStat] | None:
    if blake3 is None:
        raise ModuleNotFoundError(
            f"blake3 is required for asset hashing but could not be imported: "
            f"{_BLAKE3_IMPORT_ERROR}"
        ) from _BLAKE3_IMPORT_ERROR
    if is_safe_mode() and (
        encrypted_store.is_in_memory(path)
        or encrypted_store.is_protected_path(path)
        or is_scfs_file(path)
    ):
        try:
            pre = safe_stat(path)
            raw = encrypted_store.read_bytes(path)
            post = safe_stat(path)
        except FileNotFoundError:
            return None
        if (pre.st_mtime_ns, pre.st_size) != (post.st_mtime_ns, post.st_size):
            return None
        return blake3(raw).hexdigest(), SafeStat(
            len(raw),
            post.st_mtime_ns,
            ctime_ns=post.st_ctime_ns,
            dev=post.st_dev,
            ino=post.st_ino,
        )
    try:
        pre_stat = _snapshot(os.stat(path))
        hasher = blake3()
        with open(path, "rb") as file:
            open_stat = _snapshot(os.fstat(file.fileno()))
            while chunk := file.read(chunk_size):
                hasher.update(chunk)
            post_hash_stat = _snapshot(os.fstat(file.fileno()))
        post_stat_result = os.stat(path)
    except FileNotFoundError:
        return None
    post_stat = _snapshot(post_stat_result)
    if len({pre_stat, open_stat, post_hash_stat, post_stat}) != 1:
        return None
    return hasher.hexdigest(), post_stat_result
