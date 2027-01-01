"""Safe-ComfyUI SCFS/metadata/path-containment helpers for ComfyUI-VideoHelperSuite."""

from __future__ import annotations

from contextlib import contextmanager
import io
import os
import shutil
import tempfile

from PIL import Image

import folder_paths
from safe_comfyui import is_safe_mode, should_strip_metadata
from safe_comfyui.encrypted_store import (
    encrypted_store,
    is_scfs_file,
    strip_image_metadata_bytes,
)


def _shm_base_dir() -> str | None:
    if os.name == "posix" and os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        return "/dev/shm"
    return None


def vhs_make_temp_dir(prefix: str = "safe_vhs_") -> str:
    """Create a private temporary directory, preferring RAM-backed /dev/shm on Linux."""
    return tempfile.mkdtemp(prefix=prefix, dir=_shm_base_dir())


def vhs_is_managed_path(path: str) -> bool:
    """Return True if path is under ComfyUI output/, input/, or temp/."""
    try:
        real = os.path.realpath(path)
    except OSError:
        return False
    roots = [
        folder_paths.get_output_directory(),
        folder_paths.get_input_directory(),
        folder_paths.get_temp_directory(),
    ]
    for root in roots:
        if not root:
            continue
        try:
            real_root = os.path.realpath(root)
            if os.path.commonpath([real_root, real]) == real_root:
                return True
        except ValueError:
            continue
    return False


def vhs_is_within_safe_roots(path: str) -> bool:
    """Strict realpath containment check for Safe-ComfyUI (media roots only)."""
    if not path:
        return False
    try:
        real = os.path.realpath(path)
    except OSError:
        return False
    roots = [
        folder_paths.get_output_directory(),
        folder_paths.get_input_directory(),
        folder_paths.get_temp_directory(),
    ]
    for root in roots:
        if not root:
            continue
        try:
            real_root = os.path.realpath(root)
            if os.path.commonpath([real_root, real]) == real_root:
                return True
        except ValueError:
            continue
    return False


def vhs_listdir(directory: str) -> list[str]:
    if is_safe_mode():
        if encrypted_store.exists(directory):
            return encrypted_store.listdir(directory)
        return []
    return os.listdir(directory)


def vhs_exists(path: str) -> bool:
    if is_safe_mode():
        return encrypted_store.exists(path)
    return os.path.exists(path)


def vhs_isfile(path: str) -> bool:
    if is_safe_mode():
        return encrypted_store.isfile(path)
    return os.path.isfile(path)


def vhs_isdir(path: str) -> bool:
    if is_safe_mode():
        return encrypted_store.isdir(path)
    return os.path.isdir(path)


def vhs_getmtime(path: str) -> float:
    if is_safe_mode():
        return encrypted_store.getmtime(path)
    return os.path.getmtime(path)


def vhs_remove(path: str) -> None:
    if is_safe_mode():
        encrypted_store.remove(path)
    elif os.path.exists(path):
        os.remove(path)


def vhs_save_pil_image(img: Image.Image, dest_path: str, **save_kwargs) -> None:
    """Save a PIL image transparently through SCFS when Safe-ComfyUI is active."""
    if not is_safe_mode():
        img.save(dest_path, **save_kwargs)
        return
    buf = io.BytesIO()
    fmt = save_kwargs.pop("format", None)
    if fmt is None:
        ext = os.path.splitext(dest_path)[1].lower().lstrip(".")
        fmt = "JPEG" if ext in ("jpg", "jpeg") else (ext.upper() or "PNG")
    if should_strip_metadata():
        save_kwargs.pop("pnginfo", None)
        save_kwargs.pop("exif", None)
    img.save(buf, format=fmt, **save_kwargs)
    raw = buf.getvalue()
    if should_strip_metadata():
        raw = strip_image_metadata_bytes(raw, dest_path)
    encrypted_store.write_bytes(dest_path, raw)


def vhs_open_pil_image(path: str) -> Image.Image:
    """Open a PIL image, transparently decrypting SCFS/memory files in safe mode."""
    if is_safe_mode():
        data = encrypted_store.read_bytes(path)
        img = Image.open(io.BytesIO(data))
        img.load()
        return img
    return Image.open(path)


def vhs_seal_file(src_plain_path: str, dest_logical_path: str) -> None:
    """Read a plaintext temp artifact, write it via encrypted_store, and delete the plaintext file."""
    try:
        with open(src_plain_path, "rb") as fh:
            data = fh.read()
        encrypted_store.write_bytes(dest_logical_path, data)
    finally:
        try:
            if os.path.exists(src_plain_path):
                os.remove(src_plain_path)
        except OSError:
            pass


def vhs_read_bytes(path: str) -> bytes:
    if is_safe_mode():
        return encrypted_store.read_bytes(path)
    with open(path, "rb") as fh:
        return fh.read()


@contextmanager
def vhs_materialize_for_read(path: str):
    """Yield a plaintext filesystem path for external tools (ffmpeg/cv2/av).

    In safe mode, if the file is stored in memory or SCFS-encrypted on disk, it is
    decrypted to a short-lived private temp file (in /dev/shm on Linux) and deleted
    immediately upon context exit. Plaintext files on disk are yielded directly.
    """
    if not is_safe_mode():
        yield path
        return

    # Plaintext file directly on disk (e.g. unencrypted import) needs no temp copy
    if os.path.isfile(path) and not is_scfs_file(path) and not encrypted_store.is_in_memory(path):
        yield path
        return

    data = encrypted_store.read_bytes(path)
    tmp_dir = vhs_make_temp_dir("safe_vhs_read_")
    ext = os.path.splitext(path)[1] or ".bin"
    tmp_file = os.path.join(tmp_dir, "media" + ext)
    try:
        with open(tmp_file, "wb") as fh:
            fh.write(data)
        yield tmp_file
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
