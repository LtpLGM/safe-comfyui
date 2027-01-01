"""Tests for Safe-ComfyUI v0.7.0: security hardening of bundled plugins
(ComfyUI-VideoHelperSuite, ComfyUI-Easy-Use, ComfyUI-llama-cpp, ComfyUI-qwenmultiangle).
"""

from __future__ import annotations

import asyncio
import importlib
import io
import os
import struct
import sys
from unittest.mock import MagicMock

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import folder_paths
import server
import safe_comfyui
from safe_comfyui.encrypted_store import SCFS_MAGIC, encrypted_store, is_scfs_file
from safe_comfyui import senc_weights


def _ensure_prompt_server():
    if not hasattr(server.PromptServer, "instance") or server.PromptServer.instance is None:
        loop = asyncio.new_event_loop()
        server.PromptServer(loop, MagicMock())


def _make_minimal_gguf(block_count: int = 12) -> bytes:
    """Build a minimal valid GGUF v3 binary containing llama.block_count metadata."""
    buf = io.BytesIO()
    buf.write(b"GGUF")
    buf.write(struct.pack("<I", 3))  # version
    buf.write(struct.pack("<Q", 0))  # tensor_count
    buf.write(struct.pack("<Q", 1))  # kv_count
    key = b"llama.block_count"
    buf.write(struct.pack("<Q", len(key)))
    buf.write(key)
    buf.write(struct.pack("<I", 4))  # uint32
    buf.write(struct.pack("<I", block_count))
    return buf.getvalue()


def test_version_is_070():
    assert safe_comfyui.__version__ == "0.7.0"


def test_vhs_safe_helpers_scfs_metadata_and_path_guard(tmp_path):
    _ensure_prompt_server()
    cn_root = os.path.join(os.path.dirname(folder_paths.__file__), "custom_nodes")
    if cn_root not in sys.path:
        sys.path.insert(0, cn_root)
    vhs_pkg = os.path.join(cn_root, "ComfyUI-VideoHelperSuite")
    if vhs_pkg not in sys.path:
        sys.path.insert(0, vhs_pkg)

    from videohelpersuite import safe_vhs, utils as vhs_utils

    try:
        # 1. Encrypted mode, preserve metadata (default)
        safe_comfyui.configure(enabled=True, io_mode="encrypted", strip_metadata=False)
        out_png = str(tmp_path / "vhs_frame.png")
        img = Image.new("RGB", (8, 8), color=(10, 20, 30))
        meta = PngInfo()
        meta.add_text("prompt", '{"1": {"text": "secret prompt"}}')
        safe_vhs.vhs_save_pil_image(img, out_png, pnginfo=meta)

        assert is_scfs_file(out_png)
        raw_disk = open(out_png, "rb").read()
        assert raw_disk.startswith(SCFS_MAGIC)
        assert b"secret prompt" not in raw_disk

        dec_img = safe_vhs.vhs_open_pil_image(out_png)
        assert dec_img.size == (8, 8)
        assert "secret prompt" in dec_img.info.get("prompt", "")

        # 2. Encrypted mode, strip metadata
        safe_comfyui.configure(enabled=True, io_mode="encrypted", strip_metadata=True)
        out_png_stripped = str(tmp_path / "vhs_stripped.png")
        safe_vhs.vhs_save_pil_image(img, out_png_stripped, pnginfo=meta)
        assert is_scfs_file(out_png_stripped)
        dec_stripped = safe_vhs.vhs_open_pil_image(out_png_stripped)
        assert "prompt" not in dec_stripped.info

        # 3. Seal plaintext temp file -> SCFS + materialize for read + auto-cleanup
        safe_comfyui.configure(enabled=True, io_mode="encrypted", strip_metadata=False)
        plain_tmp = str(tmp_path / "plain_video.mp4")
        dest_vid = str(tmp_path / "sealed_video.mp4")
        with open(plain_tmp, "wb") as fh:
            fh.write(b"FAKE_MP4_PAYLOAD_123456")
        safe_vhs.vhs_seal_file(plain_tmp, dest_vid)
        assert not os.path.exists(plain_tmp)
        assert is_scfs_file(dest_vid)

        mat_path_seen = None
        with safe_vhs.vhs_materialize_for_read(dest_vid) as mat_path:
            mat_path_seen = mat_path
            assert os.path.isfile(mat_path)
            assert open(mat_path, "rb").read() == b"FAKE_MP4_PAYLOAD_123456"
        assert mat_path_seen is not None and not os.path.exists(mat_path_seen)

        # 4. Plaintext file on disk in safe mode (exercises is_in_memory)
        plain_import = str(tmp_path / "unencrypted_import.mp4")
        with open(plain_import, "wb") as fh:
            fh.write(b"PLAIN_MP4_BYTES")
        with safe_vhs.vhs_materialize_for_read(plain_import) as mat_plain:
            assert mat_plain == plain_import
            assert open(mat_plain, "rb").read() == b"PLAIN_MP4_BYTES"

        # 5. Path containment blocks outside paths AND non-media ComfyUI dirs in safe mode
        outside = os.path.abspath(os.path.join(folder_paths.get_output_directory(), "..", "..", "..", "outside_secret.mp4"))
        assert not vhs_utils.is_safe_path(outside)
        safe_pkg_dir = os.path.dirname(safe_comfyui.__file__)
        assert not vhs_utils.is_safe_path(safe_pkg_dir)
    finally:
        safe_comfyui.reset_config()


def test_easy_use_save_text_scfs_and_append(tmp_path, monkeypatch):
    _ensure_prompt_server()
    cn_root = os.path.join(os.path.dirname(folder_paths.__file__), "custom_nodes")
    if cn_root not in sys.path:
        sys.path.insert(0, cn_root)
    logic_mod = importlib.import_module("ComfyUI-Easy-Use.py.nodes.logic")
    wildcards_mod = importlib.import_module("ComfyUI-Easy-Use.py.libs.wildcards")
    inpaint_mod = importlib.import_module("ComfyUI-Easy-Use.py.nodes.inpaint")
    from safe_comfyui.redactor import redactor
    import torch

    assert hasattr(inpaint_mod.comfy, "utils")

    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(tmp_path))
    try:
        safe_comfyui.configure(enabled=True, io_mode="encrypted", strip_metadata=True)
        logic_mod.saveText.execute("hello secret 1\n", "sub", "note", "txt", True)
        txt_path = str(tmp_path / "sub" / "note.txt")
        assert is_scfs_file(txt_path)
        assert b"hello secret 1" not in open(txt_path, "rb").read()
        assert encrypted_store.read_bytes(txt_path).decode("utf-8") == "hello secret 1\n"

        # Append mode should decrypt, append, and re-encrypt
        logic_mod.saveText.execute("hello secret 2\n", "sub", "note", "txt", False)
        assert is_scfs_file(txt_path)
        assert encrypted_store.read_bytes(txt_path).decode("utf-8") == "hello secret 1\nhello secret 2\n"

        # WebP save with strip_metadata=True must succeed (exif=b"", not exif=None)
        img_tensor = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
        logic_mod.saveText.save_image(
            img_tensor, "strip_test", "webp", 90, None, None,
            output_path=str(tmp_path), lossless_webp=True,
        )
        webp_path = str(tmp_path / "strip_test.webp")
        assert is_scfs_file(webp_path)

        # wildcards.process_with_loras must register secret with redactor without ImportError
        secret_canary = "easy_use_super_secret_prompt_canary_9988"
        wildcards_mod.process_with_loras(secret_canary, None, None, title="test")
        assert "[REDACTED]" in redactor.redact_text(f"log: {secret_canary}")
    finally:
        safe_comfyui.reset_config()


def test_llama_cpp_senc_gguf_layers_and_path_containment(tmp_path):
    cn_root = os.path.join(os.path.dirname(folder_paths.__file__), "custom_nodes")
    if cn_root not in sys.path:
        sys.path.insert(0, cn_root)

    gguf_layers = importlib.import_module("ComfyUI-llama-cpp.support.gguf_layers")
    llama_nodes = importlib.import_module("ComfyUI-llama-cpp.nodes")

    # .senc must be registered in LLM folder extensions
    _, exts = folder_paths.folder_names_and_paths["LLM"]
    assert ".senc" in exts

    # Path traversal must be rejected
    with pytest.raises(ValueError):
        llama_nodes.LLAMA_CPP_STORAGE._resolve_llm_path("../outside.gguf")

    # Encrypt minimal GGUF to .senc and verify get_layer_count + _prepare_model_file
    plain_gguf = str(tmp_path / "tiny_llm.gguf")
    senc_gguf = str(tmp_path / "tiny_llm.senc")
    raw_gguf = _make_minimal_gguf(block_count=12)
    with open(plain_gguf, "wb") as fh:
        fh.write(raw_gguf)

    senc_weights.encrypt_gguf_file(plain_gguf, senc_gguf, passphrase="114514")
    assert senc_weights.is_senc_file(senc_gguf)
    assert gguf_layers.get_layer_count(senc_gguf) == 12

    mat_path = llama_nodes.LLAMA_CPP_STORAGE._prepare_model_file(senc_gguf)
    try:
        assert mat_path != senc_gguf
        assert os.path.isfile(mat_path)
        assert open(mat_path, "rb").read() == raw_gguf
    finally:
        llama_nodes.LLAMA_CPP_STORAGE._cleanup_temp_dirs()
    assert not os.path.exists(mat_path)
