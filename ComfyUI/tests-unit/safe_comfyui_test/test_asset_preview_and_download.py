"""Regression tests for downloading and previewing generated SCFS images via ComfyUI web APIs."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image
from PIL.PngImagePlugin import PngInfo
import pytest

import folder_paths
import safe_comfyui
import server as server_mod
from app.assets.manager import AssetsEnabled
from app.assets.services.ingest import register_executed_output, register_file_in_place
from app.database.db import init_db
from comfy.cli_args import args
from safe_comfyui.encrypted_store import SCFS_MAGIC, encrypted_store


def _make_test_png_image(width: int = 24, height: int = 16) -> tuple[Image.Image, PngInfo]:
    img = Image.new("RGB", (width, height), (12, 128, 220))
    info = PngInfo()
    info.add_text("prompt", json.dumps({"1": {"inputs": {"text": "canary_asset_prompt"}}}))
    return img, info


@pytest.mark.asyncio
async def test_assets_content_download_and_preview_decrypts_scfs_and_memory(isolated_comfy_dirs):
    """GET /api/assets/{id}/content must return decrypted PNG bytes for both disk SCFS and memory-only assets."""
    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True, strip_metadata=False)
    init_db()

    loop = asyncio.get_running_loop()
    asset_mgr = AssetsEnabled(args)
    ps = server_mod.PromptServer(loop, asset_mgr)
    ps.add_routes()

    # 1. Save an encrypted PNG into output/ and register it as an executed output asset
    out_path = Path(folder_paths.get_output_directory()) / "ComfyUI_asset_test_00001_.png"
    img, pnginfo = _make_test_png_image(24, 16)
    encrypted_store.save_pil_image(img, out_path, format="PNG", pnginfo=pnginfo)

    raw_disk = out_path.read_bytes()
    assert raw_disk.startswith(SCFS_MAGIC), "Generated output image must be SCFS-encrypted on disk"

    reg = register_executed_output(str(out_path), job_id="job-asset-test-1")
    assert reg is not None

    # 2. Save a memory-only PNG in temp/ (never touches disk) and register it
    temp_path = Path(folder_paths.get_temp_directory()) / "ComfyUI_mem_preview_00001_.png"
    encrypted_store.save_pil_image(img, temp_path, format="PNG", pnginfo=pnginfo)
    assert not temp_path.exists(), "Temp preview must stay purely in RAM"
    reg_mem = register_executed_output(str(temp_path), job_id="job-asset-test-2")
    assert reg_mem is not None

    async with TestClient(TestServer(ps.app)) as client:
        # 3. Verify /api/assets/{id} includes extracted image dimensions
        resp_detail = await client.get(f"/api/assets/{reg.id}")
        assert resp_detail.status == 200
        detail = await resp_detail.json()
        assert detail["metadata"]["kind"] == "image"
        assert detail["metadata"]["width"] == 24
        assert detail["metadata"]["height"] == 16

        # 4. Verify /api/assets/{id}/content (download, default attachment) returns valid decrypted PNG
        resp_dl = await client.get(f"/api/assets/{reg.id}/content")
        assert resp_dl.status == 200
        dl_bytes = await resp_dl.read()
        assert dl_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert not dl_bytes.startswith(SCFS_MAGIC)
        assert int(resp_dl.headers["Content-Length"]) == len(dl_bytes)
        with Image.open(io.BytesIO(dl_bytes)) as decoded:
            assert decoded.size == (24, 16)
            assert "prompt" in decoded.text

        # 5. Verify /api/assets/{id}/content?disposition=inline (preview) returns valid decrypted PNG
        resp_inline = await client.get(f"/api/assets/{reg.id}/content?disposition=inline")
        assert resp_inline.status == 200
        inline_bytes = await resp_inline.read()
        assert inline_bytes == dl_bytes
        assert "inline" in resp_inline.headers.get("Content-Disposition", "")

        # 6. Verify strip_metadata=True strips embedded PNG metadata on /api/assets/{id}/content
        safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True, strip_metadata=True)
        resp_stripped = await client.get(f"/api/assets/{reg.id}/content")
        assert resp_stripped.status == 200
        stripped_bytes = await resp_stripped.read()
        with Image.open(io.BytesIO(stripped_bytes)) as decoded_stripped:
            assert decoded_stripped.size == (24, 16)
            assert "prompt" not in decoded_stripped.text
        safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True, strip_metadata=False)

        # 7. Verify memory-only temp asset is also downloadable/previewable via /api/assets/{id}/content
        resp_mem = await client.get(f"/api/assets/{reg_mem.id}/content?disposition=inline")
        assert resp_mem.status == 200
        mem_bytes = await resp_mem.read()
        assert mem_bytes.startswith(b"\x89PNG\r\n\x1a\n")

        # 8. Verify /api/view?filename=...&type=output works for both full and preview modes
        resp_view = await client.get(f"/api/view?filename={out_path.name}&type=output")
        assert resp_view.status == 200
        assert (await resp_view.read()).startswith(b"\x89PNG\r\n\x1a\n")

        resp_view_prev = await client.get(f"/api/view?filename={out_path.name}&type=output&preview=webp;90")
        assert resp_view_prev.status == 200
        prev_bytes = await resp_view_prev.read()
        assert prev_bytes[:4] == b"RIFF" and prev_bytes[8:12] == b"WEBP"


@pytest.mark.asyncio
async def test_view_by_blake3_hash_works_for_scfs_encrypted_image(isolated_comfy_dirs):
    """GET /api/view?filename=blake3:... must resolve SCFS files despite the 36-byte encryption overhead."""
    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True, strip_metadata=False)
    init_db()

    loop = asyncio.get_running_loop()
    asset_mgr = AssetsEnabled(args)
    ps = server_mod.PromptServer(loop, asset_mgr)
    ps.add_routes()

    in_path = Path(folder_paths.get_input_directory()) / "hashed_input_00001_.png"
    img, pnginfo = _make_test_png_image(20, 12)
    encrypted_store.save_pil_image(img, in_path, format="PNG", pnginfo=pnginfo)
    assert in_path.read_bytes().startswith(SCFS_MAGIC)

    upload_res = register_file_in_place(
        abs_path=str(in_path),
        name=in_path.name,
        tags=["input"],
        content_written=True,
    )
    assert upload_res.asset is not None
    assert upload_res.asset.hash is not None
    blake3_hash = upload_res.asset.hash
    assert blake3_hash.startswith("blake3:")

    async with TestClient(TestServer(ps.app)) as client:
        resp = await client.get(f"/api/view?filename={blake3_hash}")
        assert resp.status == 200
        body = await resp.read()
        assert body.startswith(b"\x89PNG\r\n\x1a\n")
        with Image.open(io.BytesIO(body)) as decoded:
            assert decoded.size == (20, 12)
