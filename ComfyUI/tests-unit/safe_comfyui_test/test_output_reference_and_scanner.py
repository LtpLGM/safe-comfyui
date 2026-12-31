"""Regression tests for sidebar output references, flow node references, and asset scanner in Safe Mode (v0.2.2)."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer
from blake3 import blake3
from PIL import Image
import pytest
from sqlalchemy import select

import folder_paths
import nodes
import safe_comfyui
import server as server_mod
from app.assets import mode as assets_mode
from app.assets.database.models import Asset, AssetContent
from app.assets.manager import AssetsEnabled
from app.assets.scanner import (
    enrich_assets_batch,
    get_unenriched_assets_for_roots,
    sync_root_safely,
)
from app.assets.services.ingest import register_executed_output
from app.assets.services.lookup import lookup_for_from_hash, lookup_for_view
from app.database.db import create_session, init_db
from comfy.cli_args import args
from comfy_execution.asset_enrichment import register_executed_outputs
from comfy_execution.media_enrichment import enrich_output_with_media_metadata
from safe_comfyui.encrypted_store import SCFS_MAGIC, encrypted_store
from safe_comfyui.redactor import REDACTED_TOKEN, redactor


def _png_bytes(width: int = 20, height: int = 12) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (33, 66, 99)).save(buf, format="PNG")
    return buf.getvalue()


def test_redactor_preserves_output_refs_and_annotated_paths():
    """Redactor must not mangle filename_prefix, annotated [output] paths, or output_ui file locators."""
    redactor.clear()
    try:
        prompt = {
            "1": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": "secret_canary_prompt_xyz"},
            },
            "2": {
                "class_type": "SaveImage",
                "inputs": {"filename_prefix": "custom_prefix/render_job"},
            },
            "3": {
                "class_type": "LoadImage",
                "inputs": {"image": "ComfyUI_00001_.png [output]"},
            },
        }
        extra = {
            "extra_pnginfo": {
                "workflow": {
                    "nodes": [
                        {
                            "id": 1,
                            "type": "CLIPTextEncode",
                            "widgets_values": ["secret_canary_prompt_xyz"],
                        },
                        {
                            "id": 2,
                            "type": "SaveImage",
                            "widgets_values": ["custom_prefix/render_job"],
                        },
                        {
                            "id": 3,
                            "type": "LoadImage",
                            "widgets_values": ["ComfyUI_00001_.png [output]", "image"],
                        },
                    ]
                }
            }
        }

        redactor.register_prompt(prompt, extra)

        # Real prompt text must still be redacted
        assert redactor.redact_text("log: secret_canary_prompt_xyz") == f"log: {REDACTED_TOKEN}"

        # Annotated output reference must NOT be redacted
        assert redactor.redact_text("ComfyUI_00001_.png [output]") == "ComfyUI_00001_.png [output]"

        # output_ui file locators must remain intact even if a prompt contains a matching substring
        output_ui = {
            "images": [
                {
                    "filename": "render_job_00001_.png",
                    "subfolder": "custom_prefix",
                    "type": "output",
                }
            ]
        }
        scrubbed = redactor.redact_obj(output_ui, redact_prompt_inputs=False)
        assert scrubbed["images"][0]["filename"] == "render_job_00001_.png"
        assert scrubbed["images"][0]["subfolder"] == "custom_prefix"
        assert scrubbed["images"][0]["type"] == "output"
    finally:
        redactor.clear()


def test_scanner_preserves_scfs_output_assets_and_plaintext_hash(isolated_comfy_dirs):
    """Background output scan must not split SCFS assets due to 36-byte overhead or float mtime truncation."""
    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True, strip_metadata=False)
    prev_hashing = args.enable_asset_hashing
    args.enable_asset_hashing = True
    try:
        assets_mode.init(args)
        init_db()

        out_path = Path(folder_paths.get_output_directory()) / "ComfyUI_scan_test_00001_.png"
        plain = _png_bytes(32, 24)
        encrypted_store.write_bytes(out_path, plain)
        assert out_path.read_bytes().startswith(SCFS_MAGIC)

        reg = register_executed_output(str(out_path), job_id="job-scan-1")
        assert reg is not None

        # Sync must recognize the registered SCFS file as unchanged (no split_content / is_missing)
        survivors = sync_root_safely("output")
        assert str(out_path.resolve()) in {str(Path(p).resolve()) for p in survivors}

        with create_session() as sess:
            contents = sess.scalars(select(AssetContent)).all()
            assert len(contents) == 1
            assert contents[0].is_missing is False
            assert contents[0].size_bytes == len(plain)

        # Enrich with hashing enabled must compute the plaintext blake3 hash and preserve metadata
        candidates = get_unenriched_assets_for_roots(("output",), compute_hashes=True)
        assert len(candidates) == 1
        enriched_count, failed_ids, _ = enrich_assets_batch(
            candidates, extract_metadata=True, compute_hash=True
        )
        assert enriched_count == 1
        assert failed_ids == []

        expected_hash = f"blake3:{blake3(plain).hexdigest()}"
        with create_session() as sess:
            content = sess.scalars(select(AssetContent)).one()
            asset = sess.scalars(select(Asset)).one()
            assert content.hash == expected_hash
            assert content.size_bytes == len(plain)
            assert asset.mime_type == "image/png"
            assert asset.system_metadata["width"] == 32
            assert asset.system_metadata["height"] == 24
            assert lookup_for_view(sess, expected_hash) is not None
            assert lookup_for_from_hash(sess, expected_hash) is not None
    finally:
        args.enable_asset_hashing = prev_hashing
        assets_mode.init(args)


def test_asset_and_media_enrichment_and_load_image_for_memory_outputs(isolated_comfy_dirs):
    """Memory-backed temp and memory-mode output files must enrich, register, and load via LoadImage."""
    safe_comfyui.configure(enabled=True, io_mode="memory", memory_temp=True, strip_metadata=False)
    init_db()
    asset_mgr = AssetsEnabled(args)

    out_path = Path(folder_paths.get_output_directory()) / "ComfyUI_mem_out_00001_.png"
    temp_path = Path(folder_paths.get_temp_directory()) / "ComfyUI_mem_tmp_00001_.png"
    plain = _png_bytes(18, 14)
    encrypted_store.write_bytes(out_path, plain)
    encrypted_store.write_bytes(temp_path, plain)
    assert not out_path.exists()
    assert not temp_path.exists()

    output_ui = {
        "images": [
            {"filename": out_path.name, "subfolder": "", "type": "output"},
            {"filename": temp_path.name, "subfolder": "", "type": "temp"},
        ]
    }

    with_media = enrich_output_with_media_metadata(output_ui)
    assert with_media["images"][0]["metadata"]["width"] == 18
    assert with_media["images"][0]["metadata"]["height"] == 14
    assert with_media["images"][1]["metadata"]["width"] == 18
    assert with_media["images"][1]["metadata"]["height"] == 14

    enriched = register_executed_outputs(with_media, "job-mem-1", asset_mgr)
    assert "id" in enriched["images"][0]
    assert "id" in enriched["images"][1]

    # Verify LoadImage can validate and load both [output] and [temp] annotated references
    for ref in (f"{out_path.name} [output]", f"{temp_path.name} [temp]"):
        assert nodes.LoadImage.VALIDATE_INPUTS(ref) is True
        img_tensor, mask_tensor = nodes.LoadImage().load_image(ref)
        assert tuple(img_tensor.shape) == (1, 14, 18, 3)


@pytest.mark.asyncio
async def test_post_api_assets_multipart_upload_works_with_memory_temp(isolated_comfy_dirs):
    """POST /api/assets must find the uploaded temp file stored in encrypted_store RAM when memory_temp=True."""
    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True, strip_metadata=False)
    init_db()

    loop = asyncio.get_running_loop()
    asset_mgr = AssetsEnabled(args)
    ps = server_mod.PromptServer(loop, asset_mgr)
    ps.add_routes()

    plain = _png_bytes(16, 16)
    form = FormData()
    form.add_field("file", plain, filename="uploaded_ref.png", content_type="image/png")
    form.add_field("tags", "input")

    async with TestClient(TestServer(ps.app)) as client:
        resp = await client.post("/api/assets", data=form)
        assert resp.status == 201, await resp.text()
        body = await resp.json()
        assert body["name"] == "uploaded_ref.png"
        assert body["size"] == len(plain)
        assert body["metadata"]["width"] == 16
        assert body["metadata"]["height"] == 16
