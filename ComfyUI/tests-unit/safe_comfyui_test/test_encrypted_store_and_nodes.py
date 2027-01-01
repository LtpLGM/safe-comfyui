"""Tests for SCFS encrypted/memory store, metadata stripping, nodes, user/settings, and DB (R2)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image
import pytest
import safetensors.torch
import torch

import nodes
import safe_comfyui
from app import app_settings, user_manager as user_manager_mod
from app.database import db as db_module
from comfy_api.latest import io as comfy_io
from comfy_api.latest._util.geometry_types import File3D
from comfy_api.latest._util.image_types import SVG
from comfy_extras.nodes_images import SaveSVGNode
from comfy_extras.nodes_save_3d import Save3DAdvanced
from comfy_extras.nodes_text import SaveTextNode
from safe_comfyui.encrypted_store import (
    SCFS_MAGIC,
    EncryptedFileStore,
    StoreKeyManager,
    encrypted_store,
    is_scfs_data,
    is_scfs_file,
    strip_image_metadata_bytes,
)

from safe_comfyui_test_helpers import (
    CANARY_PROMPT,
    make_jpeg_bytes,
    make_minimal_exif,
    make_png_bytes,
    make_webp_bytes,
    parse_png_chunk_types,
)


# ---------------------------------------------------------------------------
# M1 Core Unit Tests: SCFS Disk Ciphertext, Memory Mode, Metadata Stripping
# ---------------------------------------------------------------------------


def test_scfs_disk_ciphertext_and_tamper_detection(tmp_path: Path):
    km = StoreKeyManager()
    store = EncryptedFileStore(km, mode="encrypted", memory_temp=True)
    target = tmp_path / "protected" / "secret_payload.bin"
    store.register_protected_dir(tmp_path / "protected")

    plaintext = f"secret-payload-{CANARY_PROMPT}".encode("utf-8")
    store.write_bytes(target, plaintext)

    assert target.is_file()
    assert is_scfs_file(str(target))
    raw_disk = target.read_bytes()
    assert raw_disk.startswith(SCFS_MAGIC)
    assert is_scfs_data(raw_disk)
    assert CANARY_PROMPT.encode("utf-8") not in raw_disk
    assert plaintext not in raw_disk
    assert not list((tmp_path / "protected").glob("*.scfs.tmp"))

    # Round-trip decryption in RAM
    assert store.read_bytes(target) == plaintext
    assert store.getsize(target) == len(plaintext)

    # Bit-flip tamper detection
    tampered = bytearray(raw_disk)
    tampered[-1] ^= 0x01
    target.write_bytes(bytes(tampered))
    with pytest.raises(ValueError, match="authentication failed"):
        store.read_bytes(target)

    # Protected dir transparently accepts imported plaintext by default in safe mode,
    # while still refusing plaintext when allow_plaintext=False is explicitly requested
    safe_comfyui.configure(enabled=True)
    plain_file = tmp_path / "protected" / "unencrypted.txt"
    plain_file.write_bytes(b"plaintext")
    assert store.read_bytes(plain_file) == b"plaintext"
    with pytest.raises(ValueError, match="Refusing to read unencrypted"):
        store.read_bytes(plain_file, allow_plaintext=False)


def test_scfs_memory_mode_zero_disk_writes(tmp_path: Path):
    store = EncryptedFileStore(StoreKeyManager(), mode="memory", memory_temp=True)
    out_dir = tmp_path / "mem_out"
    target = out_dir / "sub" / "hello.txt"

    store.write_text(target, f"hello {CANARY_PROMPT}")

    # Zero physical files or directories created on disk
    assert not out_dir.exists()
    assert not target.exists()
    assert store.exists(target)
    assert store.isfile(target)
    assert store.isdir(out_dir / "sub")
    assert store.read_text(target) == f"hello {CANARY_PROMPT}"
    assert store.scandir_names(out_dir / "sub", files_only=True) == ["hello.txt"]
    assert store.hash_matches(target, f"hello {CANARY_PROMPT}".encode("utf-8"))


@pytest.mark.parametrize("fmt", ["png", "webp", "jpeg", "svg"])
def test_strip_metadata_across_image_formats(tmp_path: Path, fmt: str):
    if fmt == "png":
        raw = make_png_bytes(prompt_meta=CANARY_PROMPT, workflow_meta=f'{{"prompt":"{CANARY_PROMPT}"}}')
        assert CANARY_PROMPT.encode("utf-8") in raw
        cleaned = strip_image_metadata_bytes(raw, "out.png")
        chunk_types = parse_png_chunk_types(cleaned)
        for forbidden in (b"tEXt", b"iTXt", b"zTXt", b"eXIf", b"comf"):
            assert forbidden not in chunk_types
        assert CANARY_PROMPT.encode("utf-8") not in cleaned
        with Image.open(io.BytesIO(cleaned)) as im:
            assert im.size == (16, 16)
            assert not im.info

    elif fmt == "webp":
        exif = make_minimal_exif(CANARY_PROMPT)
        raw = make_webp_bytes(exif_payload=exif)
        assert CANARY_PROMPT.encode("utf-8") in raw
        cleaned = strip_image_metadata_bytes(raw, "out.webp")
        assert CANARY_PROMPT.encode("utf-8") not in cleaned
        assert b"EXIF" not in cleaned
        assert b"XMP " not in cleaned
        with Image.open(io.BytesIO(cleaned)) as im:
            assert im.size == (16, 16)

    elif fmt == "jpeg":
        exif = make_minimal_exif(CANARY_PROMPT)
        raw = make_jpeg_bytes(exif_payload=exif)
        assert CANARY_PROMPT.encode("utf-8") in raw
        cleaned = strip_image_metadata_bytes(raw, "out.jpg")
        assert CANARY_PROMPT.encode("utf-8") not in cleaned
        with Image.open(io.BytesIO(cleaned)) as im:
            assert im.size == (16, 16)

    elif fmt == "svg":
        raw = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16">'
            f'<metadata><![CDATA[{{"prompt": "{CANARY_PROMPT}"}}]]></metadata>'
            f'<!-- {CANARY_PROMPT} -->'
            f'<rect width="16" height="16" fill="red"/></svg>'
        ).encode("utf-8")
        cleaned = strip_image_metadata_bytes(raw, "out.svg")
        assert b"<metadata" not in cleaned.lower()
        assert b"<!--" not in cleaned
        assert CANARY_PROMPT.encode("utf-8") not in cleaned


def test_save_pil_image_strips_metadata_and_encrypts(tmp_path: Path):
    safe_comfyui.configure(enabled=True, strip_metadata=True)
    store = EncryptedFileStore(StoreKeyManager(), mode="encrypted", memory_temp=True)
    out_file = tmp_path / "out.png"
    img = Image.new("RGB", (16, 16), (10, 20, 30))
    from PIL.PngImagePlugin import PngInfo

    bad_info = PngInfo()
    bad_info.add_text("prompt", CANARY_PROMPT)
    store.save_pil_image(img, out_file, format="PNG", pnginfo=bad_info)

    assert is_scfs_file(str(out_file))
    assert CANARY_PROMPT.encode("utf-8") not in out_file.read_bytes()
    decrypted_png = store.read_bytes(out_file)
    assert parse_png_chunk_types(decrypted_png) == [b"IHDR", b"IDAT", b"IEND"]
    assert CANARY_PROMPT.encode("utf-8") not in decrypted_png

    # Default v0.2.0 mode (strip_metadata=False): metadata is preserved inside encrypted SCFS file
    safe_comfyui.configure(enabled=True, strip_metadata=False)
    out_meta = tmp_path / "out_with_meta.png"
    store.save_pil_image(img, out_meta, format="PNG", pnginfo=bad_info)
    assert is_scfs_file(str(out_meta))
    assert CANARY_PROMPT.encode("utf-8") not in out_meta.read_bytes()
    decrypted_meta_png = store.read_bytes(out_meta)
    assert CANARY_PROMPT.encode("utf-8") in decrypted_meta_png


# ---------------------------------------------------------------------------
# M2 Integration Tests: Nodes, UserManager, AppSettings, DB (:memory:)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("io_mode", ["encrypted", "memory"])
def test_save_and_preview_image_nodes_safe_mode(isolated_comfy_dirs, io_mode: str):
    safe_comfyui.configure(enabled=True, io_mode=io_mode, memory_temp=True, strip_metadata=True)
    img_tensor = torch.rand((1, 16, 16, 3), dtype=torch.float32)
    prompt_dict = {"1": {"class_type": "CLIPTextEncode", "inputs": {"text": CANARY_PROMPT}}}
    extra_pnginfo = {"workflow": {"notes": CANARY_PROMPT}}

    saver = nodes.SaveImage()
    res = saver.save_images(img_tensor, filename_prefix="safe_out", prompt=prompt_dict, extra_pnginfo=extra_pnginfo)
    saved_name = res["ui"]["images"][0]["filename"]
    out_path = isolated_comfy_dirs["output"] / saved_name

    if io_mode == "memory":
        assert list(isolated_comfy_dirs["output"].iterdir()) == []
        assert encrypted_store.isfile(out_path)
    else:
        assert out_path.is_file()
        assert is_scfs_file(str(out_path))
        disk_bytes = out_path.read_bytes()
        assert not disk_bytes.startswith(b"\x89PNG")
        assert CANARY_PROMPT.encode("utf-8") not in disk_bytes

    decrypted_png = encrypted_store.read_bytes(out_path)
    chunk_types = parse_png_chunk_types(decrypted_png)
    for forbidden in (b"tEXt", b"iTXt", b"zTXt", b"eXIf", b"comf"):
        assert forbidden not in chunk_types
    assert CANARY_PROMPT.encode("utf-8") not in decrypted_png

    # PreviewImage writes to temp/, which stays in RAM when memory_temp=True
    preview = nodes.PreviewImage()
    prev_res = preview.save_images(img_tensor, prompt=prompt_dict, extra_pnginfo=extra_pnginfo)
    prev_name = prev_res["ui"]["images"][0]["filename"]
    prev_path = isolated_comfy_dirs["temp"] / prev_name
    assert list(isolated_comfy_dirs["temp"].iterdir()) == []
    assert encrypted_store.isfile(prev_path)
    prev_png = encrypted_store.read_bytes(prev_path)
    assert CANARY_PROMPT.encode("utf-8") not in prev_png


def test_save_svg_and_save_text_nodes_safe_mode(isolated_comfy_dirs):
    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True, strip_metadata=True)

    # SaveSVGNode must strip <metadata> and write ciphertext via encrypted_store
    svg_src = (
        b'<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16">'
        b'<rect width="16" height="16" fill="blue"/></svg>'
    )
    svg_obj = SVG([io.BytesIO(svg_src)])
    svg_cls = type("_SaveSVGClone", (SaveSVGNode,), {})
    svg_cls.hidden = comfy_io.HiddenHolder.from_dict({
        "PROMPT": {"1": {"class_type": "CLIPTextEncode", "inputs": {"text": CANARY_PROMPT}}},
        "EXTRA_PNGINFO": {"workflow": {"secret": CANARY_PROMPT}},
    })
    svg_out = svg_cls.execute(svg=svg_obj, filename_prefix="safe_svg")
    svg_file = svg_out.ui["images"][0]["filename"] if "images" in svg_out.ui else svg_out.ui["files"][0].filename
    # Locate saved file via encrypted_store in output/
    out_files = encrypted_store.scandir_names(isolated_comfy_dirs["output"], files_only=True)
    svg_matches = [f for f in out_files if f.endswith(".svg")]
    assert len(svg_matches) == 1, f"Expected 1 SVG file, got {out_files} (ui={svg_out.ui})"
    svg_path = isolated_comfy_dirs["output"] / svg_matches[0]
    assert is_scfs_file(str(svg_path))
    assert CANARY_PROMPT.encode("utf-8") not in svg_path.read_bytes()
    dec_svg = encrypted_store.read_bytes(svg_path)
    assert b"<metadata" not in dec_svg.lower()
    assert CANARY_PROMPT.encode("utf-8") not in dec_svg

    # SaveTextNode writes ciphertext via encrypted_store
    SaveTextNode.execute(text=f"Text output: {CANARY_PROMPT}", filename_prefix="safe_txt", format="txt")
    txt_matches = [
        f for f in encrypted_store.scandir_names(isolated_comfy_dirs["output"], files_only=True) if f.endswith(".txt")
    ]
    assert len(txt_matches) == 1
    txt_path = isolated_comfy_dirs["output"] / txt_matches[0]
    assert is_scfs_file(str(txt_path))
    assert CANARY_PROMPT.encode("utf-8") not in txt_path.read_bytes()
    assert encrypted_store.read_text(txt_path) == f"Text output: {CANARY_PROMPT}"


def test_save_and_load_latent_and_load_image_nodes_safe_mode(isolated_comfy_dirs):
    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True, strip_metadata=True)

    # SaveLatent -> encrypted_store -> copy to input/ -> LoadLatent
    latent_tensor = torch.randn((1, 16, 2, 2), dtype=torch.float32)
    prompt_dict = {"1": {"class_type": "CLIPTextEncode", "inputs": {"text": CANARY_PROMPT}}}
    save_lat = nodes.SaveLatent()
    save_lat.save({"samples": latent_tensor}, filename_prefix="safe_lat", prompt=prompt_dict)

    lat_files = [
        f for f in encrypted_store.scandir_names(isolated_comfy_dirs["output"], files_only=True) if f.endswith(".latent")
    ]
    assert len(lat_files) == 1
    lat_out_path = isolated_comfy_dirs["output"] / lat_files[0]
    assert is_scfs_file(str(lat_out_path))
    assert CANARY_PROMPT.encode("utf-8") not in lat_out_path.read_bytes()

    # Decrypted safetensors bytes must contain no prompt metadata
    dec_lat_bytes = encrypted_store.read_bytes(lat_out_path)
    assert CANARY_PROMPT.encode("utf-8") not in dec_lat_bytes

    # Move encrypted latent into input/ and load via LoadLatent
    lat_in_path = isolated_comfy_dirs["input"] / "in_test.latent"
    encrypted_store.write_bytes(lat_in_path, dec_lat_bytes)
    loader = nodes.LoadLatent()
    (loaded_samples,) = loader.load("in_test.latent")
    assert torch.allclose(loaded_samples["samples"], latent_tensor)

    # Store an encrypted PNG in input/ and verify LoadImage reads it cleanly
    png_bytes = make_png_bytes(16, 16, (100, 150, 200))
    in_png_path = isolated_comfy_dirs["input"] / "in_img.png"
    encrypted_store.write_bytes(in_png_path, png_bytes)
    assert is_scfs_file(str(in_png_path))

    img_loader = nodes.LoadImage()
    img_out, mask_out = img_loader.load_image("in_img.png")
    assert tuple(img_out.shape) == (1, 16, 16, 3)
    assert img_loader.IS_CHANGED("in_img.png")


@pytest.mark.asyncio
async def test_user_manager_and_app_settings_encrypted_on_disk(isolated_comfy_dirs):
    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True)
    um = user_manager_mod.UserManager()

    app = web.Application()
    routes = web.RouteTableDef()
    um.add_routes(routes)
    app.add_routes(routes)

    async with TestClient(TestServer(app)) as client:
        wf_payload = {
            "nodes": [{"id": 1, "type": "CLIPTextEncode", "widgets_values": [CANARY_PROMPT]}]
        }
        resp = await client.post("/userdata/workflows%2Fsecret.json", json=wf_payload)
        assert resp.status == 200

        resp_get = await client.get("/userdata/workflows%2Fsecret.json")
        assert resp_get.status == 200
        assert await resp_get.json() == wf_payload

        resp_s = await client.post("/settings", json={"theme": "dark", "note": CANARY_PROMPT})
        assert resp_s.status == 200
        resp_sg = await client.get("/settings")
        assert resp_sg.status == 200
        assert (await resp_sg.json())["note"] == CANARY_PROMPT

    # Verify zero plaintext canary anywhere under user/ directory on disk
    for path in isolated_comfy_dirs["user"].rglob("*"):
        if path.is_file():
            raw = path.read_bytes()
            assert is_scfs_file(str(path)), f"Unencrypted user file on disk: {path}"
            assert CANARY_PROMPT.encode("utf-8") not in raw


@pytest.mark.asyncio
async def test_imported_unencrypted_and_encrypted_workflows_and_data_load_cleanly(isolated_comfy_dirs):
    """v0.2.3 regression: imported unencrypted workflows/settings/inputs must load alongside SCFS-encrypted ones."""
    from app.assets.services.snapshot_hash import snapshot_hash

    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True)

    user_default_dir = isolated_comfy_dirs["user"] / "default"
    workflows_dir = user_default_dir / "workflows"
    workflows_dir.mkdir(parents=True, exist_ok=True)

    # 1. Drop an unencrypted workflow JSON directly on disk (simulating user import)
    plain_wf_payload = {"nodes": [{"id": 1, "type": "EmptyLatentImage", "widgets_values": [512, 512, 1]}]}
    plain_wf_path = workflows_dir / "imported_plain.json"
    plain_wf_path.write_text(json.dumps(plain_wf_payload), encoding="utf-8")
    assert not is_scfs_file(str(plain_wf_path))

    # 2. Drop an SCFS-encrypted workflow JSON on disk
    enc_wf_payload = {"nodes": [{"id": 2, "type": "CLIPTextEncode", "widgets_values": ["encrypted_flow"]}]}
    enc_wf_path = workflows_dir / "imported_encrypted.json"
    encrypted_store.write_json(enc_wf_path, enc_wf_payload)
    assert is_scfs_file(str(enc_wf_path))

    # 3. Drop a tampered SCFS workflow JSON on disk (must still fail safely with 404)
    tampered_wf_path = workflows_dir / "tampered_encrypted.json"
    tampered_bytes = bytearray(enc_wf_path.read_bytes())
    tampered_bytes[-1] ^= 0xFF
    tampered_wf_path.write_bytes(bytes(tampered_bytes))

    # 4. Drop an unencrypted comfy.settings.json directly on disk
    plain_settings_path = user_default_dir / "comfy.settings.json"
    plain_settings_path.write_text(json.dumps({"Comfy.Locale": "zh"}), encoding="utf-8")

    um = user_manager_mod.UserManager()
    app = web.Application()
    routes = web.RouteTableDef()
    um.add_routes(routes)
    app.add_routes(routes)

    async with TestClient(TestServer(app)) as client:
        # Both workflows are listed
        list_resp = await client.get("/userdata?dir=workflows")
        assert list_resp.status == 200
        listed = await list_resp.json()
        assert "imported_plain.json" in listed
        assert "imported_encrypted.json" in listed

        # Unencrypted workflow loads with 200 (previously 404)
        plain_resp = await client.get("/userdata/workflows%2Fimported_plain.json")
        assert plain_resp.status == 200
        assert await plain_resp.json() == plain_wf_payload

        # Encrypted workflow also loads with 200
        enc_resp = await client.get("/userdata/workflows%2Fimported_encrypted.json")
        assert enc_resp.status == 200
        assert await enc_resp.json() == enc_wf_payload

        # Tampered SCFS workflow still returns 404
        tampered_resp = await client.get("/userdata/workflows%2Ftampered_encrypted.json")
        assert tampered_resp.status == 404

        # Unencrypted settings file loads cleanly
        settings_resp = await client.get("/settings")
        assert settings_resp.status == 200
        assert (await settings_resp.json())["Comfy.Locale"] == "zh"

        # Re-saving the imported workflow through ComfyUI encrypts it on disk
        updated_wf = {"nodes": [{"id": 1, "type": "EmptyLatentImage", "widgets_values": [768, 768, 1]}]}
        save_resp = await client.post("/userdata/workflows%2Fimported_plain.json", json=updated_wf)
        assert save_resp.status == 200
        assert is_scfs_file(str(plain_wf_path))
        reload_resp = await client.get("/userdata/workflows%2Fimported_plain.json")
        assert reload_resp.status == 200
        assert await reload_resp.json() == updated_wf

    # 5. Unencrypted imported PNG in input/ loads via LoadImage & hashes via snapshot_hash
    plain_png_bytes = make_png_bytes(16, 16, (10, 20, 30))
    plain_in_png = isolated_comfy_dirs["input"] / "imported_plain_img.png"
    plain_in_png.write_bytes(plain_png_bytes)
    assert not is_scfs_file(str(plain_in_png))

    img_loader = nodes.LoadImage()
    img_out, _ = img_loader.load_image("imported_plain_img.png")
    assert tuple(img_out.shape) == (1, 16, 16, 3)
    assert img_loader.IS_CHANGED("imported_plain_img.png")

    snap_res = snapshot_hash(str(plain_in_png))
    assert snap_res is not None
    assert snap_res[1].st_size == len(plain_png_bytes)


def test_database_url_forced_to_memory_in_safe_mode(isolated_comfy_dirs, monkeypatch: pytest.MonkeyPatch):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    monkeypatch.setattr(db_module.args, "database_url", f"sqlite:///{isolated_comfy_dirs['user'] / 'comfyui.db'}")
    url = db_module.get_database_url()
    assert url == "sqlite:///:memory:"
    assert not (isolated_comfy_dirs["user"] / "comfyui.db").exists()


@pytest.mark.parametrize("io_mode", ["encrypted", "memory"])
def test_save_3d_advanced_uses_encrypted_store_in_safe_mode(isolated_comfy_dirs, io_mode: str):
    safe_comfyui.configure(enabled=True, io_mode=io_mode, memory_temp=True, strip_metadata=True)
    glb_payload = b"glTF" + b"\x02\x00\x00\x00" + f"MESH_DATA_{CANARY_PROMPT}".encode("utf-8")
    file3d = File3D(io.BytesIO(glb_payload), file_format="glb")

    Save3DAdvanced.execute(
        model_3d=file3d,
        viewport_state={},
        width=64,
        height=64,
        filename_prefix="safe_3d",
    )

    out_files = [
        f for f in encrypted_store.scandir_names(isolated_comfy_dirs["output"], files_only=True) if f.endswith(".glb")
    ]
    assert len(out_files) == 1
    out_path = isolated_comfy_dirs["output"] / out_files[0]

    if io_mode == "memory":
        assert [p for p in isolated_comfy_dirs["output"].rglob("*") if p.is_file()] == []
        assert encrypted_store.isfile(out_path)
    else:
        assert out_path.is_file()
        assert is_scfs_file(str(out_path))
        disk_bytes = out_path.read_bytes()
        assert not disk_bytes.startswith(b"glTF")
        assert CANARY_PROMPT.encode("utf-8") not in disk_bytes

    assert encrypted_store.read_bytes(out_path) == glb_payload


@pytest.mark.asyncio
async def test_app_settings_populates_installed_version_for_link_release_search_box(isolated_comfy_dirs):
    """v0.3.1 regression: missing Comfy.InstalledVersion must be populated so
    Comfy.LinkRelease.Action defaults to 'search box' instead of 'context menu'."""
    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True)
    um = user_manager_mod.UserManager()

    app = web.Application()
    routes = web.RouteTableDef()
    um.add_routes(routes)
    app.add_routes(routes)

    async with TestClient(TestServer(app)) as client:
        # 1. Fresh/empty user dir still returns Comfy.InstalledVersion >= 1.24.1
        resp = await client.get("/settings")
        assert resp.status == 200
        data = await resp.json()
        installed = data.get("Comfy.InstalledVersion")
        assert isinstance(installed, str) and installed
        major_minor_patch = tuple(int(p) for p in installed.split(".")[:3])
        assert major_minor_patch >= (1, 24, 1)

        # 2. Imported settings without Comfy.InstalledVersion keeps user keys and fills InstalledVersion
        user_default_dir = isolated_comfy_dirs["user"] / "default"
        user_default_dir.mkdir(parents=True, exist_ok=True)
        (user_default_dir / "comfy.settings.json").write_text(
            json.dumps({"Comfy.TutorialCompleted": True}), encoding="utf-8"
        )
        resp2 = await client.get("/settings")
        assert resp2.status == 200
        data2 = await resp2.json()
        assert data2["Comfy.TutorialCompleted"] is True
        assert data2["Comfy.InstalledVersion"] == installed

        # 3. Explicit user settings (including explicit LinkRelease.Action or InstalledVersion) are preserved
        resp3 = await client.post(
            "/settings",
            json={
                "Comfy.InstalledVersion": "1.20.0",
                "Comfy.LinkRelease.Action": "context menu",
            },
        )
        assert resp3.status == 200
        resp4 = await client.get("/settings")
        assert resp4.status == 200
        data4 = await resp4.json()
        assert data4["Comfy.InstalledVersion"] == "1.20.0"
        assert data4["Comfy.LinkRelease.Action"] == "context menu"
