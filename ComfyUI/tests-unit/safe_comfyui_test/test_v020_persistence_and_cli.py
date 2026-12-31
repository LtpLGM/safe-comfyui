"""v0.2.0 tests: cross-restart persistence, metadata preservation, SCLG encrypted logs, default 114514 weights, and safe_crypto CLI."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
from PIL.PngImagePlugin import PngInfo
import pytest
from safetensors.torch import load_file, save_file
import torch

import safe_comfyui
from safe_comfyui import DEFAULT_SAFE_PASSPHRASE
from safe_comfyui.encrypted_log import EncryptedLogFileHandler, decrypt_log_file, is_sclg_file
from safe_comfyui.encrypted_store import (
    EncryptedFileStore,
    StoreKeyManager,
    decrypt_file_scfs,
    encrypt_file_scfs,
    is_scfs_file,
)
from safe_comfyui.senc_weights import (
    DEFAULT_WEIGHT_PASSPHRASE,
    decrypt_weights_file,
    encrypt_weights_file,
    is_senc_file,
)

COMFY_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = COMFY_ROOT.parent
CRYPTO_SCRIPT = WORKSPACE_ROOT / "scripts" / "safe_crypto.py"


def test_version_and_default_passphrase():
    import comfyui_version

    assert safe_comfyui.__version__ == "0.3.0"
    assert safe_comfyui.get_comfyui_version() == comfyui_version.__version__
    assert safe_comfyui.__version__ in safe_comfyui.format_version_banner()
    assert comfyui_version.__version__ in safe_comfyui.format_version_banner()
    assert DEFAULT_SAFE_PASSPHRASE == "114514"
    assert DEFAULT_WEIGHT_PASSPHRASE == "114514"

    proc = subprocess.run(
        [sys.executable, str(COMFY_ROOT / "main.py"), "--safe-version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert f"Safe-ComfyUI {safe_comfyui.__version__}" in proc.stdout
    assert f"ComfyUI {comfyui_version.__version__}" in proc.stdout


@pytest.mark.asyncio
async def test_web_ui_and_system_stats_display_both_versions(isolated_comfy_dirs):
    """GET / and GET /system_stats must explicitly expose both ComfyUI and Safe-ComfyUI versions."""
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    from app.assets.manager import NoAssets
    from comfy.cli_args import args as comfy_args
    import comfyui_version
    import server as server_mod

    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True)
    ps = server_mod.PromptServer(asyncio.get_running_loop(), NoAssets(comfy_args))
    ps.add_routes()

    async with TestClient(TestServer(ps.app)) as client:
        stats_resp = await client.get("/system_stats")
        assert stats_resp.status == 200
        stats = await stats_resp.json()
        assert stats["system"]["comfyui_version"] == comfyui_version.__version__
        assert stats["system"]["safe_comfyui_version"] == safe_comfyui.__version__

        root_resp = await client.get("/")
        assert root_resp.status == 200
        html = await root_resp.text()
        assert f"<title>Safe-ComfyUI v{safe_comfyui.__version__} | ComfyUI v{comfyui_version.__version__}</title>" in html
        assert 'id="safe-comfyui-version-badge"' in html
        assert f"Safe-ComfyUI v{safe_comfyui.__version__}" in html
        assert f"ComfyUI v{comfyui_version.__version__}" in html


def test_cross_restart_workflow_and_output_persistence(tmp_path: Path):
    """Files encrypted by one StoreKeyManager instance must be transparently readable by a fresh instance."""
    workflow_path = tmp_path / "user" / "default" / "workflows" / "my_flow.json"
    output_png = tmp_path / "output" / "ComfyUI_00001_.png"

    wf_payload = {"nodes": [{"id": 1, "widgets_values": ["secret_prompt_cross_restart"]}]}
    img = Image.new("RGB", (16, 16), (40, 80, 120))
    pnginfo = PngInfo()
    pnginfo.add_text("prompt", json.dumps({"1": {"text": "secret_prompt_cross_restart"}}))

    # Simulate Process 1
    safe_comfyui.configure(enabled=True, io_mode="encrypted", strip_metadata=False)
    store1 = EncryptedFileStore(StoreKeyManager(), mode="encrypted", memory_temp=True)
    store1.write_json(workflow_path, wf_payload)
    store1.save_pil_image(img, output_png, format="PNG", pnginfo=pnginfo)

    # Disk must contain ciphertext only, zero plaintext
    assert is_scfs_file(str(workflow_path))
    assert is_scfs_file(str(output_png))
    assert b"secret_prompt_cross_restart" not in workflow_path.read_bytes()
    assert b"secret_prompt_cross_restart" not in output_png.read_bytes()

    # Simulate Process 2 (fresh StoreKeyManager after restart)
    store2 = EncryptedFileStore(StoreKeyManager(), mode="encrypted", memory_temp=True)
    assert store2.read_json(workflow_path) == wf_payload
    dec_png_bytes = store2.read_bytes(output_png)
    with Image.open(io.BytesIO(dec_png_bytes)) as im:
        assert im.size == (16, 16)
        assert "secret_prompt_cross_restart" in im.info.get("prompt", "")


def test_senc_default_114514_encrypt_and_decrypt_back_to_safetensors(tmp_path: Path):
    src = tmp_path / "tiny.safetensors"
    senc = tmp_path / "tiny.senc"
    restored = tmp_path / "tiny_restored.safetensors"

    tensors = {
        "linear.weight": torch.randn(8, 8, dtype=torch.float32),
        "linear.bias": torch.randn(8, dtype=torch.float32),
    }
    save_file(tensors, str(src), metadata={"author": "unit-test"})

    encrypt_weights_file(src, senc, kdf_n_log2=10)
    assert is_senc_file(senc)
    assert hashlib.sha256(src.read_bytes()).hexdigest() != hashlib.sha256(senc.read_bytes()).hexdigest()

    decrypt_weights_file(senc, restored)
    restored_sd = load_file(str(restored))
    assert set(restored_sd.keys()) == set(tensors.keys())
    for k, v in tensors.items():
        assert torch.equal(restored_sd[k], v)


def test_safe_crypto_cli_single_file_and_wildcard_batch(tmp_path: Path):
    # Prepare mixed directory: 2 weights, 2 images, 1 json workflow, 1 encrypted log
    models_dir = tmp_path / "models"
    sub_dir = models_dir / "loras"
    sub_dir.mkdir(parents=True)
    w1 = models_dir / "a_model.safetensors"
    w2 = sub_dir / "b_lora.safetensors"
    save_file({"a": torch.ones(4, 4)}, str(w1))
    save_file({"b": torch.zeros(4, 4)}, str(w2))

    out_dir = tmp_path / "output"
    out_dir.mkdir()
    img1 = out_dir / "ComfyUI_00001_.png"
    img2 = out_dir / "other_note.txt"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(img1, format="PNG")
    img2.write_text("plain note", encoding="utf-8")

    # 1. Batch encrypt weights recursively with wildcard -p "*.safetensors"
    r1 = subprocess.run(
        [sys.executable, str(CRYPTO_SCRIPT), "encrypt", str(models_dir), "-p", "*.safetensors", "-r"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r1.returncode == 0, r1.stderr + r1.stdout
    assert is_senc_file(models_dir / "a_model.senc")
    assert is_senc_file(sub_dir / "b_lora.senc")

    # 2. Idempotent re-run skips already-encrypted .senc files
    r2 = subprocess.run(
        [sys.executable, str(CRYPTO_SCRIPT), "encrypt", str(models_dir), "-p", "*.senc", "-r"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r2.returncode == 0
    assert "跳过 2" in r2.stdout

    # 3. Batch decrypt *.senc into separate output dir preserving relative paths
    dec_models = tmp_path / "dec_models"
    r3 = subprocess.run(
        [
            sys.executable,
            str(CRYPTO_SCRIPT),
            "decrypt",
            str(models_dir),
            "-p",
            "*.senc",
            "-r",
            "-o",
            str(dec_models),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r3.returncode == 0, r3.stderr + r3.stdout
    assert torch.equal(load_file(str(dec_models / "a_model.safetensors"))["a"], torch.ones(4, 4))
    assert torch.equal(load_file(str(dec_models / "loras" / "b_lora.safetensors"))["b"], torch.zeros(4, 4))

    # 4. Wildcard in-place encrypt ONLY ComfyUI_*.png (leaving other_note.txt untouched)
    r4 = subprocess.run(
        [
            sys.executable,
            str(CRYPTO_SCRIPT),
            "encrypt",
            str(out_dir),
            "-p",
            "ComfyUI_*.png",
            "--in-place",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r4.returncode == 0, r4.stderr + r4.stdout
    assert is_scfs_file(str(img1))
    assert not is_scfs_file(str(img2))

    # 5. Decrypt ComfyUI_*.png to decrypted folder and verify valid PNG
    dec_out = tmp_path / "dec_out"
    r5 = subprocess.run(
        [
            sys.executable,
            str(CRYPTO_SCRIPT),
            "decrypt",
            str(out_dir),
            "-p",
            "ComfyUI_*.png",
            "-o",
            str(dec_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r5.returncode == 0, r5.stderr + r5.stdout
    with Image.open(dec_out / "ComfyUI_00001_.png") as im:
        assert im.size == (8, 8)

    # 6. Single-file SCLG encrypted log decryption via CLI
    enc_log = tmp_path / "comfyui_detail.log"
    handler = EncryptedLogFileHandler(enc_log)
    handler.write_raw_text("[INFO] sensitive_prompt_inside_log\n")
    handler.close()
    assert is_sclg_file(enc_log)
    assert b"sensitive_prompt_inside_log" not in enc_log.read_bytes()

    dec_log = tmp_path / "comfyui_detail.plain.log"
    r6 = subprocess.run(
        [sys.executable, str(CRYPTO_SCRIPT), "decrypt", str(enc_log), "-o", str(dec_log)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r6.returncode == 0, r6.stderr + r6.stdout
    assert "sensitive_prompt_inside_log" in dec_log.read_text(encoding="utf-8")
