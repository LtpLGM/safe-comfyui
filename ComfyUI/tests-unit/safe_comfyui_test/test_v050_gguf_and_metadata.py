"""Tests for Safe-ComfyUI v0.5.0: ComfyUI-GGUF encrypted weight support & V3 output metadata preservation."""

from __future__ import annotations

import importlib
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import av
import gguf
import numpy as np
from PIL import Image
import pytest
import torch

import folder_paths
import safe_comfyui
from safe_comfyui import senc_weights
from safe_comfyui.encrypted_store import SCFS_MAGIC, encrypt_file_scfs, encrypted_store
from comfy_api.latest._io import FolderType
from comfy_api.latest._ui import AudioSaveHelper, ImageSaveHelper


def _write_sample_gguf(path: Path, arch: str = "flux") -> tuple[dict[str, np.ndarray], str]:
    writer = gguf.GGUFWriter(str(path), arch=arch)
    writer.add_string("general.name", "safe-comfyui-test-gguf-canary")
    w1 = np.arange(24, dtype=np.float32).reshape(4, 6)
    w2 = np.linspace(-1.0, 1.0, 12, dtype=np.float16).reshape(3, 4)
    writer.add_tensor("model.diffusion_model.layer0.weight", w1)
    writer.add_tensor("model.diffusion_model.layer1.weight", w2)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return {"layer0.weight": w1, "layer1.weight": w2}, "safe-comfyui-test-gguf-canary"


def test_version_is_050():
    assert safe_comfyui.__version__ == "0.5.0"


def test_senc_gguf_roundtrip_and_cli(tmp_path: Path):
    src_gguf = tmp_path / "sample_flux.gguf"
    dst_senc = tmp_path / "sample_flux.senc"
    restored_gguf = tmp_path / "restored_flux.gguf"

    _write_sample_gguf(src_gguf, arch="flux")
    orig_bytes = src_gguf.read_bytes()
    assert orig_bytes[:4] == b"GGUF"

    # Encrypt GGUF into SENC container
    senc_weights.encrypt_weights_file(src_gguf, dst_senc, kdf_n_log2=10)
    enc_bytes = dst_senc.read_bytes()
    assert enc_bytes[:4] == senc_weights.SENC_MAGIC
    assert b"GGUF" not in enc_bytes
    assert b"safe-comfyui-test-gguf-canary" not in enc_bytes
    assert senc_weights.peek_senc_container_kind(dst_senc) == "gguf"

    # Verify & decrypt bit-for-bit
    assert senc_weights.verify_weights_file(dst_senc, src_gguf) is True
    senc_weights.decrypt_weights_file(dst_senc, restored_gguf)
    assert restored_gguf.read_bytes() == orig_bytes

    # safe_crypto.py CLI batch support for .gguf -> .senc -> .gguf
    import sys

    repo_root = Path(__file__).resolve().parents[3]
    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import safe_crypto

    cli_dir = tmp_path / "cli_models"
    cli_dir.mkdir()
    cli_src = cli_dir / "tiny.gguf"
    cli_src.write_bytes(orig_bytes)

    enc_stats = safe_crypto.process_batch("encrypt", str(cli_src), n_log2=10)
    assert enc_stats["processed"] == 1
    cli_senc = cli_dir / "tiny.senc"
    assert cli_senc.is_file()

    out_dir = tmp_path / "cli_out"
    out_dir.mkdir()
    dec_stats = safe_crypto.process_batch("decrypt", str(cli_senc), out=str(out_dir))
    assert dec_stats["processed"] == 1
    cli_dec = out_dir / "tiny.gguf"
    assert cli_dec.is_file()
    assert cli_dec.read_bytes() == orig_bytes


def test_comfyui_gguf_loads_plain_senc_and_scfs(tmp_path: Path):
    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True, strip_metadata=False)

    gguf_pkg = importlib.import_module("custom_nodes.ComfyUI-GGUF")
    gguf_loader = importlib.import_module("custom_nodes.ComfyUI-GGUF.loader")

    expected_nodes = {
        "UnetLoaderGGUF",
        "UnetLoaderGGUFAdvanced",
        "CLIPLoaderGGUF",
        "DualCLIPLoaderGGUF",
        "TripleCLIPLoaderGGUF",
        "QuadrupleCLIPLoaderGGUF",
    }
    assert expected_nodes.issubset(set(gguf_pkg.NODE_CLASS_MAPPINGS.keys()))
    assert ".gguf" in folder_paths.folder_names_and_paths["unet_gguf"][1]
    assert ".senc" in folder_paths.folder_names_and_paths["unet_gguf"][1]
    assert ".gguf" in folder_paths.folder_names_and_paths["clip_gguf"][1]
    assert ".senc" in folder_paths.folder_names_and_paths["clip_gguf"][1]

    plain_gguf = tmp_path / "model_plain.gguf"
    senc_gguf = tmp_path / "model_encrypted.senc"
    scfs_gguf = tmp_path / "model_scfs.gguf"
    senc_st = tmp_path / "regular_st.senc"

    expected_arrays, canary_name = _write_sample_gguf(plain_gguf, arch="flux")
    senc_weights.encrypt_weights_file(plain_gguf, senc_gguf, kdf_n_log2=10)
    encrypt_file_scfs(plain_gguf, scfs_gguf)
    senc_weights.encrypt_state_dict({"w": torch.ones(2, 2)}, senc_st, kdf_n_log2=10)

    assert scfs_gguf.read_bytes()[:4] == SCFS_MAGIC
    assert gguf_loader.is_gguf_weight_path(plain_gguf) is True
    assert gguf_loader.is_gguf_weight_path(senc_gguf) is True
    assert gguf_loader.is_gguf_weight_path(scfs_gguf) is True
    assert gguf_loader.is_gguf_weight_path(senc_st) is False

    for candidate in (plain_gguf, senc_gguf, scfs_gguf):
        sd, extra = gguf_loader.gguf_sd_loader(str(candidate))
        assert extra["arch_str"] == "flux"
        assert extra["metadata"].get("general.name") == canary_name
        assert set(sd.keys()) == set(expected_arrays.keys())
        for k, expected_np in expected_arrays.items():
            assert torch.equal(sd[k].as_subclass(torch.Tensor), torch.from_numpy(expected_np))


def _make_fake_v3_node(prompt_obj: dict, extra_pnginfo: dict):
    class FakeV3Node:
        hidden = SimpleNamespace(prompt=prompt_obj, extra_pnginfo=extra_pnginfo)

    return FakeV3Node


def test_v3_ui_helpers_preserve_and_strip_metadata_in_encrypted_outputs(isolated_comfy_dirs):
    out_dir = Path(isolated_comfy_dirs["output"])
    prompt_obj = {"1": {"class_type": "CLIPTextEncode", "inputs": {"text": "v050-metadata-canary-prompt"}}}
    extra_pnginfo = {"workflow": {"id": "wf-v050", "nodes": [{"id": 1, "widgets_values": ["v050-workflow-canary"]}]}}
    fake_cls = _make_fake_v3_node(prompt_obj, extra_pnginfo)

    # 1. Default Safe Mode (strip_metadata=False): metadata MUST be written into encrypted outputs
    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True, strip_metadata=False)

    img_batch = torch.rand(2, 16, 16, 3, dtype=torch.float32)

    # 1a. ImageSaveHelper.save_images (PNG)
    png_res = ImageSaveHelper.save_images(img_batch[:1], "v3_png", FolderType.output, cls=fake_cls)
    png_path = out_dir / png_res[0].filename
    disk_bytes = png_path.read_bytes()
    assert disk_bytes[:4] == SCFS_MAGIC
    assert b"v050-metadata-canary-prompt" not in disk_bytes
    dec_png = Image.open(BytesIO(encrypted_store.read_bytes(png_path)))
    assert json.loads(dec_png.info["prompt"]) == prompt_obj
    assert json.loads(dec_png.info["workflow"]) == extra_pnginfo["workflow"]

    # 1b. ImageSaveHelper.save_animated_png (APNG)
    apng_res = ImageSaveHelper.save_animated_png(img_batch, "v3_apng", FolderType.output, cls=fake_cls, fps=6.0, compress_level=4)
    apng_path = out_dir / apng_res.filename
    apng_disk = apng_path.read_bytes()
    assert apng_disk[:4] == SCFS_MAGIC
    assert b"v050-metadata-canary-prompt" not in apng_disk
    apng_plain = encrypted_store.read_bytes(apng_path)
    assert b"v050-metadata-canary-prompt" in apng_plain
    assert b"v050-workflow-canary" in apng_plain

    # 1c. ImageSaveHelper.save_animated_webp (WebP)
    webp_res = ImageSaveHelper.save_animated_webp(
        img_batch, "v3_webp", FolderType.output, cls=fake_cls, fps=6.0, lossless=True, quality=80, method=4
    )
    webp_path = out_dir / webp_res.filename
    webp_disk = webp_path.read_bytes()
    assert webp_disk[:4] == SCFS_MAGIC
    assert b"v050-metadata-canary-prompt" not in webp_disk
    webp_plain = encrypted_store.read_bytes(webp_path)
    webp_img = Image.open(BytesIO(webp_plain))
    exif = webp_img.getexif()
    assert "v050-metadata-canary-prompt" in str(exif.get(0x0110, ""))
    assert "v050-workflow-canary" in str(exif.get(0x010F, ""))

    # 1d. AudioSaveHelper.save_audio (FLAC)
    waveform = torch.zeros(1, 1, 1600, dtype=torch.float32)
    audio = {"waveform": waveform, "sample_rate": 16000}
    audio_res = AudioSaveHelper.save_audio(audio, "v3_audio", FolderType.output, cls=fake_cls, format="flac")
    audio_path = out_dir / audio_res[0].filename
    audio_disk = audio_path.read_bytes()
    assert audio_disk[:4] == SCFS_MAGIC
    assert b"v050-metadata-canary-prompt" not in audio_disk
    audio_plain = encrypted_store.read_bytes(audio_path)
    with av.open(BytesIO(audio_plain), mode="r") as container:
        meta_lower = {k.lower(): v for k, v in container.metadata.items()}
        assert json.loads(meta_lower["prompt"]) == prompt_obj
        assert json.loads(meta_lower["workflow"]) == extra_pnginfo["workflow"]

    # 2. Explicit --safe-strip-metadata (strip_metadata=True): metadata MUST be stripped
    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True, strip_metadata=True)

    png_res2 = ImageSaveHelper.save_images(img_batch[:1], "v3_png_strip", FolderType.output, cls=fake_cls)
    dec_png2 = Image.open(BytesIO(encrypted_store.read_bytes(out_dir / png_res2[0].filename)))
    assert "prompt" not in dec_png2.info
    assert "workflow" not in dec_png2.info

    apng_res2 = ImageSaveHelper.save_animated_png(img_batch, "v3_apng_strip", FolderType.output, cls=fake_cls, fps=6.0, compress_level=4)
    apng_plain2 = encrypted_store.read_bytes(out_dir / apng_res2.filename)
    assert b"v050-metadata-canary-prompt" not in apng_plain2

    webp_res2 = ImageSaveHelper.save_animated_webp(
        img_batch, "v3_webp_strip", FolderType.output, cls=fake_cls, fps=6.0, lossless=True, quality=80, method=4
    )
    webp_plain2 = encrypted_store.read_bytes(out_dir / webp_res2.filename)
    assert b"v050-metadata-canary-prompt" not in webp_plain2

    audio_res2 = AudioSaveHelper.save_audio(audio, "v3_audio_strip", FolderType.output, cls=fake_cls, format="flac")
    audio_plain2 = encrypted_store.read_bytes(out_dir / audio_res2[0].filename)
    with av.open(BytesIO(audio_plain2), mode="r") as container:
        meta_lower2 = {k.lower(): v for k, v in container.metadata.items()}
        assert "prompt" not in meta_lower2
        assert "workflow" not in meta_lower2
