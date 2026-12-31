"""Shared fixtures and synthetic SD3+TAESD+LoRA+Conditioning helpers for Safe-ComfyUI tests."""

from __future__ import annotations

import io
import os
import socket
import sys
from pathlib import Path
from typing import Any

# Expose helpers to sibling test modules regardless of package __init__.py presence.
sys.modules["safe_comfyui_test_helpers"] = sys.modules[__name__]

import pytest
import torch
from PIL import Image, PngImagePlugin

COMFY_ROOT = Path(__file__).resolve().parents[2]
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

import comfy.cli_args

# Enforce CPU mode before importing comfy.model_management / server when CUDA is unavailable.
if not torch.cuda.is_available():
    comfy.cli_args.args.cpu = True

import comfy.ops
import folder_paths
import safe_comfyui
from comfy.ldm.modules.diffusionmodules.mmdit import OpenAISignatureMMDITWrapper
from comfy.taesd.taesd import TAESD
from safe_comfyui.encrypted_store import encrypted_store
from safe_comfyui.senc_weights import encrypt_state_dict


CANARY_PROMPT = "CANARY_SECRET_PROMPT_ALPHA_9981_天安门测试特征串"
CANARY_CLAUSE_EN = "CANARY_SECRET_CLAUSE_ALPHA_9981"
CANARY_CLAUSE_CJK = "保密测试关键词组甲"


@pytest.fixture(autouse=True)
def reset_safe_mode_state():
    """Ensure clean Safe-ComfyUI config, redactor, memory store, and passphrase per test."""
    safe_comfyui.reset_config()
    try:
        yield
    finally:
        safe_comfyui.reset_config()


@pytest.fixture
def isolated_comfy_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Isolate folder_paths directories into tmp_path and restore on teardown."""
    base = tmp_path / "comfy_base"
    inp = base / "input"
    out = base / "output"
    tmp = base / "temp"
    prv = base / "previews"
    usr = base / "user"
    models = base / "models"
    for d in (
        inp,
        out,
        tmp,
        prv,
        usr,
        models / "checkpoints",
        models / "loras",
        models / "embeddings",
    ):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(folder_paths, "base_path", str(base))
    monkeypatch.setattr(folder_paths, "models_dir", str(models))
    monkeypatch.setattr(folder_paths, "input_directory", str(inp))
    monkeypatch.setattr(folder_paths, "output_directory", str(out))
    monkeypatch.setattr(folder_paths, "temp_directory", str(tmp))
    monkeypatch.setattr(folder_paths, "previews_directory", str(prv))
    monkeypatch.setattr(folder_paths, "user_directory", str(usr))

    orig_map = {k: (list(v[0]), set(v[1])) for k, v in folder_paths.folder_names_and_paths.items()}
    patched_map = {k: (list(v[0]), set(v[1])) for k, v in orig_map.items()}
    patched_map["checkpoints"] = ([str(models / "checkpoints")], set(folder_paths.supported_pt_extensions))
    patched_map["loras"] = ([str(models / "loras")], set(folder_paths.supported_pt_extensions))
    patched_map["embeddings"] = ([str(models / "embeddings")], set(folder_paths.supported_pt_extensions))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", patched_map)
    monkeypatch.setattr(folder_paths, "filename_list_cache", {})

    # Register isolated memory/protected prefixes on encrypted_store for test duration
    orig_mem_prefixes = list(encrypted_store._memory_prefixes)
    orig_prot_dirs = list(encrypted_store._protected_dirs)
    encrypted_store.register_memory_prefix(tmp)
    encrypted_store.register_memory_prefix(prv)
    for d in (inp, out, tmp, prv, usr):
        encrypted_store.register_protected_dir(d)

    try:
        yield {
            "base": base,
            "input": inp,
            "output": out,
            "temp": tmp,
            "previews": prv,
            "user": usr,
            "models": models,
            "checkpoints": models / "checkpoints",
            "loras": models / "loras",
            "embeddings": models / "embeddings",
        }
    finally:
        encrypted_store._memory_prefixes[:] = orig_mem_prefixes
        encrypted_store._protected_dirs[:] = orig_prot_dirs


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def build_synthetic_sd3_taesd_state_dict(
    dtype: torch.dtype = torch.float16,
    *,
    include_taesd: bool = True,
) -> dict[str, torch.Tensor]:
    """Build a tiny 1-block SD3 MMDiT (+ optional 16-ch TAESD decoder) state_dict.

    - MMDiT alone is ~290 KB (< 1 MB) with depth=1, hidden_size=64, in_channels=16,
      patch_size=2, adm_in_channels=64, context_embedder 64->64, pos_embed (1, 1, 64).
    - Adding first_stage_model.taesd_decoder.* enables VAEDecode with CheckpointLoaderSimple.
    """
    torch.manual_seed(1234)
    mmdit = OpenAISignatureMMDITWrapper(
        input_size=None,
        patch_size=2,
        in_channels=16,
        depth=1,
        adm_in_channels=64,
        context_embedder_config={
            "target": "torch.nn.Linear",
            "params": {"in_features": 64, "out_features": 64},
        },
        num_patches=1,
        pos_embed_max_size=1,
        qk_norm=None,
        operations=comfy.ops.disable_weight_init,
    )
    sd: dict[str, torch.Tensor] = {}
    for k, v in mmdit.state_dict().items():
        if v.numel() > 0:
            sd[f"model.diffusion_model.{k}"] = (torch.randn_like(v.float()) * 0.02).to(dtype)
        else:
            sd[f"model.diffusion_model.{k}"] = v.clone().to(dtype)

    if include_taesd:
        taesd = TAESD(latent_channels=16)
        for k, v in taesd.state_dict().items():
            if k.startswith("taesd_decoder.") or k in ("vae_scale", "vae_shift"):
                if k == "vae_scale":
                    sd[f"first_stage_model.{k}"] = torch.ones_like(v.float()).to(dtype)
                elif k == "vae_shift":
                    sd[f"first_stage_model.{k}"] = torch.zeros_like(v.float()).to(dtype)
                else:
                    sd[f"first_stage_model.{k}"] = (torch.randn_like(v.float()) * 0.02).to(dtype)
    return sd


def build_synthetic_conditioning_state_dict(dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    """Build companion conditioning matching SD3 (conditioning [1, 4, 64] + pooled_output [1, 64])."""
    torch.manual_seed(5678)
    return {
        "conditioning": torch.randn(1, 4, 64, dtype=dtype) * 0.05,
        "pooled_output": torch.randn(1, 64, dtype=dtype) * 0.05,
    }


def build_synthetic_lora_state_dict(dtype: torch.dtype = torch.float16) -> dict[str, torch.Tensor]:
    """Build companion LoRA targeting diffusion_model.joint_blocks.0.x_block.attn.qkv (64 -> 192)."""
    torch.manual_seed(9999)
    return {
        "diffusion_model.joint_blocks.0.x_block.attn.qkv.lora_down.weight": (
            torch.randn(4, 64) * 0.02
        ).to(dtype),
        "diffusion_model.joint_blocks.0.x_block.attn.qkv.lora_up.weight": (
            torch.randn(192, 4) * 0.02
        ).to(dtype),
        "diffusion_model.joint_blocks.0.x_block.attn.qkv.alpha": torch.tensor(4.0, dtype=dtype),
    }


def write_synthetic_senc_bundle(
    checkpoints_dir: Path,
    embeddings_dir: Path,
    loras_dir: Path,
    passphrase: str,
    *,
    kdf_n_log2: int = 10,
) -> dict[str, Path]:
    """Write .senc synthetic SD3+TAESD checkpoint, conditioning, and LoRA into model folders."""
    ckpt_path = checkpoints_dir / "tiny_sd3_taesd.senc"
    cond_path = embeddings_dir / "tiny_cond.senc"
    lora_path = loras_dir / "tiny_lora.senc"

    encrypt_state_dict(
        build_synthetic_sd3_taesd_state_dict(),
        ckpt_path,
        passphrase=passphrase,
        kdf_n_log2=kdf_n_log2,
    )
    encrypt_state_dict(
        build_synthetic_conditioning_state_dict(),
        cond_path,
        passphrase=passphrase,
        metadata={"conditioning_options": "{}"},
        kdf_n_log2=kdf_n_log2,
    )
    encrypt_state_dict(
        build_synthetic_lora_state_dict(),
        lora_path,
        passphrase=passphrase,
        kdf_n_log2=kdf_n_log2,
    )
    return {"ckpt": ckpt_path, "cond": cond_path, "lora": lora_path}


def make_png_bytes(
    width: int = 16,
    height: int = 16,
    color: tuple[int, int, int] = (20, 40, 80),
    *,
    prompt_meta: str | None = None,
    workflow_meta: str | None = None,
) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    if prompt_meta is not None or workflow_meta is not None:
        info = PngImagePlugin.PngInfo()
        if prompt_meta is not None:
            info.add_text("prompt", prompt_meta)
        if workflow_meta is not None:
            info.add_text("workflow", workflow_meta)
        img.save(buf, format="PNG", pnginfo=info)
    else:
        img.save(buf, format="PNG")
    return buf.getvalue()


def make_webp_bytes(width: int = 16, height: int = 16, *, exif_payload: bytes | None = None) -> bytes:
    img = Image.new("RGB", (width, height), (60, 90, 120))
    buf = io.BytesIO()
    kwargs: dict[str, Any] = {}
    if exif_payload is not None:
        kwargs["exif"] = exif_payload
    img.save(buf, format="WEBP", **kwargs)
    return buf.getvalue()


def make_jpeg_bytes(width: int = 16, height: int = 16, *, exif_payload: bytes | None = None) -> bytes:
    img = Image.new("RGB", (width, height), (120, 90, 60))
    buf = io.BytesIO()
    kwargs: dict[str, Any] = {}
    if exif_payload is not None:
        kwargs["exif"] = exif_payload
    img.save(buf, format="JPEG", **kwargs)
    return buf.getvalue()


def make_minimal_exif(marker_text: str) -> bytes:
    """Construct a tiny valid TIFF/EXIF payload embedding marker_text in ImageDescription."""
    # PIL accepts raw EXIF bytes starting with b"Exif\x00\x00" + TIFF header
    val = marker_text.encode("utf-8") + b"\x00"
    # Little-endian TIFF: II + 42 + IFD0 offset 8
    # 1 IFD entry: tag 0x010e (ImageDescription), type 2 (ASCII), count len(val), offset 26
    import struct

    ifd = struct.pack("<HHII", 0x010E, 2, len(val), 26)
    tiff = b"II\x2a\x00" + struct.pack("<I", 8) + struct.pack("<H", 1) + ifd + struct.pack("<I", 0) + val
    return b"Exif\x00\x00" + tiff


def parse_png_chunk_types(raw_png: bytes) -> list[bytes]:
    import struct

    assert raw_png.startswith(b"\x89PNG\r\n\x1a\n"), "Not a valid PNG signature"
    pos = 8
    chunks: list[bytes] = []
    while pos + 12 <= len(raw_png):
        length = struct.unpack(">I", raw_png[pos : pos + 4])[0]
        ctype = raw_png[pos + 4 : pos + 8]
        chunks.append(ctype)
        pos += 12 + length
        if ctype == b"IEND":
            break
    return chunks
