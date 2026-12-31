"""Tests for SENC v1.0.0 encrypted weights, CLI, tamper detection, and SD3+TAESD inference (R3)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys

from cryptography.exceptions import InvalidTag
import pytest
import safetensors
import safetensors.torch
import torch

import comfy.utils
import folder_paths
import nodes
import safe_comfyui
from comfy_extras.nodes_cond import ConditioningLoader
from comfy_extras.nodes_sd3 import EmptySD3LatentImage
from safe_comfyui import senc_weights

from safe_comfyui_test_helpers import (
    COMFY_ROOT,
    build_synthetic_conditioning_state_dict,
    build_synthetic_lora_state_dict,
    build_synthetic_sd3_taesd_state_dict,
    write_synthetic_senc_bundle,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# M1 Core Unit Tests: Anti-hash, Reader Rejection, Tampering, Rewrap, Headless
# ---------------------------------------------------------------------------


def test_senc_anti_hash_and_standard_loaders_fail(tmp_path: Path):
    sd_mmdit_only = build_synthetic_sd3_taesd_state_dict(include_taesd=False)
    src_path = tmp_path / "mmdit_only.safetensors"
    safetensors.torch.save_file(sd_mmdit_only, str(src_path))
    assert src_path.stat().st_size < 1024 * 1024  # < 1 MB synthetic 1-block SD3

    senc_a = tmp_path / "model_a.senc"
    senc_b = tmp_path / "model_b.senc"
    senc_weights.encrypt_weights_file(src_path, senc_a, passphrase="test-secret-key", kdf_n_log2=10)
    senc_weights.encrypt_weights_file(src_path, senc_b, passphrase="test-secret-key", kdf_n_log2=10)

    src_hash = _sha256_file(src_path)
    hash_a = _sha256_file(senc_a)
    hash_b = _sha256_file(senc_b)

    # Anti-hash invariants
    assert hash_a != src_hash
    assert hash_b != src_hash
    assert hash_a != hash_b

    # Standard safetensors and PyTorch loaders must reject .senc
    with pytest.raises(Exception):
        with safetensors.safe_open(str(senc_a), framework="pt", device="cpu"):
            pass
    with pytest.raises(Exception):
        safetensors.torch.load_file(str(senc_a), device="cpu")
    with pytest.raises(Exception):
        torch.load(str(senc_a), map_location="cpu", weights_only=True)

    # Bit-exact verification
    assert senc_weights.verify_weights_file(senc_a, src_path, passphrase="test-secret-key")


def test_senc_roundtrip_dtypes_noncontiguous_empty_and_tamper(tmp_path: Path):
    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    sd = {
        "fp32": base.t(),  # non-contiguous
        "fp16": base.to(torch.float16),
        "bf16": base.to(torch.bfloat16),
        "i8": torch.tensor([-5, 0, 7], dtype=torch.int8),
        "u8": torch.tensor([0, 128, 255], dtype=torch.uint8),
        "empty": torch.empty((0, 4), dtype=torch.float32),
    }
    senc_path = tmp_path / "dtypes.senc"
    senc_weights.encrypt_state_dict(
        sd,
        senc_path,
        passphrase="dtype-key",
        metadata={"author": "safe-test"},
        kdf_n_log2=10,
    )

    dec_sd, dec_meta = senc_weights.decrypt_weights_to_state_dict(senc_path, passphrase="dtype-key")
    assert dec_meta == {"author": "safe-test"}
    assert set(dec_sd.keys()) == set(sd.keys())
    for k, ref in sd.items():
        assert dec_sd[k].dtype == ref.dtype
        assert dec_sd[k].shape == ref.shape
        assert torch.equal(dec_sd[k], ref)

    # Wrong passphrase fails with InvalidTag
    with pytest.raises(InvalidTag):
        senc_weights.decrypt_weights_to_state_dict(senc_path, passphrase="wrong-key")

    # Flipping bytes in header, wrapped_dek, index, and tensor ciphertext must fail authentication
    raw = bytearray(senc_path.read_bytes())
    for offset in (16, 60, 130, len(raw) - 5):
        corrupted = bytearray(raw)
        corrupted[offset] ^= 0xFF
        bad_path = tmp_path / f"tampered_{offset}.senc"
        bad_path.write_bytes(bytes(corrupted))
        with pytest.raises((InvalidTag, ValueError)):
            senc_weights.decrypt_weights_to_state_dict(bad_path, passphrase="dtype-key")


def test_senc_rewrap_and_cli(tmp_path: Path):
    sd = build_synthetic_lora_state_dict()
    src_path = tmp_path / "lora.safetensors"
    safetensors.torch.save_file(sd, str(src_path))

    key1 = tmp_path / "key1.txt"
    key2 = tmp_path / "key2.txt"
    senc_path = tmp_path / "lora.senc"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(COMFY_ROOT)

    # keygen
    subprocess.run(
        [sys.executable, "-m", "safe_comfyui.senc_weights", "keygen", "--out", str(key1)],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    key2.write_text("rotated-secret-key-2026\n", encoding="utf-8")

    # encrypt
    subprocess.run(
        [
            sys.executable,
            "-m",
            "safe_comfyui.senc_weights",
            "encrypt",
            "--in",
            str(src_path),
            "--out",
            str(senc_path),
            "--key-file",
            str(key1),
            "--n-log2",
            "10",
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )

    # verify
    subprocess.run(
        [
            sys.executable,
            "-m",
            "safe_comfyui.senc_weights",
            "verify",
            "--in",
            str(senc_path),
            "--ref",
            str(src_path),
            "--key-file",
            str(key1),
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )

    # rewrap
    subprocess.run(
        [
            sys.executable,
            "-m",
            "safe_comfyui.senc_weights",
            "rewrap",
            "--in",
            str(senc_path),
            "--old-key-file",
            str(key1),
            "--new-key-file",
            str(key2),
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )

    old_secret = key1.read_text(encoding="utf-8").strip()
    new_secret = key2.read_text(encoding="utf-8").strip()
    with pytest.raises(InvalidTag):
        senc_weights.decrypt_weights_to_state_dict(senc_path, passphrase=old_secret)
    assert senc_weights.verify_weights_file(senc_path, src_path, passphrase=new_secret)


def test_senc_headless_fail_fast_without_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    senc_path = tmp_path / "headless.senc"
    senc_weights.encrypt_state_dict(
        {"w": torch.ones(2, 2)},
        senc_path,
        passphrase="init-secret",
        kdf_n_log2=10,
    )
    senc_weights.clear_weight_passphrase()
    senc_weights.set_key_provider(None)

    class _NonTTY:
        def isatty(self) -> bool:
            return False

    monkeypatch.setattr(sys, "stdin", _NonTTY())
    # Default fallback passphrase ('114514') rejects file encrypted with another key via AEAD InvalidTag
    with pytest.raises(InvalidTag):
        senc_weights.decrypt_weights_to_state_dict(senc_path)

    # Default passphrase ('114514') works seamlessly without key file in headless mode
    senc_default = tmp_path / "headless_default.senc"
    senc_weights.encrypt_state_dict({"w": torch.ones(2, 2)}, senc_default, kdf_n_log2=10)
    sd_dec, _ = senc_weights.decrypt_weights_to_state_dict(senc_default)
    assert torch.equal(sd_dec["w"], torch.ones(2, 2))


# ---------------------------------------------------------------------------
# M3 Integration Tests: folder_paths, load_torch_file, Full SD3+LoRA+TAESD Inference
# ---------------------------------------------------------------------------


def test_senc_discovery_load_and_inference_matches_plaintext(
    isolated_comfy_dirs,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    passphrase = "integration-sd3-key"
    key_file = tmp_path / "weight.key"
    key_file.write_text(passphrase + "\n", encoding="utf-8")

    # 1. Write plaintext .safetensors bundle in a staging dir
    plain_ckpt = isolated_comfy_dirs["checkpoints"] / "plain_sd3.safetensors"
    plain_cond = isolated_comfy_dirs["embeddings"] / "plain_cond.safetensors"
    plain_lora = isolated_comfy_dirs["loras"] / "plain_lora.safetensors"
    safetensors.torch.save_file(build_synthetic_sd3_taesd_state_dict(), str(plain_ckpt))
    safetensors.torch.save_file(
        build_synthetic_conditioning_state_dict(),
        str(plain_cond),
        metadata={"conditioning_options": "{}"},
    )
    safetensors.torch.save_file(build_synthetic_lora_state_dict(), str(plain_lora))

    # 2. Write encrypted .senc bundle alongside in model folders
    write_synthetic_senc_bundle(
        isolated_comfy_dirs["checkpoints"],
        isolated_comfy_dirs["embeddings"],
        isolated_comfy_dirs["loras"],
        passphrase=passphrase,
        kdf_n_log2=10,
    )

    # Discover .senc in folder_paths
    assert "tiny_sd3_taesd.senc" in folder_paths.get_filename_list("checkpoints")
    assert "tiny_lora.senc" in folder_paths.get_filename_list("loras")
    assert "tiny_cond.senc" in folder_paths.get_filename_list("embeddings")

    # Configure Safe Mode with weight_key_file (secret never placed in os.environ)
    safe_comfyui.configure(enabled=True, weight_key_file=str(key_file))

    # Verify comfy.utils.load_torch_file never calls create_anonymous_file for .senc
    import comfy.anonymous_file as anon_mod

    def _forbid_anon(*args, **kwargs):
        raise AssertionError("create_anonymous_file must not be called for .senc weights")

    monkeypatch.setattr(anon_mod, "create_anonymous_file", _forbid_anon)

    # Run identical graph through plaintext vs .senc
    def _run_graph(ckpt_name: str, lora_name: str, cond_name: str) -> torch.Tensor:
        model, _, vae = nodes.CheckpointLoaderSimple().load_checkpoint(ckpt_name)
        (model_patched,) = nodes.LoraLoaderModelOnly().load_lora_model_only(model, lora_name, 0.8)
        (cond,) = ConditioningLoader.execute(conditioning_name=cond_name)
        (latent,) = EmptySD3LatentImage.execute(width=16, height=16, batch_size=1)
        (sampled,) = nodes.KSampler().sample(
            model=model_patched,
            seed=42,
            steps=2,
            cfg=1.0,
            sampler_name="euler",
            scheduler="simple",
            positive=cond,
            negative=cond,
            latent_image=latent,
            denoise=1.0,
        )
        (decoded_img,) = nodes.VAEDecode().decode(vae=vae, samples=sampled)
        return decoded_img

    plain_img = _run_graph("plain_sd3.safetensors", "plain_lora.safetensors", "plain_cond.safetensors")
    senc_img = _run_graph("tiny_sd3_taesd.senc", "tiny_lora.senc", "tiny_cond.senc")

    assert tuple(senc_img.shape) == (1, 16, 16, 3)
    assert torch.allclose(senc_img, plain_img, atol=1e-6, rtol=1e-5)
