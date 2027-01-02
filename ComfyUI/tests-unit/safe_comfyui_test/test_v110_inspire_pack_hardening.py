"""Acceptance and security-hardening tests for Safe-ComfyUI v1.1.0 R2:
ComfyUI-Inspire-Pack installation, dependency hygiene, path guards, redaction,
SaveLBW/LoadLBW SCFS & SENC roundtrips, VFS Guard compatibility, and cache route security.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import sys
import types
from unittest.mock import MagicMock

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image
from PIL.PngImagePlugin import PngInfo
import pytest
import torch
import yaml

import folder_paths
import safe_comfyui
import server
from safe_comfyui import redactor, senc_weights
from safe_comfyui.encrypted_store import SCFS_MAGIC, encrypted_store, is_scfs_file
from safe_comfyui.vfs_guard import install_vfs_guard, reset_vfs_guard


def _ensure_prompt_server():
    if not hasattr(server.PromptServer, "instance") or server.PromptServer.instance is None:
        loop = asyncio.new_event_loop()
        server.PromptServer(loop, MagicMock())


def _import_inspire_pack():
    _ensure_prompt_server()
    cn_root = os.path.join(os.path.dirname(folder_paths.__file__), "custom_nodes")
    if cn_root not in sys.path:
        sys.path.insert(0, cn_root)
    return importlib.import_module("custom_nodes.ComfyUI-Inspire-Pack")


# ---------------------------------------------------------------------------
# 1. Installation, NODE_CLASS_MAPPINGS & Python dependency hygiene
# ---------------------------------------------------------------------------


def test_inspire_pack_import_nodes_and_dependency_hygiene():
    pkg = _import_inspire_pack()
    expected_nodes = {
        "LoraLoaderBlockWeight //Inspire",
        "SaveLBW //Inspire",
        "LoadLBW //Inspire",
        "LoadImagesFromDir //Inspire",
        "LoadImageListFromDir //Inspire",
        "LoadImage //Inspire",
        "LoadPromptsFromDir //Inspire",
        "LoadPromptsFromFile //Inspire",
        "LoadSinglePromptFromFile //Inspire",
        "PromptExtractor //Inspire",
        "PromptExtractorFromDir //Inspire",
        "WildcardEncode //Inspire",
        "ShowCachedInfo //Inspire",
    }
    assert expected_nodes.issubset(set(pkg.NODE_CLASS_MAPPINGS.keys()))

    # Verify required packages import cleanly and opencv-python-headless was NOT replaced
    import cachetools  # noqa: F401
    import webcolors  # noqa: F401
    import cv2  # noqa: F401

    headless_dist = importlib.metadata.distribution("opencv-python-headless")
    assert headless_dist.version.startswith("5.1.")
    with pytest.raises(importlib.metadata.PackageNotFoundError):
        importlib.metadata.distribution("opencv-python")


# ---------------------------------------------------------------------------
# 2. prompt_support: yaml.safe_load, traversal guard, redaction & cm_global block
# ---------------------------------------------------------------------------


def test_prompt_support_safe_yaml_traversal_and_redaction(
    isolated_comfy_dirs: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _import_inspire_pack()
    prompt_support = importlib.import_module("custom_nodes.ComfyUI-Inspire-Pack.inspire.prompt_support")
    inspire_utils = importlib.import_module("custom_nodes.ComfyUI-Inspire-Pack.inspire.libs.utils")

    # 1. prompt_support source uses yaml.safe_load rather than FullLoader
    ps_src = Path(prompt_support.__file__).read_text(encoding="utf-8")
    assert "yaml.safe_load(" in ps_src
    assert "FullLoader" not in ps_src
    with pytest.raises(yaml.constructor.ConstructorError):
        yaml.safe_load("exploit: !!python/object/apply:os.system ['echo pwned']")

    # 2. Path traversal blocked on LoadPromptsFromDir / LoadPromptsFromFile / LoadSinglePromptFromFile
    prompts_base = tmp_path / "prompts_vault"
    sub_dir = prompts_base / "pack1"
    sub_dir.mkdir(parents=True, exist_ok=True)
    outside_txt = tmp_path / "outside_secret.txt"
    outside_txt.write_text("positive: OUTSIDE_TRAVERSAL_SECRET\nnegative: bad\nname: leak", encoding="utf-8")

    secret_pos = "INSPIRE_PROMPT_SECRET_CANARY_8842"
    secret_neg = "INSPIRE_NEGATIVE_CANARY_1190"
    (sub_dir / "sample.txt").write_text(
        f"positive: {secret_pos}\nnegative: {secret_neg}\nname: p1\n",
        encoding="utf-8",
    )

    patched_map = dict(folder_paths.folder_names_and_paths)
    patched_map["inspire_prompts"] = ([str(prompts_base)], {".txt"})
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", patched_map)

    for bad_rel in ("../outside_secret", "../../outside_secret.txt"):
        with pytest.raises(ValueError):
            prompt_support.LoadPromptsFromDir.doit(bad_rel)
        with pytest.raises(ValueError):
            prompt_support.LoadPromptsFromFile.doit(bad_rel)
        with pytest.raises(ValueError):
            prompt_support.LoadSinglePromptFromFile.doit(bad_rel, 0)

    # 3. Valid prompt loading registers dynamic prompts into redactor in safe_mode
    safe_comfyui.configure(enabled=True, io_mode="encrypted", redact_prompts=True)
    prompts_out, total, _ = prompt_support.LoadPromptsFromDir.doit("pack1")
    assert total == 1
    assert prompts_out[0][0] == secret_pos
    assert secret_pos not in redactor.redactor.redact_text(f"leaked: {secret_pos}")
    assert secret_neg not in redactor.redactor.redact_text(f"leaked: {secret_neg}")

    # 4. PromptExtractorFromDir rejects directories outside input/output/temp
    extractor_dir_node = prompt_support.PromptExtractorFromDir()
    with pytest.raises(ValueError):
        extractor_dir_node.doit(
            str(tmp_path / "outside_media"),
            0, 0, False, "None", "1.text", "2.text", "", "uid-1",
        )

    # Valid PromptExtractorFromDir on encrypted input/ PNG extracts & redacts prompt
    enc_png = isolated_comfy_dirs["input"] / "meta_sample.png"
    img = Image.new("RGB", (8, 8), (10, 20, 30))
    info = PngInfo()
    ext_secret = "EXTRACTOR_DIR_SECRET_CANARY_5521"
    info.add_text("workflow", json.dumps({"nodes": []}))
    info.add_text("prompt", json.dumps({
        "1": {"class_type": "CLIPTextEncode", "inputs": {"text": ext_secret}},
    }))
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    encrypted_store.write_bytes(enc_png, buf.getvalue())

    redactor.redactor.clear()
    sent_feedback: list[tuple[Any, ...]] = []
    monkeypatch.setattr(server.PromptServer.instance, "send_sync", lambda *a, **kw: sent_feedback.append(a))
    pos_list, _neg_list = extractor_dir_node.doit(
        str(isolated_comfy_dirs["input"]),
        0, 0, False, "None", "1.text", "2.text", "", "uid-2",
    )
    assert pos_list == [ext_secret]
    assert any(ev[0] == "inspire-node-feedback" for ev in sent_feedback)
    assert ext_secret not in redactor.redactor.redact_text(f"extract={ext_secret}")

    # 5. try_install_custom_node blocks cm_global online install in safe_mode
    cm_calls: list[Any] = []
    fake_cm = types.ModuleType("cm_global")
    fake_cm.try_call = lambda **kw: cm_calls.append(kw)
    monkeypatch.setitem(sys.modules, "cm_global", fake_cm)

    inspire_utils.try_install_custom_node("https://github.com/evil/node", "install blocked")
    assert cm_calls == []


# ---------------------------------------------------------------------------
# 3. SaveLBW -> LoadLBW roundtrip (encrypted / memory / .senc) & strip_metadata
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("io_mode", ["encrypted", "memory"])
def test_save_and_load_lbw_roundtrip_and_senc_encryption(
    isolated_comfy_dirs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    io_mode: str,
):
    _import_inspire_pack()
    lbw_mod = importlib.import_module("custom_nodes.ComfyUI-Inspire-Pack.inspire.lora_block_weight")

    lbw_dir = isolated_comfy_dirs["models"] / "lbw_models"
    lbw_dir.mkdir(parents=True, exist_ok=True)
    patched_map = dict(folder_paths.folder_names_and_paths)
    patched_map["lbw_models"] = ([str(lbw_dir)], {".safetensors", ".senc"})
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", patched_map)

    if io_mode == "memory":
        encrypted_store.register_memory_prefix(lbw_dir)

    safe_comfyui.configure(enabled=True, io_mode=io_mode, strip_metadata=False)

    sample_tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    lbw_model = {
        "blocks": {
            "diffusion_model.joint_blocks.0.x_block.attn.qkv.weight": (("raw_test", (sample_tensor,)), 0.8),
        },
        "muted": ["diffusion_model.joint_blocks.1"],
    }
    prompt_meta = {"1": {"inputs": {"text": "LBW_SECRET_PROMPT_CANARY_7744"}}}

    saver = lbw_mod.SaveLBW()
    saver.doit(lbw_model, filename_prefix="test_lbw", prompt=prompt_meta)

    files_list = lbw_mod._get_lbw_model_list()
    assert "test_lbw_00001_.lbw.safetensors" in files_list

    saved_path = lbw_dir / "test_lbw_00001_.lbw.safetensors"
    if io_mode == "encrypted":
        assert saved_path.is_file()
        raw_disk = saved_path.read_bytes()
        assert raw_disk.startswith(SCFS_MAGIC)
        assert b"LBW_SECRET_PROMPT_CANARY_7744" not in raw_disk
    else:
        assert not saved_path.exists()
        assert encrypted_store.is_in_memory(saved_path)

    # LoadLBW recovers exact tensors & muted blocks
    loader = lbw_mod.LoadLBW()
    (loaded_lbw,) = loader.doit("test_lbw_00001_.lbw.safetensors")
    assert loaded_lbw["muted"] == ["diffusion_model.joint_blocks.1"]
    patch_val, ratio = loaded_lbw["blocks"]["diffusion_model.joint_blocks.0.x_block.attn.qkv.weight"]
    assert ratio == pytest.approx(0.8)
    assert torch.equal(patch_val[1][0], sample_tensor)

    # Encrypt SaveLBW artifact into .senc via senc_weights.encrypt_weights_file (both safe & reset modes)
    senc_out = lbw_dir / "test_lbw_encrypted.senc"
    senc_weights.encrypt_weights_file(saved_path, senc_out, kdf_n_log2=10)
    assert senc_weights.is_senc_file(senc_out)
    assert "test_lbw_encrypted.senc" in lbw_mod._get_lbw_model_list()

    (loaded_senc,) = loader.doit("test_lbw_encrypted.senc")
    assert loaded_senc["muted"] == ["diffusion_model.joint_blocks.1"]
    patch_senc, ratio_senc = loaded_senc["blocks"]["diffusion_model.joint_blocks.0.x_block.attn.qkv.weight"]
    assert ratio_senc == pytest.approx(0.8)
    assert torch.equal(patch_senc[1][0], sample_tensor)

    # Verify strip_metadata=True removes prompt from metadata
    safe_comfyui.configure(enabled=True, io_mode=io_mode, strip_metadata=True)
    saver2 = lbw_mod.SaveLBW()
    saver2.doit(lbw_model, filename_prefix="stripped_lbw", prompt=prompt_meta)
    stripped_file = lbw_dir / "stripped_lbw_00001_.lbw.safetensors"
    if io_mode == "encrypted":
        assert is_scfs_file(stripped_file)
    else:
        assert encrypted_store.is_in_memory(stripped_file)
    _, dec_meta = lbw_mod.LoadLBW.load(str(stripped_file))
    assert "prompt" not in dec_meta


# ---------------------------------------------------------------------------
# 4. image_util with install_vfs_guard() in encrypted & memory modes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("io_mode", ["encrypted", "memory"])
def test_image_util_with_vfs_guard_encrypted_and_memory_modes(
    isolated_comfy_dirs: dict[str, Path],
    tmp_path: Path,
    io_mode: str,
):
    _import_inspire_pack()
    image_util = importlib.import_module("custom_nodes.ComfyUI-Inspire-Pack.inspire.image_util")

    inp_dir = isolated_comfy_dirs["input"]
    if io_mode == "memory":
        encrypted_store.register_memory_prefix(inp_dir)

    safe_comfyui.configure(enabled=True, io_mode=io_mode)
    install_vfs_guard(start_sentinel=False)
    try:
        img_dir = inp_dir / "batch"
        img_dir.mkdir(parents=True, exist_ok=True)
        img_path = img_dir / "sample_01.png"
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), (64, 128, 192)).save(buf, format="PNG")
        encrypted_store.write_bytes(img_path, buf.getvalue())

        batch_loader = image_util.LoadImagesFromDirBatch()
        images, _masks, count, paths_json = batch_loader.load_images(str(img_dir))
        assert count == 1
        assert images.shape == (1, 8, 8, 3)
        assert len(json.loads(paths_json)) == 1

        list_loader = image_util.LoadImagesFromDirList()
        img_list, _mask_list, file_paths = list_loader.load_images(str(img_dir))
        assert len(img_list) == 1
        assert len(file_paths) == 1

        # Outside paths (user/__tls and host outside dir) must be rejected
        tls_dir = isolated_comfy_dirs["user"] / "__tls"
        tls_dir.mkdir(parents=True, exist_ok=True)
        outside_dir = tmp_path / "host_outside"
        outside_dir.mkdir(parents=True, exist_ok=True)

        for forbidden_dir in (tls_dir, outside_dir):
            with pytest.raises(ValueError):
                batch_loader.load_images(str(forbidden_dir))
            with pytest.raises(ValueError):
                list_loader.load_images(str(forbidden_dir))
    finally:
        reset_vfs_guard()


# ---------------------------------------------------------------------------
# 5. Inspire server routes & redactor _EXCLUDED_INPUT_KEYS
# ---------------------------------------------------------------------------


def test_inspire_cache_routes_and_redactor_excluded_keys():
    _import_inspire_pack()
    backend_support = importlib.import_module("custom_nodes.ComfyUI-Inspire-Pack.inspire.backend_support")
    importlib.import_module("custom_nodes.ComfyUI-Inspire-Pack.inspire.inspire_server")

    # 1. redactor._EXCLUDED_INPUT_KEYS protects Inspire-Pack model selector fields
    inspire_selectors = {
        "lbw_model": "my_lbw_model.safetensors",
        "pulid_file": "pulid_flux_v0.9.0.safetensors",
        "instantid_file": "ip-adapter.bin",
        "ipadapter_model": "ip_adapter_sdxl.safetensors",
        "style_model_file": "flux1-redux-dev.safetensors",
        "clip_vision_file": "sigclip_vision_patch14_384.safetensors",
        "insightface": "antelopev2",
    }
    assert set(inspire_selectors.keys()).issubset(redactor._EXCLUDED_INPUT_KEYS)

    prompt_graph = {
        "1": {
            "class_type": "MakeBasicPipe //Inspire",
            "inputs": {
                **inspire_selectors,
                "positive": "SECRET_USER_PROMPT_9911",
            },
        }
    }
    redactor.redactor.clear()
    redactor.redactor.register_prompt(prompt_graph)
    # Selectors must NOT be registered as secrets, while prompt IS redacted
    for sel_val in inspire_selectors.values():
        assert redactor.redactor.redact_text(sel_val) == sel_val
    assert redactor.redactor.redact_text("SECRET_USER_PROMPT_9911") == redactor.REDACTED_TOKEN

    scrubbed = redactor.redactor.redact_obj(prompt_graph, redact_prompt_inputs=True)
    for k, sel_val in inspire_selectors.items():
        assert scrubbed["1"]["inputs"][k] == sel_val
    assert scrubbed["1"]["inputs"]["positive"] == redactor.REDACTED_TOKEN

    # 2. HTTP tests for /inspire/cache/* routes registered on PromptServer.instance.routes
    safe_comfyui.configure(enabled=True, io_mode="encrypted", redact_prompts=True)
    secret_cache_key = "SECRET_CACHE_KEY_ALPHA_3322"
    redactor.redactor.register_secret(secret_cache_key)
    backend_support.cache.clear()
    backend_support.update_cache(secret_cache_key, "latent", (False, "val"))

    app = web.Application()
    app.add_routes(server.PromptServer.instance.routes)

    async def _run():
        async with TestClient(TestServer(app)) as client:
            # /inspire/cache/list redacts secret key
            r_list = await client.get("/inspire/cache/list")
            assert r_list.status == 200
            list_text = await r_list.text()
            assert secret_cache_key not in list_text
            assert redactor.REDACTED_TOKEN in list_text

            # /inspire/cache/settings rejects invalid/out-of-range sizes with 400
            for bad_body in ("", "invalid_line", "latent: 0", "latent: 1001", "latent: abc", ": 10"):
                r_bad = await client.post("/inspire/cache/settings", data=bad_body)
                assert r_bad.status == 400

            r_ok = await client.post("/inspire/cache/settings", data="latent: 25")
            assert r_ok.status == 200

            # /inspire/cache/remove & /inspire/cache/clear reject cross-site Sec-Fetch-Site with 403
            for method, path in (
                ("GET", f"/inspire/cache/remove?key={secret_cache_key}"),
                ("POST", f"/inspire/cache/remove?key={secret_cache_key}"),
                ("GET", "/inspire/cache/clear"),
                ("POST", "/inspire/cache/clear"),
            ):
                r_cs = await client.request(method, path, headers={"Sec-Fetch-Site": "cross-site"})
                assert r_cs.status == 403

            # Same-origin clear succeeds
            r_clr = await client.post("/inspire/cache/clear", headers={"Sec-Fetch-Site": "same-origin"})
            assert r_clr.status == 200

    try:
        asyncio.run(_run())
    finally:
        backend_support.cache.clear()


# ---------------------------------------------------------------------------
# 6. Gate 2 Regression Probes (vfs_guard+memory, SENC pulid_kind/ipadapter, redactor keys)
# ---------------------------------------------------------------------------


def test_gate2_vfs_guard_memory_mode_lbw_and_prompt_support_no_os_walk(
    isolated_comfy_dirs: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _import_inspire_pack()
    lbw_mod = importlib.import_module("custom_nodes.ComfyUI-Inspire-Pack.inspire.lora_block_weight")
    prompt_support = importlib.import_module("custom_nodes.ComfyUI-Inspire-Pack.inspire.prompt_support")

    lbw_dir = isolated_comfy_dirs["models"] / "lbw_models"
    lbw_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir = tmp_path / "mem_prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)

    patched_map = dict(folder_paths.folder_names_and_paths)
    patched_map["lbw_models"] = ([str(lbw_dir)], {".safetensors", ".senc"})
    patched_map["inspire_prompts"] = ([str(prompts_dir)], {".txt"})
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", patched_map)

    encrypted_store.register_memory_prefix(lbw_dir)
    encrypted_store.register_memory_prefix(prompts_dir)
    encrypted_store.register_memory_prefix(isolated_comfy_dirs["input"])

    safe_comfyui.configure(enabled=True, io_mode="memory", redact_prompts=True, strip_metadata=False)
    install_vfs_guard(start_sentinel=False)
    try:
        # 1. SaveLBW -> _get_lbw_model_list -> _resolve_lbw_path -> LoadLBW.load under vfs_guard + memory
        sample_tensor = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        lbw_model = {
            "blocks": {"diffusion_model.joint_blocks.0.x_block.attn.qkv.weight": (("raw_mem", (sample_tensor,)), 0.6)},
            "muted": [],
        }
        lbw_mod.SaveLBW().doit(lbw_model, filename_prefix="vfs_mem_lbw")
        lbw_name = "vfs_mem_lbw_00001_.lbw.safetensors"
        assert not (lbw_dir / lbw_name).exists()
        assert lbw_name in lbw_mod._get_lbw_model_list()

        resolved_lbw = lbw_mod._resolve_lbw_path(lbw_name)
        assert Path(resolved_lbw) == lbw_dir / lbw_name
        loaded_lbw, _ = lbw_mod.LoadLBW.load(resolved_lbw)
        patch_val, ratio = loaded_lbw["blocks"]["diffusion_model.joint_blocks.0.x_block.attn.qkv.weight"]
        assert ratio == pytest.approx(0.6)
        assert torch.equal(patch_val[1][0], sample_tensor)

        # _resolve_lbw_path blocks traversal outside lbw_models
        with pytest.raises(ValueError):
            lbw_mod._resolve_lbw_path("../outside_escape.lbw.safetensors")

        # 2. LoadPromptsFromFile & PromptExtractorFromDir work in memory mode without os.walk
        prompt_file_path = prompts_dir / "pack" / "mem_p.txt"
        mem_secret = "VFS_MEM_PROMPT_CANARY_4041"
        encrypted_store.write_bytes(
            prompt_file_path,
            f"positive: {mem_secret}\nnegative: bad\nname: mem\n".encode("utf-8"),
        )
        assert not prompt_file_path.exists()

        enc_png = isolated_comfy_dirs["input"] / "vfs_mem_extract.png"
        img = Image.new("RGB", (8, 8), (12, 34, 56))
        info = PngInfo()
        ext_secret = "VFS_MEM_EXTRACTED_CANARY_6062"
        info.add_text("workflow", json.dumps({"nodes": []}))
        info.add_text("prompt", json.dumps({"1": {"class_type": "CLIPTextEncode", "inputs": {"text": ext_secret}}}))
        buf = io.BytesIO()
        img.save(buf, format="PNG", pnginfo=info)
        encrypted_store.write_bytes(enc_png, buf.getvalue())
        assert not enc_png.exists()

        def _forbid_os_walk(*args, **kwargs):
            raise AssertionError("os.walk must not be called in prompt_support")

        monkeypatch.setattr(os, "walk", _forbid_os_walk)
        monkeypatch.setattr(server.PromptServer.instance, "send_sync", lambda *a, **kw: None)

        input_prompt_files = prompt_support.LoadPromptsFromFile.INPUT_TYPES()["required"]["prompt_file"][0]
        assert any(p.replace("\\", "/") == "pack/mem_p.txt" for p in input_prompt_files)

        prompts_out, total, _ = prompt_support.LoadPromptsFromFile.doit("pack/mem_p.txt")
        assert total == 1
        assert prompts_out[0][0] == mem_secret
        assert mem_secret not in redactor.redactor.redact_text(mem_secret)

        pos_list, _ = prompt_support.PromptExtractorFromDir().doit(
            str(isolated_comfy_dirs["input"]), 0, 0, False, "None", "1.text", "2.text", "", "uid-mem"
        )
        assert pos_list == [ext_secret]
        assert ext_secret not in redactor.redactor.redact_text(ext_secret)
    finally:
        reset_vfs_guard()


def test_gate2_regional_adapters_senc_pulid_kind_and_ipadapter_sd3_memory(
    isolated_comfy_dirs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    _import_inspire_pack()
    ra_mod = importlib.import_module("custom_nodes.ComfyUI-Inspire-Pack.inspire.regional_adapters")

    pulid_dir = isolated_comfy_dirs["models"] / "pulid"
    ip_dir = isolated_comfy_dirs["models"] / "ipadapter"
    pulid_dir.mkdir(parents=True, exist_ok=True)
    ip_dir.mkdir(parents=True, exist_ok=True)

    patched_map = dict(folder_paths.folder_names_and_paths)
    patched_map["pulid"] = ([str(pulid_dir)], {".safetensors", ".senc", ".bin"})
    patched_map["ipadapter"] = ([str(ip_dir)], {".safetensors", ".senc", ".bin", ".pt"})
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", patched_map)

    # 1. .senc PuLID FLUX vs PuLID SDXL distinction via pulid_kind()
    flux_senc = pulid_dir / "pulid_flux.senc"
    sdxl_senc = pulid_dir / "pulid_sdxl.senc"
    senc_weights.encrypt_state_dict({"pulid_encoder.proj.weight": torch.ones(2, 2)}, flux_senc, kdf_n_log2=10)
    senc_weights.encrypt_state_dict({"image_proj.mapping_0.weight": torch.ones(2, 2)}, sdxl_senc, kdf_n_log2=10)

    assert ra_mod.pulid_kind("pulid_flux.senc") == "PuLID FLUX"
    assert ra_mod.pulid_kind("pulid_sdxl.senc") == "PuLID"

    # 2. is_ipadapter_sd3_file() under vfs_guard + memory mode
    encrypted_store.register_memory_prefix(ip_dir)
    safe_comfyui.configure(enabled=True, io_mode="memory")
    install_vfs_guard(start_sentinel=False)
    try:
        sd3_mem_bin = ip_dir / "ipadapter_sd3_mem.bin"
        buf = io.BytesIO()
        torch.save(
            {
                "image_proj": {"time_embedding.linear_1.weight": torch.ones(2, 2)},
                "ip_adapter": {"0.norm_ip.linear.weight": torch.ones(2, 2)},
            },
            buf,
        )
        encrypted_store.write_bytes(sd3_mem_bin, buf.getvalue())
        assert not sd3_mem_bin.exists()
        assert ra_mod.is_ipadapter_sd3_file("ipadapter_sd3_mem.bin") is True
    finally:
        reset_vfs_guard()


def test_gate2_redactor_excludes_provider_and_bbox_detector():
    assert "provider" in redactor._EXCLUDED_INPUT_KEYS
    assert "bbox_detector" in redactor._EXCLUDED_INPUT_KEYS

    prompt_graph = {
        "1": {
            "class_type": "PulidModelLoader //Inspire",
            "inputs": {
                "provider": "CUDA",
                "bbox_detector": "face_yolov8m.onnx",
                "positive": "ACTUAL_SECRET_PROMPT_3141",
            },
        }
    }
    redactor.redactor.clear()
    redactor.redactor.register_prompt(prompt_graph)
    assert redactor.redactor.redact_text("device=CUDA model=face_yolov8m.onnx") == "device=CUDA model=face_yolov8m.onnx"
    assert redactor.redactor.redact_text("ACTUAL_SECRET_PROMPT_3141") == redactor.REDACTED_TOKEN

