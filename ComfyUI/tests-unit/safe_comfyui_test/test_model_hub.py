"""Unit and integration tests for Safe-ComfyUI v0.4.0 Model Hub:
- CLI tokens, primary repo config, redaction safety
- Multi-platform & Civitai (.com / .red) URL parsing and inspection
- Mode 1 (common weight extensions) & Mode 2 (scy_models / scy_model) filtering
- Local disk scan + Primary remote repo 3-way sync diff (synced / local_only / remote_only)
- Parallel downloads (multi-file concurrency + single-file Range chunking + fallback + cross-host auth stripping + cancel)
- One-click upload (raw & encrypt_senc) with temp cleanup and SENC decryption verification
- Path traversal protection & web extension asset presence
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
import pytest
import torch
from safetensors.torch import save_file as save_safetensors

import comfy.cli_args
import folder_paths
import safe_comfyui
from safe_comfyui import model_hub, model_hub_routes, redactor, repo_providers, senc_weights


def test_version_and_cli_token_redaction():
    assert safe_comfyui.__version__ == "0.6.0"

    parsed = comfy.cli_args.parser.parse_args([
        "--safe-hf-token", "hf_TEST_SECRET_TOKEN_123456",
        "--safe-hf-endpoint", "https://hf-mirror.com/",
        "--safe-ms-token", "ms_TEST_SECRET_TOKEN_789012",
        "--safe-github-token", "ghp_TEST_SECRET_TOKEN_345678",
        "--safe-git-token", "glpat_TEST_SECRET_TOKEN_901234",
        "--safe-civitai-token", "civ_TEST_SECRET_TOKEN_567890",
        "--safe-primary-repo", "alice/my-private-models",
        "--safe-primary-repo-provider", "huggingface",
        "--safe-primary-repo-revision", "main",
        "--safe-download-concurrency", "4",
        "--safe-download-chunks", "8",
    ])
    cfg = safe_comfyui.configure(parsed)
    assert cfg.hf_token == "hf_TEST_SECRET_TOKEN_123456"
    assert cfg.hf_endpoint == "https://hf-mirror.com"
    assert cfg.ms_token == "ms_TEST_SECRET_TOKEN_789012"
    assert cfg.github_token == "ghp_TEST_SECRET_TOKEN_345678"
    assert cfg.git_token == "glpat_TEST_SECRET_TOKEN_901234"
    assert cfg.civitai_token == "civ_TEST_SECRET_TOKEN_567890"
    assert cfg.primary_repo == "alice/my-private-models"
    assert cfg.download_concurrency == 4
    assert cfg.download_chunks == 8

    # Token flags expose booleans only, never secrets
    flags = safe_comfyui.get_configured_token_flags()
    assert flags == {
        "huggingface": True,
        "modelscope": True,
        "github": True,
        "git": True,
        "civitai": True,
    }

    # All configured tokens must be registered in redactor
    sample_log = (
        "hf=hf_TEST_SECRET_TOKEN_123456 ms=ms_TEST_SECRET_TOKEN_789012 "
        "gh=ghp_TEST_SECRET_TOKEN_345678 git=glpat_TEST_SECRET_TOKEN_901234 "
        "civ=civ_TEST_SECRET_TOKEN_567890"
    )
    redacted = redactor.redactor.redact_text(sample_log)
    for tok in (
        "hf_TEST_SECRET_TOKEN_123456",
        "ms_TEST_SECRET_TOKEN_789012",
        "ghp_TEST_SECRET_TOKEN_345678",
        "glpat_TEST_SECRET_TOKEN_901234",
        "civ_TEST_SECRET_TOKEN_567890",
    ):
        assert tok not in redacted


def test_parse_repo_inputs_all_platforms():
    t_hf = repo_providers.parse_repo_input("black-forest-labs/FLUX.1-dev")
    assert t_hf.provider == "huggingface"
    assert t_hf.repo_id == "black-forest-labs/FLUX.1-dev"
    assert t_hf.revision == "main"

    t_mirror = repo_providers.parse_repo_input("https://hf-mirror.com/org/repo/tree/v2")
    assert t_mirror.provider == "huggingface"
    assert t_mirror.endpoint == "https://hf-mirror.com"
    assert t_mirror.repo_id == "org/repo"
    assert t_mirror.revision == "v2"

    t_ms = repo_providers.parse_repo_input("https://modelscope.cn/models/AI-ModelScope/sdxl-base")
    assert t_ms.provider == "modelscope"
    assert t_ms.repo_id == "AI-ModelScope/sdxl-base"

    t_gh = repo_providers.parse_repo_input("https://github.com/octocat/my-weights/tree/dev")
    assert t_gh.provider == "github"
    assert t_gh.repo_id == "octocat/my-weights"
    assert t_gh.revision == "dev"

    t_git = repo_providers.parse_repo_input("https://gitlab.example.com/team/models.git")
    assert t_git.provider == "git"
    assert t_git.repo_id == "https://gitlab.example.com/team/models.git"

    # Civitai .com Model URL vs Version URL vs Download URL
    t_civ_model = repo_providers.parse_repo_input("https://civitai.com/models/12345/my-awesome-lora")
    assert t_civ_model.provider == "civitai"
    assert t_civ_model.civitai_host == "civitai.com"
    assert t_civ_model.civitai_kind == "model"
    assert t_civ_model.civitai_model_id == "12345"

    t_civ_red_ver = repo_providers.parse_repo_input("https://civitai.red/models/12345/slug?modelVersionId=67890")
    assert t_civ_red_ver.provider == "civitai"
    assert t_civ_red_ver.civitai_host == "civitai.red"
    assert t_civ_red_ver.civitai_kind == "version"
    assert t_civ_red_ver.civitai_version_id == "67890"

    t_civ_red_dl = repo_providers.parse_repo_input(
        "https://civitai.red/api/download/models/99887?type=Model&format=SafeTensor"
    )
    assert t_civ_red_dl.provider == "civitai"
    assert t_civ_red_dl.civitai_host == "civitai.red"
    assert t_civ_red_dl.civitai_kind == "version"
    assert t_civ_red_dl.civitai_version_id == "99887"
    assert t_civ_red_dl.civitai_query.get("format") == "SafeTensor"


def test_dual_mode_filtering_extensions_and_scy_models():
    raw_entries = [
        {"path": "README.md", "size": 100},
        {"path": "config.json", "size": 200},
        {"path": "tokenizer.bin", "size": 300},
        {"path": "flux_dev.safetensors", "size": 1024},
        {"path": "quant/model-q4.gguf", "size": 2048},
        {"path": "legacy/sd15.ckpt", "size": 4096},
        {"path": "encrypted/secret.senc", "size": 8192},
        {"path": "scy_models/checkpoint/base.senc", "size": 10000},
        {"path": "scy_models/lora/style/anime.safetensors", "size": 5000},
        {"path": "scy_model/unet/flux_unet.gguf", "size": 6000},
        {"path": "scy_models/clip/t5xxl.safetensors", "size": 7000},
        {"path": "scy_models/checkpoints/README.txt", "size": 12},
    ]

    url_fn = lambda p, _e: f"https://example.test/{p}"

    # Mode 1: common weight extensions (.safetensors, .gguf, .ckpt, .senc)
    m1_files, _, _ = repo_providers._filter_entries_by_mode(raw_entries, "extensions", "huggingface", url_fn)
    m1_names = {f.name for f in m1_files}
    assert m1_names == {
        "flux_dev.safetensors",
        "model-q4.gguf",
        "sd15.ckpt",
        "secret.senc",
        "base.senc",
        "anime.safetensors",
        "flux_unet.gguf",
        "t5xxl.safetensors",
    }
    assert "README.md" not in m1_names
    assert "tokenizer.bin" not in m1_names

    # Mode 2: scy_models/ (and scy_model/ compatibility)
    m2_files, m2_cats, _ = repo_providers._filter_entries_by_mode(raw_entries, "scy_models", "huggingface", url_fn)
    cat_map = {(f.category, f.relative_subpath): f for f in m2_files}
    assert ("checkpoints", "base.senc") in cat_map
    assert ("loras", "style/anime.safetensors") in cat_map
    assert ("diffusion_models", "flux_unet.gguf") in cat_map
    assert ("text_encoders", "t5xxl.safetensors") in cat_map
    assert len(cat_map) == 4
    assert set(m2_cats) == {"checkpoints", "loras", "diffusion_models", "text_encoders"}


def test_civitai_model_vs_version_inspection(monkeypatch: pytest.MonkeyPatch):
    """Verify Civitai model URL returns all versions/files and version URL targets specific version."""

    async def _run():
        received_paths: list[str] = []

        async def handle_model(request: web.Request) -> web.Response:
            received_paths.append(request.path)
            return web.json_response({
                "id": 12345,
                "name": "Demo LoRA Pack",
                "type": "LORA",
                "modelVersions": [
                    {
                        "id": 111,
                        "name": "v1.0",
                        "baseModel": "SDXL 1.0",
                        "files": [
                            {
                                "name": "demo_v1.safetensors",
                                "sizeKB": 128000,
                                "primary": True,
                                "type": "Model",
                                "metadata": {"format": "SafeTensor"},
                                "downloadUrl": "https://civitai.com/api/download/models/111",
                            }
                        ],
                    },
                    {
                        "id": 222,
                        "name": "v2.0",
                        "baseModel": "Flux.1 D",
                        "files": [
                            {
                                "name": "demo_v2.safetensors",
                                "sizeKB": 256000,
                                "primary": True,
                                "type": "Model",
                                "metadata": {"format": "SafeTensor"},
                                "downloadUrl": "https://civitai.com/api/download/models/222",
                            }
                        ],
                    },
                ],
            })

        async def handle_version(request: web.Request) -> web.Response:
            received_paths.append(request.path)
            return web.json_response({
                "id": 222,
                "name": "v2.0",
                "baseModel": "Flux.1 D",
                "model": {"name": "Demo LoRA Pack", "type": "LORA"},
                "files": [
                    {
                        "name": "demo_v2.safetensors",
                        "sizeKB": 256000,
                        "primary": True,
                        "type": "Model",
                        "metadata": {"format": "SafeTensor"},
                        "downloadUrl": "https://civitai.com/api/download/models/222",
                    }
                ],
            })

        app = web.Application()
        app.router.add_get("/api/v1/models/12345", handle_model)
        app.router.add_get("/api/v1/model-versions/222", handle_version)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]

        # Redirect https://civitai.red/... -> http://127.0.0.1:{port}/... inside ClientSession.get
        orig_get = aiohttp.ClientSession.get

        def patched_get(self, url, *args, **kwargs):
            rewritten = str(url).replace("https://civitai.red", f"http://127.0.0.1:{port}")
            return orig_get(self, rewritten, *args, **kwargs)

        monkeypatch.setattr(aiohttp.ClientSession, "get", patched_get)

        try:
            res_model = await repo_providers.inspect_repository("https://civitai.red/models/12345/demo-lora")
            assert res_model.provider == "civitai"
            assert res_model.civitai_host == "civitai.red"
            assert res_model.civitai_kind == "model"
            assert res_model.recommended_category == "loras"
            assert len(res_model.files) == 2
            assert {f.name for f in res_model.files} == {"demo_v1.safetensors", "demo_v2.safetensors"}
            # Ensure download URL preserves civitai.red host
            assert all(f.download_url.startswith("https://civitai.red/") for f in res_model.files)

            res_ver = await repo_providers.inspect_repository("https://civitai.red/api/download/models/222")
            assert res_ver.civitai_kind == "version"
            assert len(res_ver.files) == 1
            assert res_ver.files[0].name == "demo_v2.safetensors"
            assert res_ver.files[0].recommended_category == "loras"
        finally:
            await runner.cleanup()

    asyncio.run(_run())


def test_local_scan_and_primary_repo_three_way_diff(
    isolated_comfy_dirs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    ckpt_dir = isolated_comfy_dirs["models"] / "checkpoints"
    lora_dir = isolated_comfy_dirs["models"] / "loras"

    (ckpt_dir / "synced_model.senc").write_bytes(b"SENC_SYNCED")
    (ckpt_dir / "local_only.safetensors").write_bytes(b"LOCAL_ONLY")
    (lora_dir / "local_quant.gguf").write_bytes(b"GGUF_LOCAL")

    safe_comfyui.configure(primary_repo="alice/primary-vault", primary_repo_provider="huggingface")

    fake_remote = repo_providers.RepoInspectResult(
        provider="huggingface",
        repo_id="alice/primary-vault",
        revision="main",
        endpoint="https://huggingface.co",
        mode="scy_models",
        files=[
            repo_providers.RepoFile(
                path="scy_models/checkpoints/synced_model.senc",
                name="synced_model.senc",
                size=11,
                ext=".senc",
                is_encrypted=True,
                download_url="https://huggingface.co/alice/primary-vault/resolve/main/scy_models/checkpoints/synced_model.senc",
                provider="huggingface",
                category="checkpoints",
                recommended_category="checkpoints",
                relative_subpath="synced_model.senc",
            ),
            repo_providers.RepoFile(
                path="scy_models/checkpoints/remote_only.senc",
                name="remote_only.senc",
                size=4096,
                ext=".senc",
                is_encrypted=True,
                download_url="https://huggingface.co/alice/primary-vault/resolve/main/scy_models/checkpoints/remote_only.senc",
                provider="huggingface",
                category="checkpoints",
                recommended_category="checkpoints",
                relative_subpath="remote_only.senc",
            ),
        ],
        categories=["checkpoints"],
    )

    async def fake_inspect(*args, **kwargs):
        return fake_remote

    monkeypatch.setattr(model_hub, "inspect_repository", fake_inspect)

    cache = model_hub.PrimaryRepoCache()
    data = asyncio.run(model_hub.get_local_and_primary_models(refresh_primary=True, primary_cache=cache))

    assert data["primary_repo"]["configured"] is True
    assert data["primary_repo"]["synced"] is True
    assert data["counts"]["synced"] == 1
    assert data["counts"]["local_only"] == 2
    assert data["counts"]["remote_only"] == 1

    cat_map = {c["name"]: c["models"] for c in data["categories"]}
    ckpt_status = {m["relative_path"]: m["sync_status"] for m in cat_map["checkpoints"]}
    assert ckpt_status == {
        "synced_model.senc": "synced",
        "local_only.safetensors": "local_only",
        "remote_only.senc": "remote_only",
    }
    lora_status = {m["relative_path"]: m["sync_status"] for m in cat_map["loras"]}
    assert lora_status == {"local_quant.gguf": "local_only"}


def test_parallel_chunked_download_fallback_redirect_and_cancel(isolated_comfy_dirs: dict[str, Path]):
    """End-to-end test against local aiohttp servers covering:
    1. Single-file parallel Range chunk download & byte-exact hash check
    2. Fallback single-stream download when server does not support Range
    3. Cross-host redirect strips Authorization header (Civitai -> R2/S3 pattern)
    4. Multi-file concurrent downloads & cancellation cleaning .part files
    """
    payload_a = os.urandom(256 * 1024 + 137)  # ~256 KiB
    payload_b = os.urandom(64 * 1024 + 59)
    payload_c = os.urandom(48 * 1024 + 17)

    safe_comfyui.configure(
        download_concurrency=3,
        download_chunks=4,
        civitai_token="civ_SECRET_REDIRECT_TOKEN",
    )

    async def _run():
        range_requests: list[str] = []
        cdn_saw_auth: list[bool] = []

        # Server 1: Origin server (supports Range on /chunked, no Range on /noranges, 302 on /civitai-dl, slow on /slow)
        async def handle_chunked(request: web.Request) -> web.StreamResponse:
            if request.method == "HEAD":
                return web.Response(
                    status=200,
                    headers={"Content-Length": str(len(payload_a)), "Accept-Ranges": "bytes"},
                )
            rng = request.headers.get("Range")
            if rng and rng.startswith("bytes="):
                range_requests.append(rng)
                start_s, end_s = rng[len("bytes="):].split("-", 1)
                start = int(start_s)
                end = int(end_s) if end_s else len(payload_a) - 1
                chunk = payload_a[start : end + 1]
                return web.Response(
                    status=206,
                    body=chunk,
                    headers={
                        "Content-Length": str(len(chunk)),
                        "Content-Range": f"bytes {start}-{end}/{len(payload_a)}",
                        "Accept-Ranges": "bytes",
                    },
                )
            return web.Response(status=200, body=payload_a)

        async def handle_no_range(request: web.Request) -> web.Response:
            if request.method == "HEAD":
                return web.Response(status=405)
            return web.Response(status=200, body=payload_b)

        async def handle_slow(request: web.Request) -> web.StreamResponse:
            if request.method == "HEAD":
                return web.Response(status=405)
            resp = web.StreamResponse(status=200, headers={"Content-Length": str(1024 * 1024)})
            await resp.prepare(request)
            for _ in range(100):
                await resp.write(b"X" * 1024)
                await asyncio.sleep(0.05)
            return resp

        # Server 2: Separate host/port simulating Cloudflare R2/S3 (rejects Authorization header!)
        async def handle_cdn(request: web.Request) -> web.Response:
            has_auth = "Authorization" in request.headers
            cdn_saw_auth.append(has_auth)
            if has_auth:
                return web.Response(status=400, text="S3/R2 rejects extra Authorization header")
            if request.method == "HEAD":
                return web.Response(
                    status=200,
                    headers={"Content-Length": str(len(payload_c)), "Accept-Ranges": "bytes"},
                )
            return web.Response(status=200, body=payload_c)

        app2 = web.Application()
        app2.router.add_route("*", "/r2-object", handle_cdn)
        runner2 = web.AppRunner(app2)
        await runner2.setup()
        site2 = web.TCPSite(runner2, "127.0.0.1", 0)
        await site2.start()
        port2 = site2._server.sockets[0].getsockname()[1]

        async def handle_redirect(request: web.Request) -> web.Response:
            # Origin expects Authorization from --safe-civitai-token
            if request.headers.get("Authorization") != "Bearer civ_SECRET_REDIRECT_TOKEN":
                return web.Response(status=401, text="Missing Civitai token")
            # Redirect to different host/port (localhost vs 127.0.0.1:port2)
            raise web.HTTPFound(location=f"http://127.0.0.1:{port2}/r2-object")

        app1 = web.Application()
        app1.router.add_route("*", "/chunked", handle_chunked)
        app1.router.add_route("*", "/noranges", handle_no_range)
        app1.router.add_route("*", "/civitai-dl", handle_redirect)
        app1.router.add_route("*", "/slow", handle_slow)
        runner1 = web.AppRunner(app1)
        await runner1.setup()
        site1 = web.TCPSite(runner1, "127.0.0.1", 0)
        await site1.start()
        port1 = site1._server.sockets[0].getsockname()[1]

        # Lower chunk threshold to 32 KiB so 256 KiB triggers multi-chunk parallel download
        mgr = model_hub.ModelTransferManager(chunk_threshold_bytes=32 * 1024)
        folder_paths.filename_list_cache["checkpoints"] = (["stale.ckpt"], {}, 0.0)

        try:
            # Launch 3 concurrent downloads simultaneously
            t1 = await mgr.start_download(
                provider="huggingface",
                download_url=f"http://127.0.0.1:{port1}/chunked",
                target_category="checkpoints",
                relative_subpath="chunked_model.safetensors",
            )
            t2 = await mgr.start_download(
                provider="huggingface",
                download_url=f"http://127.0.0.1:{port1}/noranges",
                target_category="loras",
                relative_subpath="fallback_lora.safetensors",
            )
            t3 = await mgr.start_download(
                provider="civitai",
                download_url=f"http://localhost:{port1}/civitai-dl",
                target_category="checkpoints",
                relative_subpath="civitai_r2.safetensors",
            )

            await asyncio.gather(
                mgr.wait_for_task(t1.task_id),
                mgr.wait_for_task(t2.task_id),
                mgr.wait_for_task(t3.task_id),
            )

            assert mgr.get_task(t1.task_id).status == "completed"
            assert mgr.get_task(t2.task_id).status == "completed"
            assert mgr.get_task(t3.task_id).status == "completed"

            # Verify multiple Range chunk requests were actually issued
            assert len(range_requests) >= 2
            assert mgr.get_task(t1.task_id).chunks >= 2

            # Verify cross-host redirect stripped Authorization
            assert cdn_saw_auth and all(not saw for saw in cdn_saw_auth)

            # Verify byte-exact content & no leftover .part files
            p1 = isolated_comfy_dirs["models"] / "checkpoints" / "chunked_model.safetensors"
            p2 = isolated_comfy_dirs["models"] / "loras" / "fallback_lora.safetensors"
            p3 = isolated_comfy_dirs["models"] / "checkpoints" / "civitai_r2.safetensors"
            assert hashlib.sha256(p1.read_bytes()).hexdigest() == hashlib.sha256(payload_a).hexdigest()
            assert hashlib.sha256(p2.read_bytes()).hexdigest() == hashlib.sha256(payload_b).hexdigest()
            assert hashlib.sha256(p3.read_bytes()).hexdigest() == hashlib.sha256(payload_c).hexdigest()
            assert not Path(str(p1) + ".scydownload.part").exists()

            # Verify ComfyUI folder_paths cache was invalidated
            assert "checkpoints" not in folder_paths.filename_list_cache

            # Test cancellation cleans up .scydownload.part
            t_slow = await mgr.start_download(
                provider="huggingface",
                download_url=f"http://127.0.0.1:{port1}/slow",
                target_category="checkpoints",
                relative_subpath="cancelled.safetensors",
            )
            await asyncio.sleep(0.15)
            await mgr.cancel_task(t_slow.task_id)
            assert mgr.get_task(t_slow.task_id).status == "cancelled"
            slow_dest = isolated_comfy_dirs["models"] / "checkpoints" / "cancelled.safetensors"
            assert not slow_dest.exists()
            assert not Path(str(slow_dest) + ".scydownload.part").exists()
        finally:
            await runner1.cleanup()
            await runner2.cleanup()

    asyncio.run(_run())


def test_one_click_upload_raw_and_encrypt_senc(
    isolated_comfy_dirs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    ckpt_dir = isolated_comfy_dirs["models"] / "checkpoints"
    plain_path = ckpt_dir / "tiny_plain.safetensors"
    orig_tensors = {"weight": torch.arange(16, dtype=torch.float32).reshape(4, 4)}
    save_safetensors(orig_tensors, str(plain_path))
    orig_bytes = plain_path.read_bytes()

    safe_comfyui.configure(
        primary_repo="alice/primary-vault",
        primary_repo_provider="huggingface",
        hf_token="hf_UPLOAD_TEST_TOKEN",
    )

    uploaded_records: list[dict[str, Any]] = []

    async def fake_upload_file_to_repo(local_file_path: str, **kwargs):
        data = Path(local_file_path).read_bytes()
        uploaded_records.append({
            "local_file_path": local_file_path,
            "bytes": data,
            "category": kwargs["category"],
            "relative_subpath": kwargs["relative_subpath"],
        })
        return {
            "provider": "huggingface",
            "repo_id": "alice/primary-vault",
            "remote_path": f"scy_models/{kwargs['category']}/{kwargs['relative_subpath']}",
        }

    monkeypatch.setattr(model_hub, "upload_file_to_repo", fake_upload_file_to_repo)

    async def _run():
        mgr = model_hub.ModelTransferManager()

        # 1. Raw upload
        t_raw = await mgr.start_upload(
            category="checkpoints",
            relative_path="tiny_plain.safetensors",
            upload_mode="raw",
        )
        await mgr.wait_for_task(t_raw.task_id)
        assert mgr.get_task(t_raw.task_id).status == "completed"
        assert uploaded_records[0]["relative_subpath"] == "tiny_plain.safetensors"
        assert uploaded_records[0]["bytes"] == orig_bytes

        # 2. Encrypt as .senc then upload (original local file must remain untouched, temp .senc cleaned)
        t_enc = await mgr.start_upload(
            category="checkpoints",
            relative_path="tiny_plain.safetensors",
            upload_mode="encrypt_senc",
        )
        await mgr.wait_for_task(t_enc.task_id)
        assert mgr.get_task(t_enc.task_id).status == "completed"
        rec_enc = uploaded_records[1]
        assert rec_enc["relative_subpath"] == "tiny_plain.senc"
        assert rec_enc["bytes"].startswith(b"SENC")
        # Temp encrypted file must have been deleted after upload
        assert not os.path.exists(rec_enc["local_file_path"])
        # Original plaintext file must remain untouched
        assert plain_path.read_bytes() == orig_bytes

        # Verify uploaded SENC bytes decrypt cleanly back to original tensors
        verify_path = ckpt_dir / "verify_uploaded.senc"
        verify_path.write_bytes(rec_enc["bytes"])
        sd, _meta = senc_weights.decrypt_weights_to_state_dict(str(verify_path))
        assert torch.equal(sd["weight"], orig_tensors["weight"])

    asyncio.run(_run())


def test_path_traversal_blocked_and_web_assets_exist(isolated_comfy_dirs: dict[str, Path]):
    with pytest.raises(ValueError):
        model_hub.resolve_download_target("checkpoints", "../../evil.safetensors")

    with pytest.raises(ValueError):
        model_hub.resolve_download_target("nonexistent_category", "model.safetensors")

    web_dir = Path(safe_comfyui.__file__).resolve().parent / "web"
    model_hub_js = web_dir / "model_hub.js"
    assert model_hub_js.is_file()
    assert (web_dir / "model_hub.css").is_file()

    # Completed downloads must trigger ComfyUI node definition refresh globally
    js_text = model_hub_js.read_text(encoding="utf-8")
    assert "Comfy.RefreshNodeDefinitions" in js_text
    assert "reloadNodeDefs" in js_text
    assert "scheduleComfyNodeModelsRefresh" in js_text

    # Verify routes register cleanly on an aiohttp RouteTableDef
    routes = web.RouteTableDef()
    model_hub_routes.add_routes(routes)
    registered_paths = {r.path for r in routes if isinstance(r, web.RouteDef)}
    assert "/safe_comfyui/models/local" in registered_paths
    assert "/safe_comfyui/models/repo/inspect" in registered_paths
    assert "/safe_comfyui/models/download" in registered_paths
    assert "/safe_comfyui/models/upload" in registered_paths
    assert "/safe_comfyui/models/transfers" in registered_paths
    assert "/safe_comfyui/models/transfers/{task_id}/cancel" in registered_paths
