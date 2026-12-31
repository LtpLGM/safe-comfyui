"""Black-box End-to-End security & inference audit against hardened ComfyUI main.py."""

from __future__ import annotations

import asyncio
import io
import json
import os
from pathlib import Path
import ssl
import subprocess
import sys
import threading
import time

import aiohttp
from PIL import Image
import pytest

from safe_comfyui.encrypted_store import is_scfs_file

from safe_comfyui_test_helpers import (
    CANARY_PROMPT,
    COMFY_ROOT,
    find_free_port,
    make_png_bytes,
    parse_png_chunk_types,
    write_synthetic_senc_bundle,
)

CANARY_ERR_PROMPT = "CANARY_ERR_BETA_7742_保密错误测试"
CANARY_UPLOAD_META = "CANARY_UPLOAD_META_GAMMA_5512_上传特征"


def _canary_variants(secrets: list[str]) -> list[str]:
    variants: list[str] = []
    for s in secrets:
        variants.append(s)
        variants.append(json.dumps(s, ensure_ascii=True)[1:-1])
        # Also check major ASCII/CJK segments (>6 chars)
        for part in s.split("_"):
            if len(part) >= 6:
                variants.append(part)
    return list(dict.fromkeys(variants))


def _assert_no_leak_text(text: str, variants: list[str], source: str) -> None:
    for v in variants:
        assert v not in text, f"Plaintext/escaped canary fragment {v!r} leaked in {source}"


def _assert_no_leak_bytes(raw: bytes, variants: list[str], source: str) -> None:
    for v in variants:
        assert v.encode("utf-8") not in raw, f"Canary bytes {v!r} leaked in {source}"


async def _wait_for_https_ready(
    base_url: str,
    cert_path: Path,
    proc: subprocess.Popen[bytes],
    stdout_chunks: list[bytes],
    stderr_chunks: list[bytes],
    timeout_s: float = 90.0,
) -> ssl.SSLContext:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            await asyncio.sleep(0.2)
            out = b"".join(stdout_chunks)
            err = b"".join(stderr_chunks)
            raise RuntimeError(
                f"ComfyUI exited early with code {proc.returncode}\n"
                f"STDOUT:\n{out.decode('utf-8', errors='replace')}\n"
                f"STDERR:\n{err.decode('utf-8', errors='replace')}"
            )
        if cert_path.is_file():
            try:
                ssl_ctx = ssl.create_default_context(cafile=str(cert_path))
                async with aiohttp.ClientSession() as session:
                    async with session.get(
                        f"{base_url}/system_stats",
                        ssl=ssl_ctx,
                        timeout=aiohttp.ClientTimeout(total=2.0),
                    ) as resp:
                        if resp.status == 200:
                            return ssl_ctx
            except Exception:
                pass
        await asyncio.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for hardened ComfyUI at {base_url}")


@pytest.mark.asyncio
@pytest.mark.parametrize("io_mode", ["encrypted", "memory"])
async def test_e2e_hardened_comfyui_full_security_and_inference(tmp_path: Path, io_mode: str):
    base = tmp_path / "base"
    inp = tmp_path / "input"
    out = tmp_path / "output"
    tmp_dir = tmp_path / "temp"
    usr = tmp_path / "user"
    tls_dir = tmp_path / "tls"
    cwd_dir = tmp_path / "cwd"
    models = base / "models"
    for d in (
        base,
        inp,
        out,
        tmp_dir,
        usr,
        tls_dir,
        cwd_dir,
        models / "checkpoints",
        models / "loras",
        models / "embeddings",
    ):
        d.mkdir(parents=True, exist_ok=True)

    weight_secret = "e2e-super-secret-weight-passphrase-2026"
    key_file = tmp_path / "weight_key.txt"
    key_file.write_text(weight_secret + "\n", encoding="utf-8")

    # Populate ONLY .senc weights (zero plaintext .safetensors models on disk)
    write_synthetic_senc_bundle(
        models / "checkpoints",
        models / "embeddings",
        models / "loras",
        passphrase=weight_secret,
        kdf_n_log2=10,
    )

    port = find_free_port()
    cmd = [
        sys.executable,
        str(COMFY_ROOT / "main.py"),
        "--cpu",
        "--listen",
        "127.0.0.1",
        "--port",
        str(port),
        "--base-directory",
        str(base),
        "--input-directory",
        str(inp),
        "--output-directory",
        str(out),
        "--temp-directory",
        str(tmp_dir),
        "--user-directory",
        str(usr),
        "--safe-tls-dir",
        str(tls_dir),
        "--safe-weight-key-file",
        str(key_file),
        "--safe-io-mode",
        io_mode,
        "--disable-auto-launch",
    ]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd_dir),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []

    def _drain(stream, bucket: list[bytes]) -> None:
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                bucket.append(chunk)
        except Exception:
            pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
    t_out.start()
    t_err.start()

    base_https = f"https://127.0.0.1:{port}"
    cert_path = tls_dir / "server.crt"
    ws_messages: list[dict] = []

    try:
        ssl_ctx = await _wait_for_https_ready(base_https, cert_path, proc, stdout_chunks, stderr_chunks, timeout_s=90.0)

        async with aiohttp.ClientSession() as session:
            # 1. Plaintext HTTP must fail (no HTTP service)
            with pytest.raises((aiohttp.ClientError, asyncio.TimeoutError)):
                async with session.get(
                    f"http://127.0.0.1:{port}/system_stats",
                    timeout=aiohttp.ClientTimeout(total=3.0),
                ) as bad_resp:
                    assert bad_resp.status >= 400
                    assert '"system"' not in (await bad_resp.text())

            # 2. HTTPS /system_stats succeeds with HSTS and never leaks weight passphrase
            async with session.get(f"{base_https}/system_stats", ssl=ssl_ctx) as stats_resp:
                assert stats_resp.status == 200
                assert "Strict-Transport-Security" in stats_resp.headers
                stats_text = await stats_resp.text()
                assert weight_secret not in stats_text

            # 3. Connect WSS /ws
            client_id = "e2e-safe-client"
            async with session.ws_connect(
                f"wss://127.0.0.1:{port}/ws?clientId={client_id}",
                ssl=ssl_ctx,
            ) as ws:
                first_msg = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                assert first_msg["type"] == "status"

                # 4. Upload input PNG carrying embedded tEXt metadata
                upload_png = make_png_bytes(16, 16, (40, 80, 120), prompt_meta=CANARY_UPLOAD_META)
                form = aiohttp.FormData()
                form.add_field("image", upload_png, filename="uploaded_canary.png", content_type="image/png")
                async with session.post(f"{base_https}/upload/image", data=form, ssl=ssl_ctx) as up_resp:
                    assert up_resp.status == 200
                    up_json = await up_resp.json()
                    uploaded_name = up_json["name"]

                # 5. Save workflow in /userdata with canary prompt
                wf_data = {
                    "nodes": [
                        {
                            "id": 9,
                            "type": "PrimitiveStringMultiline",
                            "widgets_values": [CANARY_PROMPT],
                        }
                    ]
                }
                async with session.post(
                    f"{base_https}/userdata/workflows%2Fe2e_secret.json",
                    json=wf_data,
                    ssl=ssl_ctx,
                ) as wf_resp:
                    assert wf_resp.status == 200

                # 6. Submit full .senc SD3 + TAESD + LoRA + Conditioning + LoadImage + SaveText workflow
                prompt_graph = {
                    "1": {
                        "class_type": "CheckpointLoaderSimple",
                        "inputs": {"ckpt_name": "tiny_sd3_taesd.senc"},
                    },
                    "2": {
                        "class_type": "LoraLoaderModelOnly",
                        "inputs": {
                            "model": ["1", 0],
                            "lora_name": "tiny_lora.senc",
                            "strength_model": 0.7,
                        },
                    },
                    "3": {
                        "class_type": "ConditioningLoader",
                        "inputs": {"conditioning_name": "tiny_cond.senc"},
                    },
                    "4": {
                        "class_type": "EmptySD3LatentImage",
                        "inputs": {"width": 16, "height": 16, "batch_size": 1},
                    },
                    "5": {
                        "class_type": "KSampler",
                        "inputs": {
                            "model": ["2", 0],
                            "seed": 42,
                            "steps": 2,
                            "cfg": 1.0,
                            "sampler_name": "euler",
                            "scheduler": "simple",
                            "positive": ["3", 0],
                            "negative": ["3", 0],
                            "latent_image": ["4", 0],
                            "denoise": 1.0,
                        },
                    },
                    "6": {
                        "class_type": "VAEDecode",
                        "inputs": {"samples": ["5", 0], "vae": ["1", 2]},
                    },
                    "7": {
                        "class_type": "SaveImage",
                        "inputs": {"images": ["6", 0], "filename_prefix": "e2e_safe"},
                    },
                    "8": {
                        "class_type": "LoadImage",
                        "inputs": {"image": uploaded_name},
                    },
                    "9": {
                        "class_type": "PrimitiveStringMultiline",
                        "inputs": {"value": CANARY_PROMPT},
                    },
                    "10": {
                        "class_type": "SaveText",
                        "inputs": {
                            "text": ["9", 0],
                            "filename_prefix": "e2e_text",
                            "format": "txt",
                        },
                    },
                }
                async with session.post(
                    f"{base_https}/prompt",
                    json={
                        "prompt": prompt_graph,
                        "client_id": client_id,
                        "extra_data": {"extra_pnginfo": {"workflow": wf_data}},
                    },
                    ssl=ssl_ctx,
                ) as p_resp:
                    assert p_resp.status == 200, await p_resp.text()
                    p_json = await p_resp.json()
                    prompt_id = p_json["prompt_id"]

                # Poll /history/{prompt_id} and drain WS messages
                history_entry = None
                deadline = time.monotonic() + 60.0
                while time.monotonic() < deadline:
                    try:
                        while True:
                            msg = await asyncio.wait_for(ws.receive_json(), timeout=0.1)
                            ws_messages.append(msg)
                    except (asyncio.TimeoutError, TypeError):
                        pass

                    async with session.get(f"{base_https}/history/{prompt_id}", ssl=ssl_ctx) as h_resp:
                        if h_resp.status == 200:
                            h_json = await h_resp.json()
                            if prompt_id in h_json:
                                history_entry = h_json[prompt_id]
                                break
                    await asyncio.sleep(0.25)

                assert history_entry is not None, "Prompt did not complete within timeout"
                assert history_entry["status"]["status_str"] == "success", history_entry
                saved_images = history_entry["outputs"]["7"]["images"]
                assert len(saved_images) == 1
                out_img_meta = saved_images[0]

                # 7. Download via /view: v0.2.0 preserves embedded metadata in decrypted PNG while disk stays encrypted
                view_params = {
                    "filename": out_img_meta["filename"],
                    "subfolder": out_img_meta.get("subfolder", ""),
                    "type": out_img_meta.get("type", "output"),
                }
                async with session.get(f"{base_https}/view", params=view_params, ssl=ssl_ctx) as v_resp:
                    assert v_resp.status == 200
                    png_bytes = await v_resp.read()

                chunk_types = parse_png_chunk_types(png_bytes)
                assert b"tEXt" in chunk_types
                with Image.open(io.BytesIO(png_bytes)) as im:
                    assert im.size == (16, 16)
                    assert "prompt" in im.info
                    parsed_prompt_meta = json.loads(im.info["prompt"])
                    assert parsed_prompt_meta["9"]["inputs"]["value"] == CANARY_PROMPT

                # 8. Submit invalid prompt with error canary and verify HTTP 400 scrubbing
                bad_prompt = {
                    "1": {
                        "class_type": "KSampler",
                        "inputs": {
                            "seed": CANARY_ERR_PROMPT,
                            "steps": 1,
                            "cfg": 1.0,
                            "sampler_name": "euler",
                            "scheduler": "simple",
                            "denoise": 1.0,
                        },
                    }
                }
                async with session.post(
                    f"{base_https}/prompt",
                    json={"prompt": bad_prompt, "client_id": client_id},
                    ssl=ssl_ctx,
                ) as bad_p_resp:
                    assert bad_p_resp.status == 400
                    bad_p_text = await bad_p_resp.text()

                # 9. Audit /internal/logs, /internal/logs/raw, /history, /queue, /api/jobs
                audit_endpoints: dict[str, str] = {"post_prompt_400": bad_p_text}
                for ep in ("/internal/logs", "/internal/logs/raw", "/history", "/queue", "/api/jobs"):
                    async with session.get(f"{base_https}{ep}", ssl=ssl_ctx) as ep_resp:
                        assert ep_resp.status == 200, f"{ep} returned {ep_resp.status}"
                        audit_endpoints[ep] = await ep_resp.text()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        t_out.join(timeout=5)
        t_err.join(timeout=5)

    stdout_text = b"".join(stdout_chunks).decode("utf-8", errors="replace")
    stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")

    variants = _canary_variants([CANARY_PROMPT, CANARY_ERR_PROMPT, CANARY_UPLOAD_META, weight_secret])

    # A. Zero leakage in stdout, stderr, WS messages, or HTTP audit endpoints
    _assert_no_leak_text(stdout_text, variants, "subprocess stdout")
    _assert_no_leak_text(stderr_text, variants, "subprocess stderr")
    _assert_no_leak_text(json.dumps(ws_messages, ensure_ascii=False), variants, "WebSocket messages")
    for source_name, body in audit_endpoints.items():
        _assert_no_leak_text(body, variants, f"HTTP {source_name}")

    # B. Encrypted SCLG comfyui_detail.log on disk (zero plaintext), zero comfyui.db on disk
    from safe_comfyui.encrypted_log import decrypt_log_bytes, is_sclg_file

    detail_log = cwd_dir / "comfyui_detail.log"
    assert detail_log.exists(), "v0.2.0 must persist encrypted comfyui_detail.log on disk"
    assert is_sclg_file(detail_log), "comfyui_detail.log must be SCLG encrypted"
    decrypted_log_text = decrypt_log_bytes(detail_log.read_bytes()).decode("utf-8", errors="replace")
    assert "Encrypted Detail log" in decrypted_log_text or "Starting server" in decrypted_log_text
    assert not (usr / "comfyui.db").exists()

    for scan_root in (cwd_dir, base, inp, out, tmp_dir, usr):
        for file_path in scan_root.rglob("*"):
            if not file_path.is_file():
                continue
            raw = file_path.read_bytes()
            _assert_no_leak_bytes(raw, variants, f"disk file {file_path}")

    # C. Strict disk-state assertions per io_mode
    assert list(tmp_dir.rglob("*")) == [], f"temp_directory must stay empty in RAM mode, found: {list(tmp_dir.rglob('*'))}"

    if io_mode == "encrypted":
        out_files = [p for p in out.rglob("*") if p.is_file()]
        inp_files = [p for p in inp.rglob("*") if p.is_file()]
        assert len(out_files) >= 2  # SaveImage PNG + SaveText txt (both SCFS encrypted)
        assert len(inp_files) >= 1  # uploaded PNG (SCFS encrypted)
        for p in out_files + inp_files:
            assert is_scfs_file(str(p)), f"Expected SCFS ciphertext on disk: {p}"
            assert not p.read_bytes().startswith(b"\x89PNG")
        for p in usr.rglob("*"):
            if p.is_file():
                assert is_scfs_file(str(p)), f"Expected SCFS ciphertext in user/: {p}"
    else:
        assert [p for p in inp.rglob("*") if p.is_file()] == []
        assert [p for p in out.rglob("*") if p.is_file()] == []
        assert [p for p in usr.rglob("*") if p.is_file()] == []
