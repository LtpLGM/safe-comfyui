"""Challenger empirical boundary, tamper, key-security, and TLS/HTTPS regression probes (R3 & R4)."""

from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
import socket
import ssl
import struct
import subprocess
import sys

import aiohttp
from cryptography import x509
from cryptography.exceptions import InvalidTag
import pytest
import safetensors
import safetensors.torch
import torch

import comfy.utils
import folder_paths
import safe_comfyui
import server as server_mod
from app.assets.manager import NoAssets
from comfy.cli_args import args
from safe_comfyui import senc_weights, tls_manager

from safe_comfyui_test_helpers import COMFY_ROOT, find_free_port


# ---------------------------------------------------------------------------
# R3: .senc Binary Boundary / Tamper / Anti-Hash / Scrypt / Key-Security Probes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,offset,xor_mask",
    [
        ("magic_0", 0, 0xFF),
        ("magic_3", 3, 0x01),
        ("version_major", 4, 0x01),
        ("version_minor", 5, 0x01),
        ("version_patch", 6, 0x01),
        ("kdf_id_0", 7, 0x01),
        ("kdf_id_raw32", 7, 0x03),
        ("kdf_n_log2_0", 8, 0x0A),
        ("kdf_n_log2_11", 8, 0x01),
        ("kdf_r_0", 9, 0x08),
        ("kdf_r_9", 9, 0x01),
        ("kdf_p_0", 10, 0x01),
        ("kdf_p_3", 10, 0x02),
        ("reserved_1", 11, 0x01),
        ("salt_first", 12, 0x80),
        ("salt_last", 43, 0x80),
        ("kek_nonce_first", 44, 0x80),
        ("kek_nonce_last", 55, 0x80),
        ("wrapped_dek_first", 56, 0x80),
        ("wrapped_dek_last", 87, 0x80),
        ("wrapped_dek_tag_first", 88, 0x80),
        ("wrapped_dek_tag_last", 103, 0x80),
        ("index_nonce_first", 104, 0x80),
        ("index_nonce_last", 115, 0x80),
        ("index_len_lsb", 116, 0x01),
        ("index_len_msb", 123, 0x80),
    ],
)
def test_senc_header_byte_flip_fails_cleanly(tmp_path: Path, label: str, offset: int, xor_mask: int):
    sd = {
        "a": torch.randn(4, 4, dtype=torch.float32),
        "b": torch.arange(6, dtype=torch.int8),
        "empty": torch.empty((0, 3), dtype=torch.float16),
    }
    p = tmp_path / "orig.senc"
    senc_weights.encrypt_state_dict(
        sd, p, passphrase="probe-passphrase-32bytes-padding!", metadata={"k": "v"}, kdf_n_log2=10
    )
    raw = bytearray(p.read_bytes())
    raw[offset] ^= xor_mask
    bad_path = tmp_path / f"tamper_{label}.senc"
    bad_path.write_bytes(bytes(raw))

    with pytest.raises((ValueError, InvalidTag)):
        senc_weights.decrypt_weights_to_state_dict(bad_path, passphrase="probe-passphrase-32bytes-padding!")


def test_senc_index_tensor_tamper_and_truncation_no_partial_return(tmp_path: Path):
    sd = {
        "t0": torch.ones(4, 4, dtype=torch.float32),
        "t1": torch.full((4, 4), 2.0, dtype=torch.float32),
    }
    p = tmp_path / "two.senc"
    senc_weights.encrypt_state_dict(sd, p, passphrase="k", kdf_n_log2=10)
    raw = bytearray(p.read_bytes())
    index_len = struct.unpack("<Q", raw[116:124])[0]
    payload_start = 124 + index_len

    # Flip bytes in encrypted index and tensor ciphertext (start, mid, end)
    for offset in (124, 124 + index_len // 2, payload_start - 1, payload_start, len(raw) - 1):
        corrupted = bytearray(raw)
        corrupted[offset] ^= 0x80
        bad_path = tmp_path / f"bad_off_{offset}.senc"
        bad_path.write_bytes(bytes(corrupted))
        with pytest.raises((ValueError, InvalidTag)):
            senc_weights.decrypt_weights_to_state_dict(bad_path, passphrase="k")

    # Truncations at every structural boundary
    for tlen in (0, 3, 4, 123, 124, payload_start - 1, payload_start, len(raw) - 1):
        tp = tmp_path / f"trunc_{tlen}.senc"
        tp.write_bytes(bytes(raw[:tlen]))
        with pytest.raises((ValueError, InvalidTag)):
            senc_weights.decrypt_weights_to_state_dict(tp, passphrase="k")

    # index_len bounds (0, 15, remaining+1, 0x7FFFFFFF, 0x8000000000000000)
    remaining = len(raw) - 124
    for bad_idx_len in (0, 15, remaining + 1, 0x7FFFFFFF, 0x8000000000000000):
        bad_len_bytes = bytearray(raw)
        struct.pack_into("<Q", bad_len_bytes, 116, bad_idx_len)
        bp = tmp_path / f"bad_idx_len_{bad_idx_len}.senc"
        bp.write_bytes(bytes(bad_len_bytes))
        with pytest.raises(ValueError, match="invalid index length"):
            senc_weights.decrypt_weights_to_state_dict(bp, passphrase="k")


def test_senc_antihash_format_rejection_rewrap_and_scrypt_n32768(tmp_path: Path):
    sd = {
        "layer.weight": torch.randn(8, 8, dtype=torch.float32),
        "layer.bias": torch.randn(8, 8, dtype=torch.float16),
    }
    src_st = tmp_path / "ref.safetensors"
    safetensors.torch.save_file(sd, str(src_st), metadata={"secret_meta": "test"})
    src_bytes = src_st.read_bytes()

    senc1 = tmp_path / "w1.senc"
    senc2 = tmp_path / "w2.senc"
    # scrypt N=32768 (kdf_n_log2=15) must NOT hit OpenSSL 32 MiB default memory limit exceeded
    senc_weights.encrypt_weights_file(src_st, senc1, passphrase="pass-n15", kdf_n_log2=15)
    senc_weights.encrypt_weights_file(src_st, senc2, passphrase="pass-n15", kdf_n_log2=15)

    def _digests(data: bytes) -> tuple[str, str, str]:
        s256 = hashlib.sha256(data).hexdigest()
        md5 = hashlib.md5(data).hexdigest()
        return s256, md5, s256[:10]

    h_src = _digests(src_bytes)
    h_1 = _digests(senc1.read_bytes())
    h_2 = _digests(senc2.read_bytes())
    assert all(a != b for a, b in zip(h_1, h_src))
    assert all(a != b for a, b in zip(h_2, h_src))
    assert all(a != b for a, b in zip(h_1, h_2))

    # Standard readers + comfy.utils.safetensors_header must reject / return None
    with pytest.raises(Exception):
        with safetensors.safe_open(str(senc1), framework="pt", device="cpu"):
            pass
    with pytest.raises(Exception):
        safetensors.torch.load_file(str(senc1), device="cpu")
    with pytest.raises(Exception):
        torch.load(str(senc1), map_location="cpu", weights_only=True)
    assert comfy.utils.safetensors_header(str(senc1)) is None

    # Decrypt N=32768 bit-exact
    dec_sd, dec_meta = senc_weights.decrypt_weights_to_state_dict(senc1, passphrase="pass-n15")
    assert dec_meta == {"secret_meta": "test"}
    assert all(torch.equal(dec_sd[k], sd[k]) for k in sd)

    # Rewrap invalidates old passphrase and preserves bit-exact tensors
    senc_weights.rewrap_weights_file(senc1, "pass-n15", "new-pass-unicode-密钥", kdf_n_log2=15)
    with pytest.raises(InvalidTag):
        senc_weights.decrypt_weights_to_state_dict(senc1, passphrase="pass-n15")
    assert senc_weights.verify_weights_file(senc1, src_st, passphrase="new-pass-unicode-密钥")


def test_senc_key_security_and_headless_fail_fast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    secret = "super-secret-weight-passphrase-999"
    key_file = tmp_path / "weight.key"
    key_file.write_text(secret + "\r\n", encoding="utf-8")

    safe_comfyui.configure(enabled=True, weight_key_file=str(key_file))
    for k, v in os.environ.items():
        assert secret not in k and secret not in v
    for a in sys.argv:
        assert secret not in a

    senc_path = tmp_path / "ks.senc"
    senc_weights.encrypt_state_dict({"w": torch.ones(2, 2)}, senc_path, kdf_n_log2=10)
    sd, _ = senc_weights.decrypt_weights_to_state_dict(senc_path)
    assert torch.equal(sd["w"], torch.ones(2, 2))

    senc_weights.clear_weight_passphrase()
    senc_weights.set_key_provider(None)
    monkeypatch.setattr(sys, "stdin", None)
    # Default built-in passphrase ('114514') fails AEAD tag check against custom-encrypted file
    with pytest.raises(InvalidTag):
        senc_weights.decrypt_weights_to_state_dict(senc_path)

    # Files encrypted with built-in default passphrase ('114514') decrypt seamlessly in headless mode
    default_senc = tmp_path / "default_114514.senc"
    senc_weights.encrypt_state_dict({"w": torch.ones(2, 2)}, default_senc, kdf_n_log2=10)
    sd_def, _ = senc_weights.decrypt_weights_to_state_dict(default_senc)
    assert torch.equal(sd_def["w"], torch.ones(2, 2))


# ---------------------------------------------------------------------------
# R4: TLS/HTTPS, Raw TCP/WS/TLS1.0-1.1 Rejection, SANs, Fail-Closed, Traversal
# ---------------------------------------------------------------------------


def test_tls_san_classification_and_mismatched_pair(tmp_path: Path):
    tls_dir = tmp_path / "tls_san"
    cert_p, key_p = tls_manager.ensure_tls_credentials(
        None,
        None,
        str(tls_dir),
        listen_addrs=["0.0.0.0", "::", "*", "", "127.0.0.1", "[::1]", "192.168.10.5", "fe80::1", "comfy.internal"],
    )
    cert_obj = x509.load_pem_x509_certificate(Path(cert_p).read_bytes())
    san = cert_obj.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    ips = {str(x) for x in san.get_values_for_type(x509.IPAddress)}
    dnss = {x.lower() for x in san.get_values_for_type(x509.DNSName)}
    assert {"127.0.0.1", "::1", "192.168.10.5", "fe80::1"}.issubset(ips)
    assert {"localhost", "comfy.internal"}.issubset(dnss)
    assert "0.0.0.0" not in ips and "::" not in ips and "*" not in dnss

    # Mismatched cert/key pair fails closed
    cert2, key2 = tls_manager.ensure_tls_credentials(None, None, str(tmp_path / "tls2"), ["127.0.0.1"])
    with pytest.raises(ValueError, match="Invalid TLS"):
        tls_manager.ensure_tls_credentials(cert_p, key2, str(tls_dir), ["127.0.0.1"])
    with pytest.raises(ValueError, match="must be provided together"):
        tls_manager.ensure_tls_credentials(cert2, None, str(tls_dir), ["127.0.0.1"])
    with pytest.raises(ValueError, match="must be provided together"):
        tls_manager.ensure_tls_credentials(None, key_p, str(tls_dir), ["127.0.0.1"])


def test_main_cli_fail_closed_tls_args(tmp_path: Path):
    cert, key = tls_manager.ensure_tls_credentials(None, None, str(tmp_path / "tls"), ["127.0.0.1"])
    port = find_free_port()
    for extra in (
        ["--tls-certfile", cert],
        ["--tls-keyfile", key],
        ["--tls-certfile", str(tmp_path / "missing.crt"), "--tls-keyfile", str(tmp_path / "missing.key")],
    ):
        proc = subprocess.run(
            [
                sys.executable,
                str(COMFY_ROOT / "main.py"),
                "--cpu",
                "--disable-all-custom-nodes",
                "--listen",
                "127.0.0.1",
                "--port",
                str(port),
                *extra,
            ],
            cwd=str(COMFY_ROOT),
            capture_output=True,
            text=True,
            timeout=45,
        )
        assert proc.returncode != 0


@pytest.mark.asyncio
async def test_live_https_rejects_raw_http_ws_tls10_tls11_and_cross_drive_traversal(
    isolated_comfy_dirs,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    tls_dir = tmp_path / "live_tls"
    safe_comfyui.configure(enabled=True, enforce_https=True, tls_dir=str(tls_dir))
    monkeypatch.setattr(args, "tls_certfile", None)
    monkeypatch.setattr(args, "tls_keyfile", None)

    loop = asyncio.get_running_loop()
    ps = server_mod.PromptServer(loop, NoAssets(args))
    ps.add_routes()

    port = find_free_port()
    await ps.start_multi_address([("127.0.0.1", port)], verbose=False)
    client_ssl = ssl.create_default_context(cafile=str(tls_dir / "server.crt"))

    try:
        # 1. Raw TCP HTTP request must not yield plaintext HTTP response
        with socket.create_connection(("127.0.0.1", port), timeout=1.5) as raw_sock:
            raw_sock.sendall(b"GET /system_stats HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            try:
                resp_bytes = raw_sock.recv(1024)
            except TimeoutError:
                resp_bytes = b""
            assert b"200 OK" not in resp_bytes and b'"system"' not in resp_bytes

        # 2. Raw TLS 1.0 & TLS 1.1 ClientHello records must be rejected by server
        for ver_bytes in (b"\x03\x01", b"\x03\x02"):
            ch_body = ver_bytes + os.urandom(32) + b"\x00\x00\x02\x00\x2f\x01\x00"
            hs = b"\x01" + len(ch_body).to_bytes(3, "big") + ch_body
            record = b"\x16" + ver_bytes + len(hs).to_bytes(2, "big") + hs
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as tls_sock:
                tls_sock.sendall(record)
                try:
                    resp = tls_sock.recv(1024)
                except (ConnectionResetError, TimeoutError):
                    resp = b""
                is_server_hello = len(resp) >= 6 and resp[0] == 0x16 and resp[5] == 0x02
                assert not is_server_hello

        async with aiohttp.ClientSession() as session:
            # 3. Plain ws:// rejected
            with pytest.raises(Exception):
                async with session.ws_connect(f"ws://127.0.0.1:{port}/ws", timeout=3):
                    pass

            # 4. Same-drive path traversal blocked cleanly (400/403) with HSTS
            for url in (
                "/view?filename=../../../etc/passwd",
                "/view?filename=..%2F..%2Fsecret.txt",
                "/view?filename=x.png&subfolder=..\\..\\user\\__tls",
                "/userdata/..%2F__tls%2Fserver.key",
                "/userdata/..%5C..%5Cuser%5C__tls%5Cserver.key",
                "/v2/userdata?path=..%2F__tls",
            ):
                async with session.get(f"https://127.0.0.1:{port}{url}", ssl=client_ssl) as r:
                    assert r.status in (400, 403), f"{url} returned {r.status}"
                    assert "max-age=31536000" in r.headers.get("Strict-Transport-Security", "")

            # 5. Windows cross-drive path traversal must also return 400/403 (not 500) and keep HSTS
            if os.name == "nt":
                base_drive = os.path.splitdrive(str(isolated_comfy_dirs["base"]))[0].upper()
                other_drive = "D:" if base_drive != "D:" else "C:"
                for url in (
                    f"/view?filename=x.png&subfolder={other_drive}/Windows/System32",
                    f"/userdata/{other_drive.replace(':', '%3A')}%2Fother%2Ffile.txt",
                    f"/userdata?dir={other_drive.replace(':', '%3A')}%2Fother",
                    f"/v2/userdata?path={other_drive.replace(':', '%3A')}%2Fother",
                ):
                    async with session.get(f"https://127.0.0.1:{port}{url}", ssl=client_ssl) as r:
                        assert r.status in (400, 403), f"Cross-drive traversal {url} returned HTTP {r.status}"
                        assert "max-age=31536000" in r.headers.get("Strict-Transport-Security", "")

                # /upload/image and /upload/mask cross-drive subfolder checks (must not 500 or write outside/inside)
                from safe_comfyui.encrypted_store import encrypted_store
                from safe_comfyui_test_helpers import make_png_bytes

                form_img = aiohttp.FormData()
                form_img.add_field("image", make_png_bytes(), filename="bad_sub.png", content_type="image/png")
                form_img.add_field("subfolder", f"{other_drive}/Windows/System32")
                async with session.post(f"https://127.0.0.1:{port}/upload/image", data=form_img, ssl=client_ssl) as r:
                    assert r.status in (400, 403), f"/upload/image cross-drive returned HTTP {r.status}"
                    assert "max-age=31536000" in r.headers.get("Strict-Transport-Security", "")

                form_mask = aiohttp.FormData()
                form_mask.add_field("image", make_png_bytes(), filename="mask_probe.png", content_type="image/png")
                form_mask.add_field(
                    "original_ref",
                    f'{{"filename": "x.png", "type": "input", "subfolder": "{other_drive}/Windows/System32"}}',
                )
                async with session.post(f"https://127.0.0.1:{port}/upload/mask", data=form_mask, ssl=client_ssl) as r:
                    assert r.status != 500, "/upload/mask cross-drive crashed with HTTP 500"
                    assert "max-age=31536000" in r.headers.get("Strict-Transport-Security", "")
                    assert not encrypted_store.exists(str(isolated_comfy_dirs["input"] / "mask_probe.png"))
    finally:
        if getattr(ps, "client_session", None) is not None and not ps.client_session.closed:
            await ps.client_session.close()
