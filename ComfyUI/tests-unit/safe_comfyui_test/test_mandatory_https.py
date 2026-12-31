"""Tests for mandatory TLS/HTTPS, SAN cert auto-gen/reuse, fail-closed args, and WSS (R4)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import ipaddress
from pathlib import Path
import ssl

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
import pytest

import safe_comfyui
import server as server_mod
from app.assets.manager import NoAssets
from comfy.cli_args import args
from safe_comfyui import tls_manager

from safe_comfyui_test_helpers import find_free_port


# ---------------------------------------------------------------------------
# M1 Core Unit Tests: tls_manager
# ---------------------------------------------------------------------------


def test_tls_manager_autogen_san_and_reuse(tmp_path: Path):
    tls_dir = tmp_path / "tls"
    cert1, key1 = tls_manager.ensure_tls_credentials(
        None,
        None,
        str(tls_dir),
        listen_addrs=["0.0.0.0", "::", "127.0.0.1", "my-custom.local"],
    )
    assert Path(cert1).is_file()
    assert Path(key1).is_file()

    cert_obj = x509.load_pem_x509_certificate(Path(cert1).read_bytes())
    san_ext = cert_obj.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    ips = {str(ip) for ip in san_ext.get_values_for_type(x509.IPAddress)}
    dns = {d.lower() for d in san_ext.get_values_for_type(x509.DNSName)}
    assert "127.0.0.1" in ips
    assert "::1" in ips
    assert "0.0.0.0" not in ips
    assert "localhost" in dns
    assert "my-custom.local" in dns
    serial1 = cert_obj.serial_number

    # Same listen_addrs reuses existing valid certificate
    cert2, key2 = tls_manager.ensure_tls_credentials(
        None,
        None,
        str(tls_dir),
        listen_addrs=["127.0.0.1", "my-custom.local"],
    )
    assert cert2 == cert1
    assert key2 == key1
    assert x509.load_pem_x509_certificate(Path(cert2).read_bytes()).serial_number == serial1

    # Adding a new SAN address triggers regeneration
    cert3, _ = tls_manager.ensure_tls_credentials(
        None,
        None,
        str(tls_dir),
        listen_addrs=["127.0.0.1", "extra-san.local"],
    )
    cert3_obj = x509.load_pem_x509_certificate(Path(cert3).read_bytes())
    assert cert3_obj.serial_number != serial1
    dns3 = {
        d.lower()
        for d in cert3_obj.extensions.get_extension_for_class(x509.SubjectAlternativeName)
        .value.get_values_for_type(x509.DNSName)
    }
    assert "extra-san.local" in dns3


def test_tls_manager_regenerates_near_expiry_cert(tmp_path: Path):
    tls_dir = tmp_path / "tls_exp"
    tls_dir.mkdir(parents=True, exist_ok=True)
    cert_path = tls_dir / "server.crt"
    key_path = tls_dir / "server.key"

    priv = ec.generate_private_key(ec.SECP256R1())
    now = datetime.now(timezone.utc)
    expiring_cert = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "old")]))
        .issuer_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "old")]))
        .public_key(priv.public_key())
        .serial_number(11111)
        .not_valid_before(now - timedelta(days=30))
        .not_valid_after(now + timedelta(hours=1))  # < 24h threshold
        .add_extension(
            x509.SubjectAlternativeName([
                x509.DNSName("localhost"),
                x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
                x509.IPAddress(ipaddress.ip_address("::1")),
            ]),
            critical=False,
        )
        .sign(priv, hashes.SHA256())
    )
    key_path.write_bytes(
        priv.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(expiring_cert.public_bytes(serialization.Encoding.PEM))

    new_cert, _ = tls_manager.ensure_tls_credentials(None, None, str(tls_dir), ["127.0.0.1"])
    loaded = x509.load_pem_x509_certificate(Path(new_cert).read_bytes())
    assert loaded.serial_number != 11111


def test_tls_manager_fail_closed_partial_or_invalid_args(tmp_path: Path):
    tls_dir = tmp_path / "tls"
    cert, key = tls_manager.ensure_tls_credentials(None, None, str(tls_dir), ["127.0.0.1"])

    # Only certfile or only keyfile -> ValueError
    with pytest.raises(ValueError, match="must be provided together"):
        tls_manager.ensure_tls_credentials(cert, None, str(tls_dir), ["127.0.0.1"])
    with pytest.raises(ValueError, match="must be provided together"):
        tls_manager.ensure_tls_credentials(None, key, str(tls_dir), ["127.0.0.1"])

    # Non-existent files -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        tls_manager.ensure_tls_credentials(str(tmp_path / "missing.crt"), key, str(tls_dir))
    with pytest.raises(FileNotFoundError):
        tls_manager.ensure_tls_credentials(cert, str(tmp_path / "missing.key"), str(tls_dir))

    # Corrupt cert/key -> ValueError
    bad_cert = tmp_path / "bad.crt"
    bad_cert.write_text("not a cert", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid TLS"):
        tls_manager.ensure_tls_credentials(str(bad_cert), key, str(tls_dir))


def test_hardened_ssl_context_and_hsts_middleware(tmp_path: Path):
    cert, key = tls_manager.ensure_tls_credentials(None, None, str(tmp_path / "tls"), ["127.0.0.1"])
    ctx = tls_manager.create_hardened_ssl_context(cert, key)
    assert ctx.minimum_version == ssl.TLSVersion.TLSv1_2
    assert bool(ctx.options & ssl.OP_NO_COMPRESSION)


@pytest.mark.asyncio
async def test_hsts_middleware_headers():
    safe_comfyui.configure(enabled=True, enforce_https=True)
    app = web.Application(middlewares=[tls_manager.hsts_middleware])

    async def _ok(_request):
        return web.json_response({"ok": True})

    app.router.add_get("/ping", _ok)
    async with TestClient(TestServer(app)) as client:
        resp = await client.get("/ping")
        assert resp.status == 200
        assert "max-age=31536000" in resp.headers.get("Strict-Transport-Security", "")
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"


# ---------------------------------------------------------------------------
# M3 Integration Test: Live PromptServer.start_multi_address HTTPS & WSS
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_prompt_server_enforces_https_and_rejects_http(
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
    started: dict[str, object] = {}

    def _on_start(scheme, address, bound_port):
        started["scheme"] = scheme
        started["address"] = address
        started["port"] = bound_port

    await ps.start_multi_address([("127.0.0.1", port)], call_on_start=_on_start, verbose=False)
    assert started == {"scheme": "https", "address": "127.0.0.1", "port": port}

    cert_path = tls_dir / "server.crt"
    assert cert_path.is_file()
    client_ssl = ssl.create_default_context(cafile=str(cert_path))

    try:
        async with aiohttp.ClientSession() as session:
            # 1. HTTPS GET /system_stats succeeds with HSTS header
            async with session.get(f"https://127.0.0.1:{port}/system_stats", ssl=client_ssl) as resp:
                assert resp.status == 200
                data = await resp.json()
                assert "system" in data
                assert "Strict-Transport-Security" in resp.headers

            # 2. WSS /ws connects cleanly over TLS
            async with session.ws_connect(f"wss://127.0.0.1:{port}/ws?clientId=tls_test", ssl=client_ssl) as ws:
                msg = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                assert msg["type"] == "status"

            # 3. Plaintext HTTP request to the same port must NOT succeed
            with pytest.raises((aiohttp.ClientError, asyncio.TimeoutError)):
                async with session.get(f"http://127.0.0.1:{port}/system_stats", timeout=aiohttp.ClientTimeout(total=3)) as bad_resp:
                    assert bad_resp.status >= 400
                    body = await bad_resp.text()
                    assert '"system"' not in body
    finally:
        # Close any open sockets/client session on PromptServer
        if getattr(ps, "client_session", None) is not None and not ps.client_session.closed:
            await ps.client_session.close()
