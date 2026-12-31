"""Mandatory TLS/HTTPS credential management, hardened SSLContext, and HSTS middleware."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import ipaddress
import os
import socket
import ssl
import sys
from typing import Iterable
import uuid

from aiohttp import web
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from . import get_config, is_safe_mode

_WILDCARD_ADDRS = frozenset({"", "0.0.0.0", "::", "*"})


def _resolve_tls_dir(tls_dir: str | None) -> str:
    if tls_dir:
        return os.path.abspath(tls_dir)
    cfg_dir = get_config().tls_dir
    if cfg_dir:
        return os.path.abspath(cfg_dir)
    if "folder_paths" in sys.modules:
        return os.path.abspath(sys.modules["folder_paths"].get_system_user_directory("tls"))
    try:
        import folder_paths

        return os.path.abspath(folder_paths.get_system_user_directory("tls"))
    except Exception:
        return os.path.abspath(os.path.join(os.getcwd(), "user", "__tls"))


def _build_required_sans(listen_addrs: Iterable[str] | str) -> list[x509.GeneralName]:
    if isinstance(listen_addrs, str):
        raw_items: Iterable[str] = [listen_addrs]
    else:
        raw_items = listen_addrs

    tokens: list[str] = ["localhost", "127.0.0.1", "::1"]
    try:
        host = socket.gethostname().strip()
        if host and host not in _WILDCARD_ADDRS:
            host.encode("ascii")
            tokens.append(host)
    except Exception:
        pass

    for item in raw_items:
        if not item:
            continue
        for part in str(item).split(","):
            addr = part.strip()
            if addr.startswith("[") and addr.endswith("]"):
                addr = addr[1:-1].strip()
            if addr in _WILDCARD_ADDRS:
                continue
            tokens.append(addr)

    sans: list[x509.GeneralName] = []
    seen_keys: set[tuple[str, str]] = set()
    for token in tokens:
        try:
            ip_obj = ipaddress.ip_address(token)
            key = ("ip", str(ip_obj))
            if key not in seen_keys:
                seen_keys.add(key)
                sans.append(x509.IPAddress(ip_obj))
        except ValueError:
            key = ("dns", token.lower())
            if key not in seen_keys:
                seen_keys.add(key)
                sans.append(x509.DNSName(token))
    return sans


def _san_key(gn: x509.GeneralName) -> tuple[str, str]:
    if isinstance(gn, x509.IPAddress):
        return ("ip", str(gn.value))
    if isinstance(gn, x509.DNSName):
        return ("dns", gn.value.lower())
    return ("other", repr(gn))


def _is_existing_cert_reusable(
    cert_path: str,
    key_path: str,
    required_sans: list[x509.GeneralName],
) -> bool:
    if not (os.path.isfile(cert_path) and os.path.isfile(key_path)):
        return False
    try:
        create_hardened_ssl_context(cert_path, key_path)
        with open(cert_path, "rb") as fh:
            cert = x509.load_pem_x509_certificate(fh.read())
        now = datetime.now(timezone.utc)
        if cert.not_valid_before_utc > now or cert.not_valid_after_utc <= now + timedelta(hours=24):
            return False
        san_ext = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName)
        existing_keys = {_san_key(gn) for gn in san_ext.value}
        required_keys = {_san_key(gn) for gn in required_sans}
        return required_keys.issubset(existing_keys)
    except Exception:
        return False


def _atomic_write_bytes(path: str, data: bytes, *, mode: int | None = None) -> None:
    tmp_path = f"{path}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data)
            fh.flush()
        if mode is not None:
            try:
                os.chmod(tmp_path, mode)
            except OSError:
                pass
        os.replace(tmp_path, path)
        if mode is not None:
            try:
                os.chmod(path, mode)
            except OSError:
                pass
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


def _generate_self_signed_tls(
    cert_path: str,
    key_path: str,
    sans: list[x509.GeneralName],
) -> None:
    private_key = ec.generate_private_key(ec.SECP256R1())
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "Safe-ComfyUI Local TLS"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Safe-ComfyUI"),
    ])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=True,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(private_key.public_key()),
            critical=False,
        )
        .sign(private_key, hashes.SHA256())
    )

    key_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    cert_pem = cert.public_bytes(serialization.Encoding.PEM)

    parent = os.path.dirname(cert_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    _atomic_write_bytes(key_path, key_pem, mode=0o600)
    _atomic_write_bytes(cert_path, cert_pem)


def ensure_tls_credentials(
    certfile: str | None,
    keyfile: str | None,
    tls_dir: str | None = None,
    listen_addrs: Iterable[str] | str = (),
) -> tuple[str, str]:
    """Validate user-supplied TLS cert/key (fail-closed) or auto-generate self-signed credentials."""
    has_cert = bool(certfile)
    has_key = bool(keyfile)
    if has_cert != has_key:
        raise ValueError(
            "TLS configuration error: both --tls-certfile and --tls-keyfile must be provided together."
        )

    if has_cert and has_key:
        cert_abs = os.path.abspath(str(certfile))
        key_abs = os.path.abspath(str(keyfile))
        if not os.path.isfile(cert_abs):
            raise FileNotFoundError(f"TLS certificate file not found: {cert_abs}")
        if not os.path.isfile(key_abs):
            raise FileNotFoundError(f"TLS private key file not found: {key_abs}")
        try:
            with open(cert_abs, "rb") as fh:
                x509.load_pem_x509_certificate(fh.read())
            create_hardened_ssl_context(cert_abs, key_abs)
        except Exception as exc:
            raise ValueError(f"Invalid TLS certificate/key pair: {exc}") from exc
        return cert_abs, key_abs

    resolved_dir = _resolve_tls_dir(tls_dir)
    os.makedirs(resolved_dir, exist_ok=True)
    cert_path = os.path.join(resolved_dir, "server.crt")
    key_path = os.path.join(resolved_dir, "server.key")

    required_sans = _build_required_sans(listen_addrs)
    if _is_existing_cert_reusable(cert_path, key_path, required_sans):
        return cert_path, key_path

    _generate_self_signed_tls(cert_path, key_path, required_sans)
    return cert_path, key_path


def create_hardened_ssl_context(certfile: str, keyfile: str) -> ssl.SSLContext:
    """Create a TLSv1.2+ server SSLContext with compression disabled."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.options |= ssl.OP_NO_COMPRESSION
    if hasattr(ssl, "OP_NO_RENEGOTIATION"):
        ctx.options |= ssl.OP_NO_RENEGOTIATION
    ctx.verify_mode = ssl.CERT_NONE
    ctx.load_cert_chain(certfile=certfile, keyfile=keyfile)
    return ctx


def _apply_security_headers(resp: web.StreamResponse) -> None:
    if not resp.prepared:
        resp.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")


@web.middleware
async def hsts_middleware(request: web.Request, handler):
    """Attach HSTS and X-Content-Type-Options headers when Safe Mode HTTPS is active."""
    should_add = (is_safe_mode() and get_config().enforce_https) or request.secure
    try:
        resp = await handler(request)
    except web.HTTPException as exc:
        if should_add:
            _apply_security_headers(exc)
        raise
    if should_add:
        _apply_security_headers(resp)
    return resp


__all__ = [
    "ensure_tls_credentials",
    "create_hardened_ssl_context",
    "hsts_middleware",
]
