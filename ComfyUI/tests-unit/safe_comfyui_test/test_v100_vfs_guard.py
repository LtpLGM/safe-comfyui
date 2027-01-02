"""Black-box acceptance & integration tests for Safe-ComfyUI v1.0.0 global VFS protection (vfs_guard)."""

from __future__ import annotations

import asyncio
import builtins
import importlib.abc
import importlib.util
import io
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import types
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image
import pytest

import folder_paths
import safe_comfyui
from safe_comfyui import encrypted_log, tls_manager
from safe_comfyui.encrypted_store import SCFS_MAGIC, encrypted_store, is_scfs_data, is_scfs_file
from safe_comfyui.vfs_guard import (
    DirectorySentinel,
    PolicyRule,
    SCFSFileProxy,
    install_vfs_guard,
    inspect_caller,
    refresh_controlled_dirs,
    refresh_native_hooks,
    reset_vfs_guard,
    uninstall_vfs_guard,
    vfs_guard,
    vfs_guard_bypass,
)

COMFY_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = COMFY_ROOT.parent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _raw_disk_read(path: Path | str) -> bytes:
    with vfs_guard_bypass():
        fd = os.open(os.fspath(path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            chunks: list[bytes] = []
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                chunks.append(chunk)
            return b"".join(chunks)
        finally:
            os.close(fd)


def _raw_disk_write(path: Path | str, data: bytes) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with vfs_guard_bypass():
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
        fd = os.open(os.fspath(p), flags, 0o600)
        try:
            view = memoryview(data)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
        finally:
            os.close(fd)


def _exec_as_custom_node(
    plugin_name: str,
    rel_file: str,
    code: str,
    extra_globals: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute Python code with a synthetic custom_nodes/<plugin>/<file> frame on the call stack."""
    ns: dict[str, Any] = dict(extra_globals or {})
    filename = f"D:/virtual_comfy/custom_nodes/{plugin_name}/{rel_file}"
    compiled = compile(code, filename, "exec")
    exec(compiled, ns, ns)
    return ns


# ---------------------------------------------------------------------------
# 1. Startup, main.py integration & version
# ---------------------------------------------------------------------------


def test_main_py_installs_vfs_guard_before_custom_nodes_and_no_eager_torch():
    main_src = (COMFY_ROOT / "main.py").read_text(encoding="utf-8")

    idx_custom_paths = main_src.index("\napply_custom_paths()")
    idx_temp_dir = main_src.index("if args.temp_directory:", idx_custom_paths)
    idx_install = main_src.index("install_vfs_guard()")
    idx_prestartup = main_src.index("\nexecute_prestartup_script()")
    idx_torch_guard = main_src.index("if 'torch' in sys.modules:")
    idx_init_nodes = main_src.index("nodes.init_extra_nodes(")

    assert idx_custom_paths < idx_temp_dir < idx_install < idx_prestartup < idx_torch_guard < idx_init_nodes

    # Fresh subprocess: importing and installing vfs_guard must not eagerly import torch/native libs
    probe = (
        "import sys; "
        "import safe_comfyui; "
        "from safe_comfyui.vfs_guard import install_vfs_guard, reset_vfs_guard; "
        "safe_comfyui.configure(enabled=True, io_mode='encrypted'); "
        "install_vfs_guard(start_sentinel=False); "
        "loaded = {m: (m in sys.modules) for m in ('torch', 'cv2', 'imageio', 'torchaudio')}; "
        "reset_vfs_guard(); "
        "import json; print(json.dumps(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(COMFY_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    loaded = json.loads(proc.stdout.strip().splitlines()[-1])
    assert loaded == {"torch": False, "cv2": False, "imageio": False, "torchaudio": False}


def test_cli_safe_version_and_temp_directory_refresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    proc = subprocess.run(
        [sys.executable, str(COMFY_ROOT / "main.py"), "--safe-version"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "1.1.0" in proc.stdout
    assert "Safe-ComfyUI 1.1.0" in proc.stdout

    custom_temp = tmp_path / "cli_temp_root" / "temp"
    custom_temp.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(folder_paths, "temp_directory", str(custom_temp))
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)
    refresh_controlled_dirs()
    assert vfs_guard.is_controlled_path(custom_temp / "scratch.txt")


# ---------------------------------------------------------------------------
# 2. All I/O hook targets on controlled dirs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dir_key", ["output", "input", "user", "temp", "previews"])
def test_file_io_hooks_encrypt_and_decrypt_across_controlled_dirs(
    isolated_comfy_dirs: dict[str, Path],
    dir_key: str,
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=False)
    install_vfs_guard(start_sentinel=False)

    base_dir = isolated_comfy_dirs[dir_key]
    secret_a = f"SENSITIVE_PAYLOAD_{dir_key}_builtins_open"
    secret_b = f"SENSITIVE_PAYLOAD_{dir_key}_io_open"
    secret_c = f"SENSITIVE_PAYLOAD_{dir_key}_path_open"
    secret_d = b"SENSITIVE_BINARY_PATH_BYTES_" + dir_key.encode("ascii")

    # 1. builtins.open
    p1 = base_dir / "builtins_file.txt"
    with builtins.open(p1, "w", encoding="utf-8") as fh:
        fh.write(secret_a)
    raw1 = _raw_disk_read(p1)
    assert raw1.startswith(SCFS_MAGIC)
    assert secret_a.encode("utf-8") not in raw1
    with builtins.open(p1, "r", encoding="utf-8") as fh:
        assert fh.read() == secret_a

    # 2. io.open
    p2 = base_dir / "io_file.txt"
    with io.open(p2, "w", encoding="utf-8") as fh:
        fh.write(secret_b)
    raw2 = _raw_disk_read(p2)
    assert raw2.startswith(SCFS_MAGIC)
    assert secret_b.encode("utf-8") not in raw2
    with io.open(p2, "r", encoding="utf-8") as fh:
        assert fh.read() == secret_b

    # 3. pathlib.Path.open
    p3 = base_dir / "path_open_file.txt"
    with p3.open("w", encoding="utf-8") as fh:
        fh.write(secret_c)
    raw3 = _raw_disk_read(p3)
    assert raw3.startswith(SCFS_MAGIC)
    assert secret_c.encode("utf-8") not in raw3
    with p3.open("r", encoding="utf-8") as fh:
        assert fh.read() == secret_c

    # 4. pathlib.Path.write_bytes & read_bytes
    p4 = base_dir / "path_bytes.bin"
    written_len = p4.write_bytes(secret_d)
    assert written_len == len(secret_d)
    raw4 = _raw_disk_read(p4)
    assert raw4.startswith(SCFS_MAGIC)
    assert secret_d not in raw4
    assert p4.read_bytes() == secret_d


def test_open_modes_truncation_and_proxy_protocol(isolated_comfy_dirs: dict[str, Path]):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]
    target = out_dir / "modes_test.txt"

    # 'x' creates new file, second 'x' fails with FileExistsError
    with open(target, "x", encoding="utf-8") as fh:
        assert isinstance(fh, SCFSFileProxy)
        fh.write("line1")
    with pytest.raises(FileExistsError):
        open(target, "x", encoding="utf-8")

    # 'a' appends
    with open(target, "a", encoding="utf-8") as fh:
        fh.write("-line2")
    with open(target, "r", encoding="utf-8") as fh:
        assert fh.read() == "line1-line2"

    # 'r+' reads and overwrites from offset
    with open(target, "r+", encoding="utf-8") as fh:
        assert fh.read(5) == "line1"
        fh.seek(0)
        fh.write("LINE1")
    with open(target, "rb") as fh:
        assert fh.read() == b"LINE1-line2"

    # Empty 'w' truncates existing file to 0 bytes on close
    with open(target, "w", encoding="utf-8") as fh:
        pass
    assert _raw_disk_read(target).startswith(SCFS_MAGIC)
    with open(target, "rb") as fh:
        assert fh.read() == b""

    # Mode direction & fileno constraints
    with open(target, "wb") as fh:
        with pytest.raises(io.UnsupportedOperation):
            fh.read()
        with pytest.raises(io.UnsupportedOperation):
            fh.fileno()
    with open(target, "rb") as fh:
        with pytest.raises(io.UnsupportedOperation):
            fh.write(b"x")

    # Non-existent 'r' raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        open(out_dir / "does_not_exist.txt", "r", encoding="utf-8")


def test_temp_dir_memory_temp_stays_in_ram(isolated_comfy_dirs: dict[str, Path]):
    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True)
    install_vfs_guard(start_sentinel=False)

    tmp_file = isolated_comfy_dirs["temp"] / "ram_only.bin"
    with open(tmp_file, "wb") as fh:
        fh.write(b"EPHEMERAL_SECRET_99")

    assert not tmp_file.exists()
    assert encrypted_store.is_in_memory(tmp_file)
    with open(tmp_file, "rb") as fh:
        assert fh.read() == b"EPHEMERAL_SECRET_99"


@pytest.mark.parametrize("move_fn_name", ["replace", "rename"])
def test_os_remove_unlink_and_cross_boundary_moves(
    isolated_comfy_dirs: dict[str, Path],
    tmp_path: Path,
    move_fn_name: str,
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True)
    install_vfs_guard(start_sentinel=False)

    move_fn = getattr(os, move_fn_name)
    out_dir = isolated_comfy_dirs["output"]
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cross-boundary move IN: plaintext outside -> output/ becomes SCFS ciphertext
    plain_src = outside_dir / f"src_{move_fn_name}.txt"
    plain_src.write_bytes(b"CROSS_BOUNDARY_IN_SECRET")
    ctrl_dst = out_dir / f"dst_{move_fn_name}.txt"

    move_fn(plain_src, ctrl_dst)
    assert not plain_src.exists()
    disk_bytes = _raw_disk_read(ctrl_dst)
    assert disk_bytes.startswith(SCFS_MAGIC)
    assert b"CROSS_BOUNDARY_IN_SECRET" not in disk_bytes
    assert ctrl_dst.read_bytes() == b"CROSS_BOUNDARY_IN_SECRET"

    # 2. Cross-boundary move OUT: encrypted controlled -> outside becomes clean plaintext
    plain_out = outside_dir / f"moved_out_{move_fn_name}.txt"
    move_fn(ctrl_dst, plain_out)
    assert not ctrl_dst.exists()
    assert _raw_disk_read(plain_out) == b"CROSS_BOUNDARY_IN_SECRET"

    # 3. Move from RAM temp/ -> outside plaintext
    ram_src = isolated_comfy_dirs["temp"] / f"ram_{move_fn_name}.txt"
    ram_src.write_bytes(b"RAM_TO_PLAIN_OUT")
    assert not ram_src.exists()
    ram_dst = outside_dir / f"from_ram_{move_fn_name}.txt"
    move_fn(ram_src, ram_dst)
    assert _raw_disk_read(ram_dst) == b"RAM_TO_PLAIN_OUT"

    # 4. os.remove & os.unlink on controlled files
    f_rem = out_dir / f"rem_{move_fn_name}.txt"
    f_unl = out_dir / f"unl_{move_fn_name}.txt"
    f_rem.write_bytes(b"a")
    f_unl.write_bytes(b"b")
    os.remove(f_rem)
    os.unlink(f_unl)
    assert not f_rem.exists()
    assert not f_unl.exists()


def test_pil_image_open_save_cold_start_and_bytesio(isolated_comfy_dirs: dict[str, Path], monkeypatch: pytest.MonkeyPatch):
    safe_comfyui.configure(enabled=True, io_mode="encrypted", strip_metadata=False)
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]
    img = Image.new("RGB", (12, 12), color=(42, 128, 210))

    # Simulate Pillow cold start where Image.EXTENSION may not yet be populated
    monkeypatch.setattr(Image, "EXTENSION", {})
    png_path = out_dir / "cold_inferred.png"
    img.save(png_path)
    raw_png = _raw_disk_read(png_path)
    assert raw_png.startswith(SCFS_MAGIC)
    assert not raw_png.startswith(b"\x89PNG")

    loaded = Image.open(png_path)
    assert loaded.size == (12, 12)
    assert loaded.getpixel((0, 0)) == (42, 128, 210)

    # Explicit format JPEG
    jpg_path = out_dir / "explicit.jpg"
    img.save(jpg_path, format="JPEG")
    assert _raw_disk_read(jpg_path).startswith(SCFS_MAGIC)
    loaded_jpg = Image.open(jpg_path)
    assert loaded_jpg.size == (12, 12)

    # BytesIO passthrough must continue to produce raw image bytes without SCFS
    mem_buf = io.BytesIO()
    img.save(mem_buf, format="PNG")
    assert mem_buf.getvalue().startswith(b"\x89PNG")
    assert Image.open(io.BytesIO(mem_buf.getvalue())).size == (12, 12)


def test_aiohttp_fileresponse_serves_encrypted_and_memory_only_files(isolated_comfy_dirs: dict[str, Path]):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]
    disk_file = out_dir / "payload.txt"
    disk_payload = b"0123456789ABCDEF_ENCRYPTED_PAYLOAD"
    disk_file.write_bytes(disk_payload)
    assert _raw_disk_read(disk_file).startswith(SCFS_MAGIC)

    mem_file = out_dir / "mem_payload.txt"
    mem_payload = b"MEMORY_ONLY_SERVED_VIA_FILERESPONSE"

    # Write memory_only via policy rule for a synthetic plugin
    vfs_guard.set_policy(PolicyRule(action="memory_only", plugin="mem_route_plugin"))
    _exec_as_custom_node(
        "mem_route_plugin",
        "writer.py",
        "target_path.write_bytes(payload)",
        {"target_path": mem_file, "payload": mem_payload},
    )
    assert not mem_file.exists()

    async def _run_http_checks() -> None:
        app = web.Application()

        async def handle_disk(_request: web.Request) -> web.StreamResponse:
            return web.FileResponse(disk_file)

        async def handle_mem(_request: web.Request) -> web.StreamResponse:
            return web.FileResponse(mem_file)

        async def handle_missing(_request: web.Request) -> web.StreamResponse:
            return web.FileResponse(out_dir / "no_such_file.bin")

        app.router.add_get("/disk", handle_disk)
        app.router.add_get("/mem", handle_mem)
        app.router.add_get("/missing", handle_missing)

        async with TestClient(TestServer(app)) as client:
            # 1. Full GET on encrypted disk file
            r_full = await client.get("/disk")
            assert r_full.status == 200
            assert await r_full.read() == disk_payload
            assert r_full.headers.get("Accept-Ranges") == "bytes"

            # 2. Range GET
            r_range = await client.get("/disk", headers={"Range": "bytes=2-5"})
            assert r_range.status == 206
            assert await r_range.read() == disk_payload[2:6]
            assert r_range.headers.get("Content-Range") == f"bytes 2-5/{len(disk_payload)}"

            # 3. Suffix Range GET
            r_suffix = await client.get("/disk", headers={"Range": "bytes=-4"})
            assert r_suffix.status == 206
            assert await r_suffix.read() == disk_payload[-4:]

            # 4. Invalid Range -> 416
            r_bad = await client.get("/disk", headers={"Range": "bytes=9999-10050"})
            assert r_bad.status == 416

            # 5. HEAD -> 200 with empty body
            r_head = await client.head("/disk")
            assert r_head.status == 200
            assert await r_head.read() == b""
            assert int(r_head.headers.get("Content-Length", "0")) == len(disk_payload)

            # 6. Missing file -> 404 (not 500)
            r_miss = await client.get("/missing")
            assert r_miss.status == 404

            # 7. Memory-only file -> 200 plaintext
            r_mem = await client.get("/mem")
            assert r_mem.status == 200
            assert await r_mem.read() == mem_payload

    asyncio.run(_run_http_checks())


# ---------------------------------------------------------------------------
# 3. No double-encryption & core compatibility
# ---------------------------------------------------------------------------


def test_no_double_encryption_and_core_tls_log_compatibility(isolated_comfy_dirs: dict[str, Path]):
    safe_comfyui.configure(enabled=True, io_mode="encrypted", encrypted_disk_log=True)
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]
    es_file = out_dir / "from_encrypted_store.bin"
    plaintext = b"CORE_ENCRYPTED_STORE_PAYLOAD"
    encrypted_store.write_bytes(es_file, plaintext)

    raw_disk = _raw_disk_read(es_file)
    assert raw_disk.startswith(SCFS_MAGIC)
    # Decrypting once must immediately recover plaintext (no nested SCFS envelope!)
    once_decrypted = encrypted_store.decrypt_bytes(raw_disk)
    assert once_decrypted == plaintext
    assert not is_scfs_data(once_decrypted)

    # Reading via hooked open() must also return plaintext
    with open(es_file, "rb") as fh:
        assert fh.read() == plaintext

    # TLS credentials under user/__tls must remain plaintext PEM and load cleanly into ssl.SSLContext
    tls_dir = Path(folder_paths.get_system_user_directory("tls"))
    cert_path, key_path = tls_manager.ensure_tls_credentials(None, None, tls_dir=None, listen_addrs="127.0.0.1")
    assert Path(cert_path).parent.resolve() == tls_dir.resolve()
    cert_raw = _raw_disk_read(cert_path)
    key_raw = _raw_disk_read(key_path)
    assert b"-----BEGIN CERTIFICATE-----" in cert_raw
    assert b"-----BEGIN PRIVATE KEY-----" in key_raw
    assert not cert_raw.startswith(SCFS_MAGIC)
    assert not key_raw.startswith(SCFS_MAGIC)
    ctx = tls_manager.create_hardened_ssl_context(cert_path, key_path)
    assert ctx is not None
    # Sentinel must not encrypt TLS certs
    assert vfs_guard.sentinel.scan_once(force=True) == 0
    assert _raw_disk_read(cert_path).startswith(b"-----BEGIN")

    # EncryptedLogFileHandler must produce valid SCLG frames without SCFS double wrapping
    log_path = isolated_comfy_dirs["base"] / "comfyui_detail.log"
    handler = encrypted_log.EncryptedLogFileHandler(str(log_path))
    try:
        rec = logging.LogRecord(
            name="safe_test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="hello encrypted log",
            args=(),
            exc_info=None,
        )
        handler.emit(rec)
    finally:
        handler.close()

    raw_log = _raw_disk_read(log_path)
    assert raw_log.startswith(encrypted_log.SCLG_MAGIC)
    assert not raw_log.startswith(SCFS_MAGIC)
    assert b"hello encrypted log" in encrypted_log.decrypt_log_bytes(raw_log)


# ---------------------------------------------------------------------------
# 4. 4-way PolicyTable via call stack inspection
# ---------------------------------------------------------------------------


def test_four_policies_via_call_stack_plugin_file_and_class(
    isolated_comfy_dirs: dict[str, Path],
    tmp_path: Path,
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]
    outside_dir = tmp_path / "non_controlled_dir"
    outside_dir.mkdir(parents=True, exist_ok=True)

    # Configure rules matching plugin, file_pattern, and class_name + precedence
    vfs_guard.set_policy(PolicyRule(action="encrypt", plugin="plugin_enc"))
    vfs_guard.set_policy(PolicyRule(action="memory_only", file_pattern="mem_node.py"))
    vfs_guard.set_policy(PolicyRule(action="deny", plugin="plugin_mixed"))
    vfs_guard.set_policy(PolicyRule(action="allow", plugin="plugin_mixed", class_name="AllowedExporter", priority=10))

    # 1. encrypt via plugin
    p_enc = out_dir / "pol_enc.txt"
    _exec_as_custom_node(
        "plugin_enc",
        "node.py",
        "with open(p, 'w', encoding='utf-8') as f:\n    f.write('ENC_SECRET')",
        {"p": p_enc},
    )
    assert _raw_disk_read(p_enc).startswith(SCFS_MAGIC)
    assert p_enc.read_bytes() == b"ENC_SECRET"

    # 2. memory_only via file_pattern (both controlled & non-controlled -> zero disk file!)
    p_mem_ctrl = out_dir / "pol_mem_ctrl.txt"
    p_mem_non = outside_dir / "pol_mem_non.txt"
    _exec_as_custom_node(
        "plugin_any",
        "mem_node.py",
        (
            "with open(p1, 'wb') as f1:\n"
            "    f1.write(b'MEM_CTRL_DATA')\n"
            "with open(p2, 'wb') as f2:\n"
            "    f2.write(b'MEM_NON_DATA')\n"
            "read_back = (open(p1, 'rb').read(), open(p2, 'rb').read())\n"
        ),
        {"p1": p_mem_ctrl, "p2": p_mem_non},
    )
    assert not p_mem_ctrl.exists()
    assert not p_mem_non.exists()
    # Controlled memory_only is stored in encrypted_store RAM so core /view & open see it
    assert encrypted_store.is_in_memory(p_mem_ctrl)
    assert encrypted_store.read_bytes(p_mem_ctrl) == b"MEM_CTRL_DATA"
    assert p_mem_ctrl.read_bytes() == b"MEM_CTRL_DATA"

    # 3. deny via plugin (default class in plugin_mixed)
    p_deny = out_dir / "pol_deny.txt"
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "plugin_mixed",
            "blocked.py",
            "open(p, 'w', encoding='utf-8')",
            {"p": p_deny},
        )
    assert not p_deny.exists()

    # 4. allow via higher-priority class_name inside plugin_mixed
    p_allow = out_dir / "pol_allow.txt"
    _exec_as_custom_node(
        "plugin_mixed",
        "exporter.py",
        (
            "class AllowedExporter:\n"
            "    def export(self, path):\n"
            "        with open(path, 'w', encoding='utf-8') as f:\n"
            "            f.write('PLAINTEXT_ALLOWED')\n"
            "AllowedExporter().export(p)\n"
        ),
        {"p": p_allow},
    )
    assert _raw_disk_read(p_allow) == b"PLAINTEXT_ALLOWED"
    # Sentinel must skip allow-exempted plaintext paths
    assert vfs_guard.sentinel.scan_once(force=True) == 0
    assert _raw_disk_read(p_allow) == b"PLAINTEXT_ALLOWED"


# ---------------------------------------------------------------------------
# 5. sys.addaudithook anti-escape & subprocess.Popen /dev/shm
# ---------------------------------------------------------------------------


def test_audit_hook_blocks_escape_attempts_and_logs_non_controlled_writes(
    isolated_comfy_dirs: dict[str, Path],
    tmp_path: Path,
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]
    outside_dir = tmp_path / "outside_audit"
    outside_dir.mkdir(parents=True, exist_ok=True)

    # 1. io.FileIO direct write to controlled dir -> blocked
    bypass_fileio = out_dir / "bypass_fileio.txt"
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "rogue_plugin",
            "escape.py",
            "import io\nio.FileIO(p, 'w')",
            {"p": str(bypass_fileio)},
        )
    assert not bypass_fileio.exists()
    assert any(
        r.event == "open" and r.action_taken == "blocked_bypass_write" and r.caller.plugin_name == "rogue_plugin"
        for r in vfs_guard.get_audit_records()
    )

    # 2. os.open write flag to controlled dir -> blocked
    bypass_os_open = out_dir / "bypass_os_open.txt"
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "rogue_plugin",
            "escape.py",
            "import os\nos.open(p, os.O_WRONLY | os.O_CREAT)",
            {"p": str(bypass_os_open)},
        )
    assert not bypass_os_open.exists()

    # 3. shutil.copyfile when open proxy is bypassed -> blocked by audit hook
    plain_src = outside_dir / "plain_src.txt"
    plain_src.write_bytes(b"COPYFILE_SECRET")
    copy_dst = out_dir / "copy_dst.txt"
    saved_wrapped_open = builtins.open
    try:
        builtins.open = vfs_guard._orig_builtins_open
        with pytest.raises(PermissionError):
            _exec_as_custom_node(
                "rogue_plugin",
                "escape.py",
                "import shutil\nshutil.copyfile(src, dst)",
                {"src": str(plain_src), "dst": str(copy_dst)},
            )
    finally:
        builtins.open = saved_wrapped_open
    assert not copy_dst.exists()

    # When open proxy IS active, shutil.copyfile encrypts via SCFSFileProxy
    _exec_as_custom_node(
        "rogue_plugin",
        "normal_copy.py",
        "import shutil\nshutil.copyfile(src, dst)",
        {"src": str(plain_src), "dst": str(copy_dst)},
    )
    assert _raw_disk_read(copy_dst).startswith(SCFS_MAGIC)
    assert copy_dst.read_bytes() == b"COPYFILE_SECRET"

    # 4. subprocess.Popen targeting output/ or cwd=output_dir -> blocked
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "rogue_plugin",
            "escape.py",
            "import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', 'pass', out_target])",
            {"out_target": str(out_dir / "sub.txt")},
        )
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "rogue_plugin",
            "escape.py",
            "import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', 'pass'], cwd=cwd_target)",
            {"cwd_target": str(out_dir)},
        )
    assert any(
        r.event == "subprocess.Popen" and r.action_taken in ("blocked_controlled_subprocess", "blocked_controlled_cwd")
        for r in vfs_guard.get_audit_records()
    )

    # 5. Hardened media plugin read-only ffmpeg -i <input> to /dev/shm or '-' is NOT blocked
    vfs_guard.clear_audit_records()
    in_video = isolated_comfy_dirs["input"] / "clip.mp4"
    in_video.write_bytes(b"FAKE_VIDEO")
    # Even if ffmpeg binary is absent in test environment, sys.audit fires BEFORE CreateProcess/exec,
    # so PermissionError would be raised if audit blocked it; FileNotFoundError proves audit permitted it.
    ffmpeg_ns: dict[str, Any] = {}
    try:
        ffmpeg_ns = _exec_as_custom_node(
            "ComfyUI-VideoHelperSuite",
            "nodes.py",
            "import subprocess\nproc = subprocess.Popen(['ffmpeg', '-i', inp, '-f', 'null', '-'])",
            {"inp": str(in_video)},
        )
    except FileNotFoundError:
        pass
    finally:
        proc = ffmpeg_ns.get("proc")
        if proc is not None:
            try:
                proc.kill()
            except OSError:
                pass
            proc.wait()
    assert any(
        r.event == "subprocess.Popen" and r.action_taken == "allowed_hardened_media_readonly"
        for r in vfs_guard.get_audit_records()
    )

    # 6. Non-controlled path write produces AuditRecord & obeys explicit policy constraint
    vfs_guard.clear_audit_records()
    non_ctrl_file = outside_dir / "custom_write.txt"
    _exec_as_custom_node(
        "third_party_node",
        "cache.py",
        "with open(p, 'w', encoding='utf-8') as f:\n    f.write('cache_val')",
        {"p": str(non_ctrl_file)},
    )
    assert any(
        r.event == "open"
        and r.controlled is False
        and r.action_taken == "audited_write"
        and r.caller.plugin_name == "third_party_node"
        for r in vfs_guard.get_audit_records()
    )

    # Explicit deny on non-controlled path blocks write
    vfs_guard.set_policy(PolicyRule(action="deny", plugin="third_party_node", path_pattern="outside_audit"))
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "third_party_node",
            "cache.py",
            "open(p, 'w', encoding='utf-8')",
            {"p": str(outside_dir / "blocked_outside.txt")},
        )


def test_subprocess_popen_dev_shm_env_injection_and_fallback(
    isolated_comfy_dirs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    probe_code = "import json, os; print(json.dumps({'TMPDIR': os.environ.get('TMPDIR'), 'TEMP': os.environ.get('TEMP')}))"

    # 1. Supported /dev/shm environment -> injects TMPDIR=/dev/shm and TEMP=/dev/shm
    monkeypatch.setattr("safe_comfyui.vfs_guard._get_shm_dir", lambda: "/dev/shm")
    p1 = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert p1.returncode == 0, p1.stderr
    env1 = json.loads(p1.stdout.strip())
    assert env1["TMPDIR"] == "/dev/shm"
    assert env1["TEMP"] == "/dev/shm"

    # 2. Unsupported environment (None) -> safely falls back without error
    monkeypatch.setattr("safe_comfyui.vfs_guard._get_shm_dir", lambda: None)
    custom_env = dict(os.environ)
    custom_env.pop("TMPDIR", None)
    custom_env["SAFE_VFS_PROBE"] = "ok"
    p2 = subprocess.run(
        [sys.executable, "-c", probe_code],
        env=custom_env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert p2.returncode == 0, p2.stderr
    env2 = json.loads(p2.stdout.strip())
    assert env2["TMPDIR"] is None


# ---------------------------------------------------------------------------
# 6. Native extensions & DirectorySentinel
# ---------------------------------------------------------------------------


def test_native_cv2_real_encryption_and_policies(isolated_comfy_dirs: dict[str, Path]):
    cv2 = pytest.importorskip("cv2")

    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]

    # Missing controlled file returns None (OpenCV contract)
    assert cv2.imread(str(out_dir / "missing_cv2.png")) is None

    # imwrite -> SCFS on disk, imread -> exact decoded array
    img_arr = np.full((8, 8, 3), 77, dtype=np.uint8)
    cv_path = out_dir / "cv2_test.png"
    assert cv2.imwrite(str(cv_path), img_arr) is True
    raw_disk = _raw_disk_read(cv_path)
    assert raw_disk.startswith(SCFS_MAGIC)
    assert not raw_disk.startswith(b"\x89PNG")

    decoded = cv2.imread(str(cv_path))
    assert decoded is not None
    assert decoded.shape == (8, 8, 3)
    assert np.array_equal(decoded, img_arr)

    # Policy deny & memory_only on cv2
    vfs_guard.set_policy(PolicyRule(action="deny", plugin="cv2_denied"))
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "cv2_denied",
            "node.py",
            "cv2.imwrite(p, arr)",
            {"cv2": cv2, "p": str(out_dir / "denied_cv2.png"), "arr": img_arr},
        )

    vfs_guard.set_policy(PolicyRule(action="memory_only", plugin="cv2_mem"))
    mem_cv_path = out_dir / "mem_cv2.png"
    _exec_as_custom_node(
        "cv2_mem",
        "node.py",
        "assert cv2.imwrite(p, arr) is True",
        {"cv2": cv2, "p": str(mem_cv_path), "arr": img_arr},
    )
    assert not mem_cv_path.exists()
    decoded_mem = cv2.imread(str(mem_cv_path))
    assert decoded_mem is not None
    assert np.array_equal(decoded_mem, img_arr)


def test_native_fake_imageio_torchaudio_and_absent_noop(isolated_comfy_dirs: dict[str, Path]):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]

    # When absent, refresh_native_hooks reports False without error or extra deps
    saved_imageio = sys.modules.pop("imageio", None)
    saved_imageio_v2 = sys.modules.pop("imageio.v2", None)
    saved_torchaudio = sys.modules.pop("torchaudio", None)
    try:
        status_absent = refresh_native_hooks()
        assert status_absent["imageio"] is False
        assert status_absent["torchaudio"] is False

        # Fake imageio + refresh_native_hooks()
        fake_imageio = types.ModuleType("imageio")

        def _fake_imwrite(uri, image, format=None):
            data = b"FAKE_IMAGEIO_PNG:" + bytes(image)
            if hasattr(uri, "write"):
                uri.write(data)
            else:
                Path(uri).write_bytes(data)

        def _fake_imread(uri, format=None):
            raw = uri.read() if hasattr(uri, "read") else Path(uri).read_bytes()
            return raw.removeprefix(b"FAKE_IMAGEIO_PNG:")

        fake_imageio.imwrite = _fake_imwrite
        fake_imageio.imread = _fake_imread
        sys.modules["imageio"] = fake_imageio

        # Fake torchaudio.save + refresh_native_hooks()
        fake_ta = types.ModuleType("torchaudio")

        def _fake_ta_save(uri, src, sample_rate, format=None):
            payload = f"WAV:{sample_rate}:{len(src)}".encode("ascii")
            if hasattr(uri, "write"):
                uri.write(payload)
            else:
                Path(uri).write_bytes(payload)

        fake_ta.save = _fake_ta_save
        sys.modules["torchaudio"] = fake_ta

        status = refresh_native_hooks()
        assert status["imageio"] is True
        assert status["torchaudio"] is True

        img_out = out_dir / "fake_iio.png"
        fake_imageio.imwrite(img_out, b"PIXELS_123")
        assert _raw_disk_read(img_out).startswith(SCFS_MAGIC)
        assert fake_imageio.imread(img_out) == b"PIXELS_123"

        aud_out = out_dir / "fake_ta.wav"
        fake_ta.save(aud_out, [0.1, 0.2, 0.3], 16000)
        raw_aud = _raw_disk_read(aud_out)
        assert raw_aud.startswith(SCFS_MAGIC)
        assert encrypted_store.decrypt_bytes(raw_aud) == b"WAV:16000:3"

        # Deny policy on fake torchaudio
        vfs_guard.set_policy(PolicyRule(action="deny", plugin="audio_deny"))
        with pytest.raises(PermissionError):
            _exec_as_custom_node(
                "audio_deny",
                "node.py",
                "ta.save(p, [1], 8000)",
                {"ta": fake_ta, "p": out_dir / "denied_audio.wav"},
            )
    finally:
        uninstall_vfs_guard()
        sys.modules.pop("imageio", None)
        sys.modules.pop("imageio.v2", None)
        sys.modules.pop("torchaudio", None)
        if saved_imageio is not None:
            sys.modules["imageio"] = saved_imageio
        if saved_imageio_v2 is not None:
            sys.modules["imageio.v2"] = saved_imageio_v2
        if saved_torchaudio is not None:
            sys.modules["torchaudio"] = saved_torchaudio


def test_native_post_import_hook_auto_wraps_imageio(isolated_comfy_dirs: dict[str, Path]):
    saved_imageio = sys.modules.pop("imageio", None)

    class _FakeImageioFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname == "imageio":
                return importlib.util.spec_from_loader(fullname, self)
            return None

        def create_module(self, spec):
            mod = types.ModuleType("imageio")

            def _imwrite(uri, image, format=None):
                uri.write(b"AUTO_WRAPPED:" + bytes(image))

            def _imread(uri, format=None):
                return uri.read().removeprefix(b"AUTO_WRAPPED:")

            mod.imwrite = _imwrite
            mod.imread = _imread
            return mod

        def exec_module(self, module):
            pass

    finder = _FakeImageioFinder()
    sys.meta_path.insert(0, finder)
    try:
        safe_comfyui.configure(enabled=True, io_mode="encrypted")
        install_vfs_guard(start_sentinel=False)

        import imageio  # type: ignore[import-not-found]

        assert getattr(imageio.imwrite, "_safe_vfs_wrapped", False) is True
        target = isolated_comfy_dirs["output"] / "post_import.png"
        imageio.imwrite(target, b"POST_IMPORT_OK")
        assert _raw_disk_read(target).startswith(SCFS_MAGIC)
        assert imageio.imread(target) == b"POST_IMPORT_OK"
    finally:
        reset_vfs_guard()
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
        sys.modules.pop("imageio", None)
        if saved_imageio is not None:
            sys.modules["imageio"] = saved_imageio


def test_directory_sentinel_encrypts_plaintext_with_custom_key_and_skips_protected(
    isolated_comfy_dirs: dict[str, Path],
):
    custom_key = "custom-sentinel-secret-2026"
    safe_comfyui.configure(
        enabled=True,
        io_mode="encrypted",
        memory_temp=False,
        store_passphrase=custom_key,
    )
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]
    tmp_dir = isolated_comfy_dirs["temp"]
    usr_dir = isolated_comfy_dirs["user"]

    plain_out = out_dir / "nested" / "dropped_plain.txt"
    plain_tmp = tmp_dir / "dropped_temp.bin"
    staging_tmp = out_dir / "staging_part.scfs.tmp"
    active_file = out_dir / "active_handle.txt"
    allowed_file = out_dir / "allowed_plain.txt"
    user_file = usr_dir / "user_plain_not_sentinel.txt"

    _raw_disk_write(plain_out, b"DROPPED_OUTPUT_PLAINTEXT")
    _raw_disk_write(plain_tmp, b"DROPPED_TEMP_PLAINTEXT")
    _raw_disk_write(staging_tmp, b"STAGING_DO_NOT_TOUCH")
    _raw_disk_write(active_file, b"ACTIVE_HANDLE_DO_NOT_TOUCH")
    _raw_disk_write(allowed_file, b"ALLOW_POLICY_DO_NOT_TOUCH")
    _raw_disk_write(user_file, b"USER_DIR_SKIPPED_BY_SENTINEL")

    vfs_guard.register_allowed_plaintext(allowed_file)
    vfs_guard.register_internal_staging(staging_tmp)
    norm_active = os.path.normcase(os.path.abspath(active_file))
    vfs_guard._acquire_active_write(norm_active)
    try:
        encrypted_count = vfs_guard.sentinel.scan_once(force=True)
    finally:
        vfs_guard._release_active_write(norm_active)
        vfs_guard.unregister_internal_staging(staging_tmp)

    assert encrypted_count == 2

    # output/ and temp/ dropped files are now SCFS encrypted with custom key
    raw_out = _raw_disk_read(plain_out)
    raw_tmp = _raw_disk_read(plain_tmp)
    assert raw_out.startswith(SCFS_MAGIC)
    assert raw_tmp.startswith(SCFS_MAGIC)
    assert encrypted_store.decrypt_bytes(raw_out) == b"DROPPED_OUTPUT_PLAINTEXT"
    assert encrypted_store.decrypt_bytes(raw_tmp) == b"DROPPED_TEMP_PLAINTEXT"
    encrypted_store.set_passphrase("wrong-passphrase")
    try:
        with pytest.raises(ValueError):
            encrypted_store.decrypt_bytes(raw_out)
    finally:
        encrypted_store.set_passphrase(custom_key)

    # Skipped files remain untouched
    assert _raw_disk_read(staging_tmp) == b"STAGING_DO_NOT_TOUCH"
    assert _raw_disk_read(active_file) == b"ACTIVE_HANDLE_DO_NOT_TOUCH"
    assert _raw_disk_read(allowed_file) == b"ALLOW_POLICY_DO_NOT_TOUCH"
    assert _raw_disk_read(user_file) == b"USER_DIR_SKIPPED_BY_SENTINEL"

    # Background daemon encrypts automatically within settle window
    daemon_file = out_dir / "daemon_dropped.txt"
    _raw_disk_write(daemon_file, b"BACKGROUND_SENTINEL_DATA")
    sentinel = DirectorySentinel(lambda: [out_dir], poll_interval=0.05, settle_seconds=0.05)
    sentinel.start()
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if is_scfs_file(daemon_file):
                break
            time.sleep(0.05)
        assert is_scfs_file(daemon_file)
        assert encrypted_store.decrypt_bytes(_raw_disk_read(daemon_file)) == b"BACKGROUND_SENTINEL_DATA"
    finally:
        sentinel.stop()


# ---------------------------------------------------------------------------
# 7. Docs & version checks
# ---------------------------------------------------------------------------


def test_version_100_and_readme_risk_boundaries():
    assert safe_comfyui.__version__ == "1.1.0"

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "1.1.0" in readme
    assert "安全风险边界" in readme
    # 1. C/C++/Rust native extensions & external subprocess bypass
    assert "C/C++/Rust" in readme
    assert "ffmpeg" in readme
    # 2. DirectorySentinel plaintext time window
    assert "目录哨兵" in readme
    assert "时间窗口" in readme
    # 3. OS-level memory dump / Swap / kernel monitoring
    assert "内存转储" in readme
    assert "Swap" in readme
    assert "内核" in readme


# ---------------------------------------------------------------------------
# 8. Gate 2 regression suite (9 hardening edge cases)
# ---------------------------------------------------------------------------


def test_gate2_trusted_core_under_custom_node_deny_and_memory_only(
    isolated_comfy_dirs: dict[str, Path],
):
    import torch
    from safe_comfyui import senc_weights

    safe_comfyui.configure(enabled=True, io_mode="encrypted", encrypted_disk_log=True)
    install_vfs_guard(start_sentinel=False)

    vfs_guard.set_policy(PolicyRule(action="deny", plugin="core_caller_deny"))
    vfs_guard.set_policy(PolicyRule(action="memory_only", plugin="core_caller_mem"))

    log_path = isolated_comfy_dirs["base"] / "core_under_deny.log"
    senc_path = isolated_comfy_dirs["checkpoints"] / "core_under_mem.senc"

    def _run_core_ops(log_p: Path, senc_p: Path) -> None:
        handler = encrypted_log.EncryptedLogFileHandler(str(log_p))
        try:
            handler.emit(
                logging.LogRecord(
                    name="core_test",
                    level=logging.INFO,
                    pathname=__file__,
                    lineno=1,
                    msg="trusted core log ok",
                    args=(),
                    exc_info=None,
                )
            )
        finally:
            handler.close()

        senc_weights.encrypt_state_dict(
            {"w": torch.ones(2, 2)},
            senc_p,
            passphrase="core-passphrase-123",
            kdf_n_log2=10,
        )

    # Under deny policy on custom_nodes caller, trusted core modules still succeed on disk
    _exec_as_custom_node(
        "core_caller_deny",
        "node.py",
        "run_ops(log_p, senc_p)",
        {"run_ops": _run_core_ops, "log_p": log_path, "senc_p": senc_path},
    )
    raw_log = _raw_disk_read(log_path)
    assert raw_log.startswith(encrypted_log.SCLG_MAGIC)
    assert not raw_log.startswith(SCFS_MAGIC)
    assert b"trusted core log ok" in encrypted_log.decrypt_log_bytes(raw_log)
    assert senc_path.is_file()
    assert _raw_disk_read(senc_path).startswith(b"SENC")

    # Under memory_only policy on custom_nodes caller, senc_weights still writes real SENC to disk
    mem_log_path = isolated_comfy_dirs["base"] / "core_under_mem.log"
    senc_mem_path = isolated_comfy_dirs["checkpoints"] / "core_under_mem2.senc"
    _exec_as_custom_node(
        "core_caller_mem",
        "node.py",
        "run_ops(log_p, senc_p)",
        {"run_ops": _run_core_ops, "log_p": mem_log_path, "senc_p": senc_mem_path},
    )
    raw_mem_log = _raw_disk_read(mem_log_path)
    assert raw_mem_log.startswith(encrypted_log.SCLG_MAGIC)
    assert not raw_mem_log.startswith(SCFS_MAGIC)
    assert b"trusted core log ok" in encrypted_log.decrypt_log_bytes(raw_mem_log)
    assert senc_mem_path.is_file()
    assert _raw_disk_read(senc_mem_path).startswith(b"SENC")


def test_gate2_uninstall_and_reset_prompt_while_sentinel_running(
    isolated_comfy_dirs: dict[str, Path],
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=True)
    assert vfs_guard.sentinel.is_running

    # Trigger an active sentinel cycle and verify uninstall/reset returns well under 5.0s (no deadlock)
    time.sleep(0.05)
    t0 = time.monotonic()
    uninstall_vfs_guard()
    elapsed_uninstall = time.monotonic() - t0
    assert not vfs_guard.sentinel.is_running
    assert elapsed_uninstall < 5.0

    install_vfs_guard(start_sentinel=True)
    assert vfs_guard.sentinel.is_running
    t1 = time.monotonic()
    reset_vfs_guard()
    elapsed_reset = time.monotonic() - t1
    assert not vfs_guard.sentinel.is_running
    assert elapsed_reset < 5.0


def test_gate2_overwrite_memory_only_to_encrypt_pops_stale_mem_blob(
    isolated_comfy_dirs: dict[str, Path],
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    target = isolated_comfy_dirs["output"] / "mem_then_encrypt.txt"
    vfs_guard.set_policy(PolicyRule(action="memory_only", plugin="mem_writer_first"))

    _exec_as_custom_node(
        "mem_writer_first",
        "node.py",
        "p.write_bytes(b'STALE_MEMORY_V1')",
        {"p": target},
    )
    assert not target.exists()
    assert encrypted_store.is_in_memory(target)
    assert encrypted_store.read_bytes(target) == b"STALE_MEMORY_V1"

    # Overwrite the same controlled path using default encrypt path
    target.write_bytes(b"FRESH_DISK_ENCRYPTED_V2")
    assert not encrypted_store.is_in_memory(target)
    assert _raw_disk_read(target).startswith(SCFS_MAGIC)
    assert encrypted_store.read_bytes(target) == b"FRESH_DISK_ENCRYPTED_V2"
    assert target.read_bytes() == b"FRESH_DISK_ENCRYPTED_V2"


def test_gate2_fileresponse_malformed_reversed_range_returns_416(
    isolated_comfy_dirs: dict[str, Path],
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    target = isolated_comfy_dirs["output"] / "range_check.bin"
    target.write_bytes(b"0123456789")

    async def _check() -> None:
        app = web.Application()
        app.router.add_get("/file", lambda _req: web.FileResponse(target))
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/file", headers={"Range": "bytes=5-2"})
            assert resp.status == 416
            assert resp.headers.get("Content-Range") == "bytes */10"

    asyncio.run(_check())


def test_gate2_shutil_copy2_and_winapi_copyfile2_protection(
    isolated_comfy_dirs: dict[str, Path],
    tmp_path: Path,
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]
    outside_dir = tmp_path / "outside_copy2"
    outside_dir.mkdir(parents=True, exist_ok=True)
    src = outside_dir / "source_plain.bin"
    src.write_bytes(b"COPY2_SENSITIVE_PAYLOAD")

    # 1. shutil.copy2 into controlled dir -> encrypted SCFS on disk
    dst_enc = out_dir / "copied_enc.bin"
    shutil.copy2(src, dst_enc)
    raw_enc = _raw_disk_read(dst_enc)
    assert raw_enc.startswith(SCFS_MAGIC)
    assert b"COPY2_SENSITIVE_PAYLOAD" not in raw_enc
    assert dst_enc.read_bytes() == b"COPY2_SENSITIVE_PAYLOAD"

    # 2. shutil.copy2 under memory_only -> zero disk file, readable from RAM
    dst_mem = out_dir / "copied_mem.bin"
    vfs_guard.set_policy(PolicyRule(action="memory_only", plugin="copy2_mem_plugin"))
    _exec_as_custom_node(
        "copy2_mem_plugin",
        "node.py",
        "import shutil\nshutil.copy2(src, dst)",
        {"src": str(src), "dst": str(dst_mem)},
    )
    assert not dst_mem.exists()
    assert encrypted_store.is_in_memory(dst_mem)
    assert dst_mem.read_bytes() == b"COPY2_SENSITIVE_PAYLOAD"

    # 3. shutil.copy2 under deny -> PermissionError
    dst_deny = out_dir / "copied_deny.bin"
    vfs_guard.set_policy(PolicyRule(action="deny", plugin="copy2_deny_plugin"))
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "copy2_deny_plugin",
            "node.py",
            "import shutil\nshutil.copy2(src, dst)",
            {"src": str(src), "dst": str(dst_deny)},
        )
    assert not dst_deny.exists()

    # 4. _winapi.CopyFile2 on Windows -> blocked by audit hook
    if sys.platform == "win32":
        import _winapi

        if hasattr(_winapi, "CopyFile2"):
            dst_win = out_dir / "winapi_copy.bin"
            with pytest.raises(PermissionError):
                _exec_as_custom_node(
                    "rogue_winapi",
                    "escape.py",
                    "_winapi.CopyFile2(src, dst, 0)",
                    {"_winapi": _winapi, "src": str(src), "dst": str(dst_win)},
                )
            assert not dst_win.exists()


def test_gate2_os_system_and_popen_traversal_into_custom_output_dir_blocked(
    isolated_comfy_dirs: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    custom_vault = tmp_path / "vault_root" / "my_custom_vault"
    custom_vault.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(folder_paths, "output_directory", str(custom_vault))
    encrypted_store.register_protected_dir(custom_vault)

    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)
    refresh_controlled_dirs()

    work_dir = tmp_path / "vault_root" / "sandbox_cwd"
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. os.system targeting controlled directory -> blocked
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "rogue_sys",
            "escape.py",
            "import os\nos.system(cmd)",
            {"cmd": f"echo leak > {isolated_comfy_dirs['output'] / 'sys_leak.txt'}"},
        )
    assert not (isolated_comfy_dirs["output"] / "sys_leak.txt").exists()

    # 2. Popen -c relative traversal into custom-named output dir (my_custom_vault) -> blocked
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "rogue_trav",
            "escape.py",
            "import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', \"open('../my_custom_vault/leak.txt','w').write('x')\"], cwd=cwd)",
            {"cwd": str(work_dir)},
        )

    # 3. Popen -c using Path('..', 'output', ...) -> blocked
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "rogue_trav",
            "escape.py",
            "import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', \"from pathlib import Path; Path('..', 'output', 'leak.txt').write_text('x')\"], cwd=cwd)",
            {"cwd": str(work_dir)},
        )

    # 4. Popen shell=True relative traversal into my_custom_vault -> blocked
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "rogue_trav",
            "escape.py",
            "import subprocess\nsubprocess.Popen('echo leak > ../my_custom_vault/shell_leak.txt', shell=True, cwd=cwd)",
            {"cwd": str(work_dir)},
        )


def test_gate2_non_controlled_memory_only_readable_across_callers(
    isolated_comfy_dirs: dict[str, Path],
    tmp_path: Path,
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    outside_file = tmp_path / "non_ctrl_shared" / "ephemeral.bin"
    outside_file.parent.mkdir(parents=True, exist_ok=True)
    vfs_guard.set_policy(PolicyRule(action="memory_only", plugin="writer_mem_only"))

    _exec_as_custom_node(
        "writer_mem_only",
        "node.py",
        "with open(p, 'wb') as f:\n    f.write(b'CROSS_CALLER_MEM_DATA')",
        {"p": outside_file},
    )
    assert not outside_file.exists()

    # Different caller (core / another plugin without memory_only) must still read it cleanly
    with open(outside_file, "rb") as fh:
        assert fh.read() == b"CROSS_CALLER_MEM_DATA"
    assert outside_file.read_bytes() == b"CROSS_CALLER_MEM_DATA"

    other_res = _exec_as_custom_node(
        "reader_other_plugin",
        "reader.py",
        "data = p.read_bytes()",
        {"p": outside_file},
    )
    assert other_res["data"] == b"CROSS_CALLER_MEM_DATA"


def test_gate2_plaintext_starting_with_scfs_magic_is_still_encrypted_and_decrypted(
    isolated_comfy_dirs: dict[str, Path],
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]
    tricky_payload = b"SCFS" + b"Z" * 40  # >= 36 bytes starting with SCFS magic!

    p1 = out_dir / "tricky_open.bin"
    with open(p1, "wb") as fh:
        fh.write(tricky_payload)

    raw1 = _raw_disk_read(p1)
    assert raw1.startswith(SCFS_MAGIC)
    assert len(raw1) > len(tricky_payload)
    assert raw1 != tricky_payload
    assert encrypted_store.decrypt_bytes(raw1) == tricky_payload
    with open(p1, "rb") as fh:
        assert fh.read() == tricky_payload
    assert p1.read_bytes() == tricky_payload

    p2 = out_dir / "tricky_path.bin"
    p2.write_bytes(tricky_payload)
    raw2 = _raw_disk_read(p2)
    assert len(raw2) > len(tricky_payload)
    assert p2.read_bytes() == tricky_payload
    assert encrypted_store.read_bytes(p2) == tricky_payload


def test_gate2_shutil_copytree_and_move_encryption_memory_and_deny(
    isolated_comfy_dirs: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    import errno

    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True)
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]
    tmp_dir = isolated_comfy_dirs["temp"]

    src_tree = tmp_path / "src_tree"
    (src_tree / "sub").mkdir(parents=True, exist_ok=True)
    (src_tree / "a.txt").write_bytes(b"TREE_SECRET_A")
    (src_tree / "sub" / "b.bin").write_bytes(b"TREE_SECRET_B")

    # 1. shutil.copytree with default copy_function & dirs_exist_ok=True -> SCFS on disk
    dst_tree = out_dir / "copied_tree"
    shutil.copytree(src_tree, dst_tree)
    assert _raw_disk_read(dst_tree / "a.txt").startswith(SCFS_MAGIC)
    assert _raw_disk_read(dst_tree / "sub" / "b.bin").startswith(SCFS_MAGIC)
    assert b"TREE_SECRET_A" not in _raw_disk_read(dst_tree / "a.txt")
    assert (dst_tree / "a.txt").read_bytes() == b"TREE_SECRET_A"
    assert (dst_tree / "sub" / "b.bin").read_bytes() == b"TREE_SECRET_B"

    (src_tree / "c.txt").write_bytes(b"TREE_SECRET_C")
    shutil.copytree(src_tree, dst_tree, dirs_exist_ok=True)
    assert _raw_disk_read(dst_tree / "c.txt").startswith(SCFS_MAGIC)
    assert (dst_tree / "c.txt").read_bytes() == b"TREE_SECRET_C"

    # 2. shutil.copytree into memory_temp / memory_only -> files stay in RAM only
    mem_tree = tmp_dir / "mem_tree"
    shutil.copytree(src_tree, mem_tree)
    assert not (mem_tree / "a.txt").exists()
    assert not (mem_tree / "sub" / "b.bin").exists()
    assert encrypted_store.is_in_memory(mem_tree / "a.txt")
    assert (mem_tree / "a.txt").read_bytes() == b"TREE_SECRET_A"
    assert (mem_tree / "sub" / "b.bin").read_bytes() == b"TREE_SECRET_B"

    vfs_guard.set_policy(PolicyRule(action="memory_only", plugin="tree_mem_plugin"))
    pol_mem_tree = out_dir / "pol_mem_tree"
    _exec_as_custom_node(
        "tree_mem_plugin",
        "node.py",
        "import shutil\nshutil.copytree(src, dst, dirs_exist_ok=True)",
        {"src": str(src_tree), "dst": str(pol_mem_tree)},
    )
    assert not (pol_mem_tree / "a.txt").exists()
    assert encrypted_store.is_in_memory(pol_mem_tree / "a.txt")
    assert (pol_mem_tree / "a.txt").read_bytes() == b"TREE_SECRET_A"

    # 3. shutil.copytree under deny -> PermissionError
    vfs_guard.set_policy(PolicyRule(action="deny", plugin="tree_deny_plugin"))
    deny_tree = out_dir / "deny_tree"
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "tree_deny_plugin",
            "node.py",
            "import shutil\nshutil.copytree(src, dst)",
            {"src": str(src_tree), "dst": str(deny_tree)},
        )
    assert not (deny_tree / "a.txt").exists()

    # 4. shutil.move (normal + simulated cross-volume EXDEV copy_function fallback)
    mv_src1 = tmp_path / "mv_normal.bin"
    mv_src1.write_bytes(b"MOVE_NORMAL_SECRET")
    mv_dst1 = out_dir / "moved_normal.bin"
    shutil.move(str(mv_src1), str(mv_dst1))
    assert not mv_src1.exists()
    assert _raw_disk_read(mv_dst1).startswith(SCFS_MAGIC)
    assert mv_dst1.read_bytes() == b"MOVE_NORMAL_SECRET"

    # Cross-volume EXDEV fallback -> triggers shutil.move's copy_function path
    orig_os_rename = os.rename

    def _exdev_rename(src, dst, *args, **kwargs):
        if "exdev_" in os.path.basename(os.fspath(src)):
            raise OSError(errno.EXDEV, "Simulated cross-device link")
        return orig_os_rename(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "rename", _exdev_rename)

    mv_exdev_src = tmp_path / "exdev_out.bin"
    mv_exdev_src.write_bytes(b"MOVE_EXDEV_ENCRYPT_SECRET")
    mv_exdev_dst = out_dir / "moved_exdev.bin"
    shutil.move(str(mv_exdev_src), str(mv_exdev_dst))
    assert not mv_exdev_src.exists()
    raw_exdev = _raw_disk_read(mv_exdev_dst)
    assert raw_exdev.startswith(SCFS_MAGIC)
    assert b"MOVE_EXDEV_ENCRYPT_SECRET" not in raw_exdev
    assert mv_exdev_dst.read_bytes() == b"MOVE_EXDEV_ENCRYPT_SECRET"

    mv_mem_src = tmp_path / "exdev_mem.bin"
    mv_mem_src.write_bytes(b"MOVE_EXDEV_MEMORY_SECRET")
    mv_mem_dst = tmp_dir / "moved_exdev_mem.bin"
    shutil.move(str(mv_mem_src), str(mv_mem_dst))
    assert not mv_mem_src.exists()
    assert not mv_mem_dst.exists()
    assert encrypted_store.is_in_memory(mv_mem_dst)
    assert mv_mem_dst.read_bytes() == b"MOVE_EXDEV_MEMORY_SECRET"

    # 5. shutil.move under deny -> PermissionError & source stays intact
    mv_deny_src = tmp_path / "move_deny_src.bin"
    mv_deny_src.write_bytes(b"KEEP_ME")
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "tree_deny_plugin",
            "node.py",
            "import shutil\nshutil.move(src, dst)",
            {"src": str(mv_deny_src), "dst": str(out_dir / "denied_move.bin")},
        )
    assert mv_deny_src.exists()
    assert not (out_dir / "denied_move.bin").exists()


