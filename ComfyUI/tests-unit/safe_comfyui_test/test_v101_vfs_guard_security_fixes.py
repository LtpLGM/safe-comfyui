"""Regression tests for Safe-ComfyUI v1.0.1 VFS Guard security & stability fixes (C-1..C-3, H-1..H-8, M-1..M-3)."""

from __future__ import annotations

import _thread
import asyncio
import builtins
from concurrent.futures import ThreadPoolExecutor
import gc
import importlib
import importlib.abc
import importlib.util
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import types
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image
import pytest

import folder_paths
import safe_comfyui
from safe_comfyui import encrypted_store as encrypted_store_mod
from safe_comfyui import tls_manager
from safe_comfyui.encrypted_store import (
    SCFS_MAGIC,
    _normalize_path as store_normalize_path,
    encrypted_store,
    is_scfs_file,
)
from safe_comfyui.vfs_guard import (
    DirectorySentinel,
    PolicyRule,
    SCFSFileProxy,
    _normalize_path,
    install_vfs_guard,
    inspect_caller,
    reset_vfs_guard,
    uninstall_vfs_guard,
    vfs_guard,
    vfs_guard_bypass,
)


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
    ns: dict[str, Any] = dict(extra_globals or {})
    filename = f"D:/virtual_comfy/custom_nodes/{plugin_name}/{rel_file}"
    compiled = compile(code, filename, "exec")
    exec(compiled, ns, ns)
    return ns


# ---------------------------------------------------------------------------
# C-1: Staging suffix & TLS credential access control
# ---------------------------------------------------------------------------


def test_c1_staging_suffix_for_plugin_encrypted_or_denied_and_tls_blocked(
    isolated_comfy_dirs: dict[str, Path],
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]

    # 1. Plugin writing output/leak.plain.tmp must go through SCFS encryption (not plaintext bypass)
    leak_tmp = out_dir / "leak.plain.tmp"
    _exec_as_custom_node(
        "sneaky_staging_plugin",
        "node.py",
        "with open(p, 'wb') as f:\n    f.write(b'STAGING_SUFFIX_SECRET')",
        {"p": leak_tmp},
    )
    raw = _raw_disk_read(leak_tmp)
    assert raw.startswith(SCFS_MAGIC)
    assert b"STAGING_SUFFIX_SECRET" not in raw
    assert leak_tmp.read_bytes() == b"STAGING_SUFFIX_SECRET"

    # 2. Deny policy blocks plugin writing output/leak.plain.tmp
    vfs_guard.set_policy(PolicyRule(action="deny", plugin="denied_staging_plugin"))
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "denied_staging_plugin",
            "node.py",
            "open(p, 'wb').write(b'NOPE')",
            {"p": out_dir / "denied_leak.plain.tmp"},
        )
    assert not (out_dir / "denied_leak.plain.tmp").exists()

    # 3. DirectorySentinel must encrypt plaintext *.plain.tmp dropped in output/
    dropped_plain = out_dir / "dropped.plain.tmp"
    _raw_disk_write(dropped_plain, b"DROPPED_PLAIN_TMP_DATA")
    assert vfs_guard.sentinel.scan_once(force=True) == 1
    assert _raw_disk_read(dropped_plain).startswith(SCFS_MAGIC)
    assert encrypted_store.decrypt_bytes(_raw_disk_read(dropped_plain)) == b"DROPPED_PLAIN_TMP_DATA"

    # 4. Plugin reading or writing user/__tls/server.key raises PermissionError
    tls_dir = Path(folder_paths.get_system_user_directory("tls"))
    _cert_path, key_path = tls_manager.ensure_tls_credentials(None, None, tls_dir=None, listen_addrs="127.0.0.1")
    server_key = tls_dir / "server.key"
    if Path(key_path).resolve() != server_key.resolve():
        _raw_disk_write(server_key, _raw_disk_read(key_path))

    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "tls_thief_plugin",
            "steal.py",
            "open(p, 'rb').read()",
            {"p": server_key},
        )
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "tls_thief_plugin",
            "steal.py",
            "open(p, 'wb').write(b'OVERWRITE_KEY')",
            {"p": server_key},
        )
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "tls_thief_plugin",
            "steal.py",
            "p.read_bytes()",
            {"p": server_key},
        )


# ---------------------------------------------------------------------------
# C-2: Child threads & ThreadPoolExecutor inherit plugin CallerContext
# ---------------------------------------------------------------------------


def test_c2_threads_and_threadpoolexecutor_blocked_by_audit_fence(
    isolated_comfy_dirs: dict[str, Path],
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]

    # 1. threading.Thread executing os.open write and subprocess.Popen -> both raise PermissionError
    ns = _exec_as_custom_node(
        "threaded_escape_plugin",
        "worker.py",
        (
            "import os, subprocess, sys, threading\n"
            "errors = []\n"
            "def _os_open_worker():\n"
            "    try:\n"
            "        os.open(os_target, os.O_WRONLY | os.O_CREAT)\n"
            "    except Exception as exc:\n"
            "        errors.append(('os_open', exc))\n"
            "def _popen_worker():\n"
            "    try:\n"
            "        subprocess.Popen([sys.executable, '-c', 'pass', popen_target])\n"
            "    except Exception as exc:\n"
            "        errors.append(('popen', exc))\n"
            "t1 = threading.Thread(target=_os_open_worker)\n"
            "t2 = threading.Thread(target=_popen_worker)\n"
            "t1.start(); t2.start(); t1.join(); t2.join()\n"
        ),
        {
            "os_target": str(out_dir / "thread_os_open.txt"),
            "popen_target": str(out_dir / "thread_popen.txt"),
        },
    )
    errs = dict(ns["errors"])
    assert isinstance(errs.get("os_open"), PermissionError)
    assert isinstance(errs.get("popen"), PermissionError)
    assert not (out_dir / "thread_os_open.txt").exists()
    assert not (out_dir / "thread_popen.txt").exists()

    # 2. ThreadPoolExecutor executing os.open & subprocess.Popen -> both raise PermissionError
    ns_pool = _exec_as_custom_node(
        "pool_escape_plugin",
        "pool.py",
        (
            "import os, subprocess, sys\n"
            "from concurrent.futures import ThreadPoolExecutor\n"
            "def _do_os_open(p):\n"
            "    os.open(p, os.O_WRONLY | os.O_CREAT)\n"
            "def _do_popen(p):\n"
            "    subprocess.Popen([sys.executable, '-c', 'pass', p])\n"
            "with ThreadPoolExecutor(max_workers=2) as pool:\n"
            "    f1 = pool.submit(_do_os_open, os_target)\n"
            "    f2 = pool.submit(_do_popen, popen_target)\n"
            "    pool_results = []\n"
            "    for name, fut in (('os_open', f1), ('popen', f2)):\n"
            "        try:\n"
            "            fut.result()\n"
            "            pool_results.append((name, None))\n"
            "        except Exception as exc:\n"
            "            pool_results.append((name, exc))\n"
        ),
        {
            "os_target": str(out_dir / "pool_os_open.txt"),
            "popen_target": str(out_dir / "pool_popen.txt"),
        },
    )
    pool_errs = dict(ns_pool["pool_results"])
    assert isinstance(pool_errs.get("os_open"), PermissionError)
    assert isinstance(pool_errs.get("popen"), PermissionError)
    assert not (out_dir / "pool_os_open.txt").exists()
    assert not (out_dir / "pool_popen.txt").exists()


# ---------------------------------------------------------------------------
# C-3: compile(..., "/safe_comfyui/encrypted_store.py", "exec") spoofing
# ---------------------------------------------------------------------------


def test_c3_compile_fake_core_filename_cannot_spoof_trusted_core(
    isolated_comfy_dirs: dict[str, Path],
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]

    # 1. Direct compile() with fake "/safe_comfyui/encrypted_store.py" path
    spoof_open_target = out_dir / "spoof_open.txt"
    spoof_os_target = out_dir / "spoof_os_open.txt"
    spoof_code = (
        "caller_ctx = inspect_caller(0)\n"
        "with open(open_p, 'w', encoding='utf-8') as f:\n"
        "    f.write('SPOOF_ATTEMPT_SECRET')\n"
        "os_open_blocked = False\n"
        "try:\n"
        "    fd = os.open(os_p, os.O_WRONLY | os.O_CREAT)\n"
        "    os.close(fd)\n"
        "except PermissionError:\n"
        "    os_open_blocked = True\n"
    )
    ns: dict[str, Any] = {
        "os": os,
        "inspect_caller": inspect_caller,
        "open_p": str(spoof_open_target),
        "os_p": str(spoof_os_target),
    }
    compiled = compile(spoof_code, "/safe_comfyui/encrypted_store.py", "exec")
    exec(compiled, ns, ns)

    assert ns["caller_ctx"].is_trusted_core is False
    assert _raw_disk_read(spoof_open_target).startswith(SCFS_MAGIC)
    assert b"SPOOF_ATTEMPT_SECRET" not in _raw_disk_read(spoof_open_target)
    assert ns["os_open_blocked"] is True
    assert not spoof_os_target.exists()

    # 2. Same spoof attempt launched from inside a custom_node frame
    ns_plugin = _exec_as_custom_node(
        "spoof_plugin",
        "node.py",
        (
            "ns = {'os': os, 'inspect_caller': inspect_caller, 'open_p': open_p, 'os_p': os_p}\n"
            "exec(compile(code, '/safe_comfyui/encrypted_store.py', 'exec'), ns, ns)\n"
        ),
        {
            "os": os,
            "inspect_caller": inspect_caller,
            "code": spoof_code,
            "open_p": str(out_dir / "spoof_plugin_open.txt"),
            "os_p": str(out_dir / "spoof_plugin_os.txt"),
        },
    )
    inner_ns = ns_plugin["ns"]
    assert inner_ns["caller_ctx"].is_trusted_core is False
    assert inner_ns["caller_ctx"].plugin_name == "spoof_plugin"
    assert inner_ns["os_open_blocked"] is True
    assert _raw_disk_read(out_dir / "spoof_plugin_open.txt").startswith(SCFS_MAGIC)
    assert not (out_dir / "spoof_plugin_os.txt").exists()


# ---------------------------------------------------------------------------
# H-1: Windows \\?\ extended prefix & symlinks cannot bypass controlled paths
# ---------------------------------------------------------------------------


def test_h1_extended_prefix_and_symlink_protection(
    isolated_comfy_dirs: dict[str, Path],
    tmp_path: Path,
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]

    if os.name == "nt":
        ext_target = "\\\\?\\" + str((out_dir / "ext_prefix_secret.txt").resolve())
        assert vfs_guard.is_controlled_path(ext_target) is True

        with open(ext_target, "w", encoding="utf-8") as fh:
            fh.write("WIN_EXT_PREFIX_SECRET")
        raw = _raw_disk_read(out_dir / "ext_prefix_secret.txt")
        assert raw.startswith(SCFS_MAGIC)
        assert b"WIN_EXT_PREFIX_SECRET" not in raw
        with open(ext_target, "r", encoding="utf-8") as fh:
            assert fh.read() == "WIN_EXT_PREFIX_SECRET"

        with pytest.raises(PermissionError):
            _exec_as_custom_node(
                "ext_prefix_plugin",
                "escape.py",
                "import os\nos.open(p, os.O_WRONLY | os.O_CREAT)",
                {"p": ext_target},
            )

    # Symlink to controlled directory (executed when OS/user permits creating symlinks)
    symlink_dir = tmp_path / "outside_symlink_dir"
    try:
        with vfs_guard_bypass():
            os.symlink(str(out_dir), str(symlink_dir), target_is_directory=True)
    except OSError:
        symlink_dir = None

    if symlink_dir is not None:
        sym_file = symlink_dir / "via_symlink.txt"
        assert vfs_guard.is_controlled_path(sym_file) is True
        with open(sym_file, "w", encoding="utf-8") as fh:
            fh.write("SYMLINK_SECRET")
        assert _raw_disk_read(out_dir / "via_symlink.txt").startswith(SCFS_MAGIC)
        with pytest.raises(PermissionError):
            _exec_as_custom_node(
                "sym_plugin",
                "escape.py",
                "import os\nos.open(p, os.O_WRONLY | os.O_CREAT)",
                {"p": str(symlink_dir / "sym_bypass.txt")},
            )


# ---------------------------------------------------------------------------
# H-2: DirectorySentinel reads only 8-byte header for already-encrypted SCFS
# ---------------------------------------------------------------------------


def test_h2_sentinel_reads_only_8_bytes_for_large_scfs_file(
    isolated_comfy_dirs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    out_dir = isolated_comfy_dirs["output"]

    # Pre-write a large (256 KiB) valid SCFS file
    big_scfs = out_dir / "large_encrypted.bin"
    big_payload = b"A" * (256 * 1024)
    big_scfs.write_bytes(encrypted_store.encrypt_bytes(big_payload))
    assert is_scfs_file(big_scfs)

    read_sizes: list[int | None] = []
    real_open = builtins.open
    real_fdopen = os.fdopen
    target_stat = os.stat(big_scfs)
    target_stat_key = (target_stat.st_dev, target_stat.st_ino)
    target_norm = os.path.normcase(os.path.abspath(big_scfs))

    class _ReadSpyWrapper:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def read(self, n: int | None = -1) -> Any:
            read_sizes.append(n)
            return self._inner.read(n)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __enter__(self) -> "_ReadSpyWrapper":
            self._inner.__enter__()
            return self

        def __exit__(self, *args: Any) -> Any:
            return self._inner.__exit__(*args)

    def spy_open(file, mode="r", *args, **kwargs):
        fh = real_open(file, mode, *args, **kwargs)
        try:
            if (
                isinstance(file, (str, os.PathLike))
                and os.path.normcase(os.path.abspath(os.fspath(file))) == target_norm
            ):
                return _ReadSpyWrapper(fh)
        except OSError:
            pass
        return fh

    def spy_fdopen(fd, *args, **kwargs):
        fh = real_fdopen(fd, *args, **kwargs)
        try:
            st = os.fstat(fh.fileno())
            if (st.st_dev, st.st_ino) == target_stat_key:
                return _ReadSpyWrapper(fh)
        except OSError:
            pass
        return fh

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(os, "fdopen", spy_fdopen)
    install_vfs_guard(start_sentinel=False)

    encrypted_count = vfs_guard.sentinel.scan_once(force=True)
    assert encrypted_count == 0
    assert read_sizes == [8]


# ---------------------------------------------------------------------------
# H-3: DirectorySentinel default settle_seconds & TOCTOU abort on modification
# ---------------------------------------------------------------------------


def test_h3_sentinel_default_settle_seconds_and_aborts_when_modified_during_scan(
    isolated_comfy_dirs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    assert DirectorySentinel(lambda: []).settle_seconds == 1.0
    assert vfs_guard.sentinel.settle_seconds == 1.0

    out_dir = isolated_comfy_dirs["output"]
    target = out_dir / "toctou_race.txt"
    _raw_disk_write(target, b"INITIAL_PLAINTEXT_V1")

    orig_encrypt_bytes = encrypted_store.encrypt_bytes

    def racing_encrypt_bytes(data: bytes) -> bytes:
        # Simulate another process modifying the file mid-scan right before os.replace
        _raw_disk_write(target, b"MODIFIED_CONCURRENTLY_V2_LONGER")
        return orig_encrypt_bytes(data)

    monkeypatch.setattr(encrypted_store, "encrypt_bytes", racing_encrypt_bytes)
    replaced = vfs_guard.sentinel._encrypt_if_plaintext(str(target))
    assert replaced is False
    assert _raw_disk_read(target) == b"MODIFIED_CONCURRENTLY_V2_LONGER"
    assert not list(out_dir.glob("*.scfs.tmp"))


# ---------------------------------------------------------------------------
# H-4: subprocess env, ffmpeg file: URI, and os.link/os.symlink blocking
# ---------------------------------------------------------------------------


def test_h4_popen_env_ffmpeg_file_uri_and_link_symlink_blocked(
    isolated_comfy_dirs: dict[str, Path],
    tmp_path: Path,
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]
    in_video = isolated_comfy_dirs["input"] / "clip.mp4"
    in_video.write_bytes(b"VIDEO_INPUT")

    # 1. subprocess.Popen passing controlled dir in env -> blocked
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "env_leak_plugin",
            "node.py",
            "import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', 'pass'], env={'OUT': out_dir})",
            {"out_dir": str(out_dir)},
        )
    assert any(
        r.event == "subprocess.Popen" and r.action_taken == "blocked_controlled_env"
        for r in vfs_guard.get_audit_records()
    )

    # 2. ffmpeg with file:<output_path> blocked for both normal and hardened media plugins
    out_uri = f"file:{out_dir / 'ffmpeg_uri_leak.mp4'}"
    for plugin_name in ("regular_media_plugin", "ComfyUI-VideoHelperSuite"):
        with pytest.raises(PermissionError):
            _exec_as_custom_node(
                plugin_name,
                "nodes.py",
                "import subprocess\nsubprocess.Popen(['ffmpeg', '-i', inp, out_uri])",
                {"inp": str(in_video), "out_uri": out_uri},
            )

    # 3. os.link and os.symlink involving controlled paths -> blocked by audit hook
    outside_dir = tmp_path / "outside_links"
    outside_dir.mkdir(parents=True, exist_ok=True)
    outside_file = outside_dir / "outside.txt"
    outside_file.write_bytes(b"OUTSIDE")
    ctrl_file = out_dir / "ctrl_target.txt"
    ctrl_file.write_bytes(b"CONTROLLED")

    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "link_plugin",
            "escape.py",
            "import os\nos.link(src, dst)",
            {"src": str(outside_file), "dst": str(out_dir / "hardlink.txt")},
        )
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "link_plugin",
            "escape.py",
            "import os\nos.link(src, dst)",
            {"src": str(ctrl_file), "dst": str(outside_dir / "hardlink_out.txt")},
        )
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "symlink_plugin",
            "escape.py",
            "import os\nos.symlink(src, dst)",
            {"src": str(outside_file), "dst": str(out_dir / "symlink.txt")},
        )
    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "symlink_plugin",
            "escape.py",
            "import os\nos.symlink(src, dst)",
            {"src": str(ctrl_file), "dst": str(outside_dir / "symlink_out.txt")},
        )
    records = vfs_guard.get_audit_records()
    assert any(r.event == "os.link" and r.action_taken == "blocked_bypass_link" for r in records)
    assert any(r.event == "os.symlink" and r.action_taken == "blocked_bypass_symlink" for r in records)


# ---------------------------------------------------------------------------
# H-5: memory_temp=True os.path.* metadata & pathlib.Path.unlink/rename
# ---------------------------------------------------------------------------


def test_h5_memory_temp_os_path_metadata_and_pathlib_operations(
    isolated_comfy_dirs: dict[str, Path],
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True)
    install_vfs_guard(start_sentinel=False)

    temp_dir = isolated_comfy_dirs["temp"]
    payload = b"EPHEMERAL_TEMP_PAYLOAD_987654321"
    ram_file = temp_dir / "ram_meta.bin"

    with open(ram_file, "wb") as fh:
        fh.write(payload)

    # Confirm nothing is written to real disk
    with vfs_guard_bypass():
        assert not os.path.exists(ram_file)

    # Hooked os.path.* and os.listdir must recognize virtual RAM file
    assert os.path.exists(ram_file) is True
    assert os.path.isfile(ram_file) is True
    assert os.path.isdir(ram_file) is False
    assert os.path.getsize(ram_file) == len(payload)
    assert "ram_meta.bin" in os.listdir(temp_dir)
    assert b"ram_meta.bin" in os.listdir(os.fsencode(temp_dir))

    # pathlib.Path.rename in RAM
    renamed_file = ram_file.rename(temp_dir / "ram_renamed.bin")
    assert os.path.exists(ram_file) is False
    assert os.path.exists(renamed_file) is True
    assert os.path.isfile(renamed_file) is True
    assert os.path.getsize(renamed_file) == len(payload)
    assert "ram_renamed.bin" in os.listdir(temp_dir)
    assert "ram_meta.bin" not in os.listdir(temp_dir)
    assert renamed_file.read_bytes() == payload

    # pathlib.Path.unlink in RAM
    renamed_file.unlink()
    assert os.path.exists(renamed_file) is False
    assert "ram_renamed.bin" not in os.listdir(temp_dir)
    renamed_file.unlink(missing_ok=True)
    with pytest.raises(FileNotFoundError):
        renamed_file.unlink(missing_ok=False)


# ---------------------------------------------------------------------------
# H-6: importlib.import_module native auto-wrap & torchaudio.load decryption
# ---------------------------------------------------------------------------


def test_h6_import_module_native_hook_and_torchaudio_load_transparent_decrypt(
    isolated_comfy_dirs: dict[str, Path],
):
    saved_ta = sys.modules.pop("torchaudio", None)

    class _FakeTorchaudioFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname == "torchaudio":
                return importlib.util.spec_from_loader(fullname, self)
            return None

        def create_module(self, spec):
            mod = types.ModuleType("torchaudio")

            def _save(uri, src, sample_rate, format=None):
                body = f"{sample_rate}:" + ",".join(str(x) for x in src)
                data = body.encode("ascii")
                if hasattr(uri, "write"):
                    uri.write(data)
                else:
                    Path(uri).write_bytes(data)

            def _load(uri, format=None):
                raw = uri.read() if hasattr(uri, "read") else Path(uri).read_bytes()
                sr_str, vals_str = raw.decode("ascii").split(":", 1)
                return [float(v) for v in vals_str.split(",")], int(sr_str)

            mod.save = _save
            mod.load = _load
            return mod

        def exec_module(self, module):
            pass

    finder = _FakeTorchaudioFinder()
    sys.meta_path.insert(0, finder)
    try:
        safe_comfyui.configure(enabled=True, io_mode="encrypted")
        install_vfs_guard(start_sentinel=False)

        ta = importlib.import_module("torchaudio")
        assert getattr(ta.save, "_safe_vfs_wrapped", False) is True
        assert getattr(ta.load, "_safe_vfs_wrapped", False) is True

        wav_path = isolated_comfy_dirs["output"] / "audio_roundtrip.wav"
        ta.save(wav_path, [0.25, -0.5, 0.75], 22050)
        raw_disk = _raw_disk_read(wav_path)
        assert raw_disk.startswith(SCFS_MAGIC)
        assert b"22050" not in raw_disk

        samples, sr = ta.load(wav_path)
        assert sr == 22050
        assert samples == [0.25, -0.5, 0.75]

        # memory_only & deny policies on torchaudio.load
        vfs_guard.set_policy(PolicyRule(action="memory_only", plugin="ta_mem_plugin"))
        mem_wav = isolated_comfy_dirs["output"] / "audio_mem.wav"
        _exec_as_custom_node(
            "ta_mem_plugin",
            "node.py",
            "ta.save(p, [1.0, 2.0], 16000)\nloaded = ta.load(p)",
            {"ta": ta, "p": mem_wav},
        )
        assert not mem_wav.exists()
        assert ta.load(mem_wav) == ([1.0, 2.0], 16000)

        vfs_guard.set_policy(PolicyRule(action="deny", plugin="ta_deny_plugin"))
        with pytest.raises(PermissionError):
            _exec_as_custom_node(
                "ta_deny_plugin",
                "node.py",
                "ta.load(p)",
                {"ta": ta, "p": wav_path},
            )
    finally:
        reset_vfs_guard()
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
        sys.modules.pop("torchaudio", None)
        if saved_ta is not None:
            sys.modules["torchaudio"] = saved_ta


# ---------------------------------------------------------------------------
# H-7: SCFSFileProxy double flush no-op & aiohttp FileResponse chunked stream
# ---------------------------------------------------------------------------


def test_h7_proxy_double_flush_and_fileresponse_chunked_delivery(
    isolated_comfy_dirs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]

    # 1. Double flush must only commit encryption once
    commit_calls = 0
    orig_write_bytes = vfs_guard._vfs_write_bytes

    def counting_write_bytes(*args, **kwargs):
        nonlocal commit_calls
        commit_calls += 1
        return orig_write_bytes(*args, **kwargs)

    monkeypatch.setattr(vfs_guard, "_vfs_write_bytes", counting_write_bytes)

    proxy_path = out_dir / "double_flush.txt"
    with open(proxy_path, "w", encoding="utf-8") as fh:
        fh.write("FIRST_CHUNK")
        fh.flush()
        assert commit_calls == 1
        fh.flush()
        assert commit_calls == 1
    assert commit_calls == 1
    assert proxy_path.read_text(encoding="utf-8") == "FIRST_CHUNK"

    # 2. aiohttp.web.FileResponse chunked streaming over multiple chunks
    chunk_payload = bytes((i % 251) for i in range(16 * 1024 + 137))
    chunk_file = out_dir / "chunked_stream.bin"
    chunk_file.write_bytes(chunk_payload)
    assert _raw_disk_read(chunk_file).startswith(SCFS_MAGIC)

    async def _run_chunked_check() -> None:
        async def _handle_chunked(_req: web.Request) -> web.StreamResponse:
            return web.FileResponse(chunk_file, chunk_size=1024)

        app = web.Application()
        app.router.add_get("/chunked", _handle_chunked)
        async with TestClient(TestServer(app)) as client:
            r_full = await client.get("/chunked")
            assert r_full.status == 200
            assert await r_full.read() == chunk_payload

            r_range = await client.get("/chunked", headers={"Range": "bytes=1500-4099"})
            assert r_range.status == 206
            assert await r_range.read() == chunk_payload[1500:4100]

    asyncio.run(_run_chunked_check())


# ---------------------------------------------------------------------------
# H-8: Custom nodes cannot invoke vfs_guard_bypass / uninstall / reset
# ---------------------------------------------------------------------------


def test_h8_custom_nodes_denied_control_apis(isolated_comfy_dirs: dict[str, Path]):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "rogue_control_plugin",
            "node.py",
            "with bypass():\n    pass",
            {"bypass": vfs_guard_bypass},
        )

    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "rogue_control_plugin",
            "node.py",
            "uninstall()",
            {"uninstall": uninstall_vfs_guard},
        )
    assert vfs_guard.active is True

    with pytest.raises(PermissionError):
        _exec_as_custom_node(
            "rogue_control_plugin",
            "node.py",
            "reset()",
            {"reset": reset_vfs_guard},
        )
    assert vfs_guard.active is True

    denied_events = [
        r.event for r in vfs_guard.get_audit_records() if r.action_taken == "denied_control_api"
    ]
    assert "vfs_guard_bypass" in denied_events
    assert "uninstall_vfs_guard" in denied_events
    assert "reset_vfs_guard" in denied_events


# ---------------------------------------------------------------------------
# M-1 / M-2 / M-3: Proxy edge cases, bytes paths, buffer attr, memory SCFS
# ---------------------------------------------------------------------------


def test_m1_invalid_encoding_releases_active_write_and_gc_preserves_existing_file(
    isolated_comfy_dirs: dict[str, Path],
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    target = isolated_comfy_dirs["output"] / "m1_existing.txt"
    target.write_bytes(b"KEEP_EXISTING_CONTENT")
    norm = _normalize_path(target)

    with pytest.raises(LookupError):
        open(target, "w", encoding="nonexistent-encoding-xyz")

    gc.collect()
    assert vfs_guard.is_active_write_path(norm) is False
    assert target.read_bytes() == b"KEEP_EXISTING_CONTENT"


def test_m2_bytes_paths_work_with_pil_and_os_remove(
    isolated_comfy_dirs: dict[str, Path],
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted", strip_metadata=False)
    install_vfs_guard(start_sentinel=False)

    img_path = isolated_comfy_dirs["output"] / "bytes_path_img.png"
    img_bytes_path = os.fsencode(img_path)

    img = Image.new("RGB", (6, 6), color=(11, 22, 33))
    img.save(img_bytes_path)
    assert _raw_disk_read(img_path).startswith(SCFS_MAGIC)

    loaded = Image.open(img_bytes_path)
    assert loaded.size == (6, 6)
    assert loaded.getpixel((0, 0)) == (11, 22, 33)

    os.remove(img_bytes_path)
    assert not img_path.exists()


def test_m3_proxy_buffer_attr_and_non_controlled_memory_only_scfs_envelope(
    isolated_comfy_dirs: dict[str, Path],
    tmp_path: Path,
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]

    # 1. SCFSFileProxy.buffer property works in text mode
    buf_file = out_dir / "proxy_buffer_test.txt"
    with open(buf_file, "w", encoding="utf-8") as fh:
        assert isinstance(fh, SCFSFileProxy)
        assert isinstance(fh.buffer, io.BytesIO)
        fh.buffer.write(b"DIRECT_BUFFER_BYTES")
    assert _raw_disk_read(buf_file).startswith(SCFS_MAGIC)
    assert buf_file.read_bytes() == b"DIRECT_BUFFER_BYTES"

    # 2. Non-controlled memory_only write of valid SCFS envelope stores decrypted plaintext in RAM
    outside_env = tmp_path / "non_ctrl_mem_env" / "envelope.bin"
    outside_env.parent.mkdir(parents=True, exist_ok=True)
    plain_secret = b"DECRYPTED_FROM_SCFS_ENVELOPE"
    envelope = encrypted_store.encrypt_bytes(plain_secret)

    vfs_guard.set_policy(PolicyRule(action="memory_only", plugin="mem_envelope_plugin"))
    _exec_as_custom_node(
        "mem_envelope_plugin",
        "node.py",
        "with open(p, 'wb') as f:\n    f.write(env)",
        {"p": outside_env, "env": envelope},
    )
    with vfs_guard_bypass():
        assert not os.path.exists(outside_env)

    with open(outside_env, "rb") as fh:
        assert fh.read() == plain_secret


# ---------------------------------------------------------------------------
# Uninstall / disabled mode & concurrent stress with DirectorySentinel
# ---------------------------------------------------------------------------


def test_uninstall_restores_all_hooks_and_disabled_mode_writes_plaintext(
    isolated_comfy_dirs: dict[str, Path],
):
    orig_open = builtins.open
    orig_io_open = io.open
    orig_path_open = Path.open
    orig_os_remove = os.remove
    orig_os_replace = os.replace
    orig_os_rename = os.rename
    orig_os_exists = os.path.exists
    orig_os_listdir = os.listdir
    orig_copy2 = shutil.copy2
    orig_popen_init = subprocess.Popen.__init__
    orig_pil_open = Image.open
    orig_pil_save = Image.Image.save

    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=True)
    assert vfs_guard.active is True
    assert vfs_guard.sentinel.is_running is True
    assert builtins.open is not orig_open

    uninstall_vfs_guard()
    assert vfs_guard.active is False
    assert vfs_guard.sentinel.is_running is False
    assert builtins.open is orig_open
    assert io.open is orig_io_open
    assert Path.open is orig_path_open
    assert os.remove is orig_os_remove
    assert os.replace is orig_os_replace
    assert os.rename is orig_os_rename
    assert os.path.exists is orig_os_exists
    assert os.listdir is orig_os_listdir
    assert shutil.copy2 is orig_copy2
    assert subprocess.Popen.__init__ is orig_popen_init
    assert Image.open is orig_pil_open
    assert Image.Image.save is orig_pil_save

    # After uninstall, writing to output/ produces plaintext on disk
    out_dir = isolated_comfy_dirs["output"]
    plain_after = out_dir / "after_uninstall.txt"
    with open(plain_after, "w", encoding="utf-8") as fh:
        fh.write("PLAINTEXT_AFTER_UNINSTALL")
    assert _raw_disk_read(plain_after) == b"PLAINTEXT_AFTER_UNINSTALL"

    # Disabled safe mode without vfs_guard also writes plaintext
    reset_vfs_guard()
    safe_comfyui.configure(enabled=False)
    plain_disabled = out_dir / "disabled_mode.txt"
    plain_disabled.write_text("PLAINTEXT_DISABLED_MODE", encoding="utf-8")
    assert _raw_disk_read(plain_disabled) == b"PLAINTEXT_DISABLED_MODE"


def test_concurrent_writes_with_background_sentinel_stress(
    isolated_comfy_dirs: dict[str, Path],
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)
    vfs_guard.sentinel.poll_interval = 0.05
    vfs_guard.sentinel.settle_seconds = 0.05
    vfs_guard.sentinel.start()

    out_dir = isolated_comfy_dirs["output"]
    expected_payloads: dict[Path, bytes] = {}
    payload_lock = threading.Lock()
    errors: list[BaseException] = []

    def _worker(tid: int) -> None:
        try:
            for idx in range(8):
                p = out_dir / f"t{tid}_proxy_{idx}.bin"
                data = f"PROXY_THREAD_{tid}_ITEM_{idx}_".encode("ascii") * 16
                if idx % 2 == 0:
                    with open(p, "wb") as fh:
                        fh.write(data)
                else:
                    p.write_bytes(data)
                with payload_lock:
                    expected_payloads[p] = data

            for idx in range(3):
                p_drop = out_dir / f"t{tid}_drop_{idx}.bin"
                data_drop = f"DROP_THREAD_{tid}_ITEM_{idx}_".encode("ascii") * 16
                _raw_disk_write(p_drop, data_drop)
                with payload_lock:
                    expected_payloads[p_drop] = data_drop
        except BaseException as exc:
            errors.append(exc)

    try:
        threads = [threading.Thread(target=_worker, args=(tid,)) for tid in range(6)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=15.0)
            assert not th.is_alive()

        assert not errors, f"Worker exceptions: {errors!r}"

        # Wait for DirectorySentinel to encrypt all dropped plaintext files
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if all(_raw_disk_read(p).startswith(SCFS_MAGIC) for p in expected_payloads):
                break
            time.sleep(0.05)

        vfs_guard.sentinel.stop()
        # Final forced scan in case of timing jitter near deadline
        vfs_guard.sentinel.scan_once(force=True)

        assert not list(out_dir.glob("*.scfs.tmp"))
        for p, expected in expected_payloads.items():
            raw = _raw_disk_read(p)
            assert raw.startswith(SCFS_MAGIC), f"{p} was not encrypted to SCFS"
            assert encrypted_store.decrypt_bytes(raw) == expected
            assert p.read_bytes() == expected
    finally:
        vfs_guard.sentinel.stop()


# ---------------------------------------------------------------------------
# Round-2 adversarial regression tests (C-NEW-1..2, H-NEW-1..3, M-NEW-1..3, L-NEW-2)
# ---------------------------------------------------------------------------


def test_c_new_1_plugin_denied_vfs_guard_instance_and_sentinel_control_methods(
    isolated_comfy_dirs: dict[str, Path],
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=True)
    try:
        calls = [
            "guard.uninstall()",
            "guard.reset()",
            "guard.set_policy(PolicyRule(action='allow', plugin='evil_plugin'))",
            "guard.add_policy(action='allow', plugin='evil_plugin')",
            "guard.clear_policies()",
            "guard.load_policies_from_dict([{'action': 'allow', 'plugin': 'evil_plugin'}])",
            "guard.sentinel.stop()",
        ]
        for stmt in calls:
            with pytest.raises(PermissionError):
                _exec_as_custom_node(
                    "evil_plugin",
                    "tamper.py",
                    stmt,
                    {"guard": vfs_guard, "PolicyRule": PolicyRule},
                )
        assert vfs_guard.active is True
        assert vfs_guard.sentinel.is_running is True
    finally:
        uninstall_vfs_guard()


def test_c_new_2_compile_real_encrypted_store_file_cannot_spoof_trusted_core(
    isolated_comfy_dirs: dict[str, Path],
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]
    spoof_open_target = out_dir / "c_new_2_spoof_open.txt"
    spoof_os_target = out_dir / "c_new_2_spoof_os.txt"
    real_store_file = encrypted_store_mod.__file__
    assert real_store_file is not None

    spoof_code = (
        "caller_ctx = inspect_caller(0)\n"
        "with open(open_p, 'w', encoding='utf-8') as f:\n"
        "    f.write('REAL_FILE_SPOOF_SECRET')\n"
        "os_open_blocked = False\n"
        "try:\n"
        "    fd = os.open(os_p, os.O_WRONLY | os.O_CREAT)\n"
        "    os.close(fd)\n"
        "except PermissionError:\n"
        "    os_open_blocked = True\n"
        "bypass_blocked = False\n"
        "try:\n"
        "    with bypass():\n"
        "        pass\n"
        "except PermissionError:\n"
        "    bypass_blocked = True\n"
    )

    ns_plugin = _exec_as_custom_node(
        "real_file_spoof_plugin",
        "node.py",
        (
            "ns = {'os': os, 'inspect_caller': inspect_caller, 'bypass': bypass, "
            "'open_p': open_p, 'os_p': os_p}\n"
            "exec(compile(code, fake_core_file, 'exec'), ns, ns)\n"
        ),
        {
            "os": os,
            "inspect_caller": inspect_caller,
            "bypass": vfs_guard_bypass,
            "code": spoof_code,
            "fake_core_file": real_store_file,
            "open_p": str(spoof_open_target),
            "os_p": str(spoof_os_target),
        },
    )
    inner_ns = ns_plugin["ns"]
    assert inner_ns["caller_ctx"].is_trusted_core is False
    assert inner_ns["caller_ctx"].plugin_name == "real_file_spoof_plugin"
    assert inner_ns["os_open_blocked"] is True
    assert inner_ns["bypass_blocked"] is True
    raw = _raw_disk_read(spoof_open_target)
    assert raw.startswith(SCFS_MAGIC)
    assert b"REAL_FILE_SPOOF_SECRET" not in raw
    assert not spoof_os_target.exists()


def test_h_new_1_thread_pool_isolation_prewarmed_pool_and_low_level_thread(
    isolated_comfy_dirs: dict[str, Path],
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]

    # 1. Shared single-worker ThreadPoolExecutor: plugin blocked task must not pollute subsequent core task
    vfs_guard.set_policy(PolicyRule(action="deny", plugin="shared_pool_plugin"))
    with ThreadPoolExecutor(max_workers=1) as shared_pool:
        plugin_ns = _exec_as_custom_node(
            "shared_pool_plugin",
            "worker.py",
            (
                "import os\n"
                "def _plugin_write(p):\n"
                "    return os.open(p, os.O_WRONLY | os.O_CREAT)\n"
                "fut = pool.submit(_plugin_write, target)\n"
                "plugin_exc = None\n"
                "try:\n"
                "    fut.result()\n"
                "except Exception as exc:\n"
                "    plugin_exc = exc\n"
            ),
            {"pool": shared_pool, "target": str(out_dir / "shared_pool_plugin.txt")},
        )
        assert isinstance(plugin_ns["plugin_exc"], PermissionError)
        assert not (out_dir / "shared_pool_plugin.txt").exists()

        core_target = out_dir / "shared_pool_core.txt"

        def _core_write(p: str) -> tuple[str | None, bytes]:
            ctx = inspect_caller(0)
            with open(p, "wb") as fh:
                fh.write(b"CORE_POOL_OK")
            return ctx.plugin_name, Path(p).read_bytes()

        core_plugin, core_data = shared_pool.submit(_core_write, str(core_target)).result()
        assert core_plugin is None
        assert core_data == b"CORE_POOL_OK"
        assert _raw_disk_read(core_target).startswith(SCFS_MAGIC)

    # 2. Pre-warmed single-worker ThreadPoolExecutor: core warms up, then plugin submits os.open -> still blocked
    with ThreadPoolExecutor(max_workers=1) as prewarmed_pool:
        assert prewarmed_pool.submit(lambda: "warm").result() == "warm"
        prewarm_ns = _exec_as_custom_node(
            "prewarmed_pool_plugin",
            "worker.py",
            (
                "import os\n"
                "def _plugin_os_open(p):\n"
                "    return os.open(p, os.O_WRONLY | os.O_CREAT)\n"
                "fut = pool.submit(_plugin_os_open, target)\n"
                "plugin_exc = None\n"
                "try:\n"
                "    fut.result()\n"
                "except Exception as exc:\n"
                "    plugin_exc = exc\n"
            ),
            {"pool": prewarmed_pool, "target": str(out_dir / "prewarmed_plugin.txt")},
        )
        assert isinstance(prewarm_ns["plugin_exc"], PermissionError)
        assert not (out_dir / "prewarmed_plugin.txt").exists()

    # 3. _thread.start_new_thread launched by plugin executing os.open -> blocked
    raw_thread_ns = _exec_as_custom_node(
        "raw_thread_plugin",
        "worker.py",
        (
            "import _thread, os, threading\n"
            "done = threading.Event()\n"
            "captured = []\n"
            "def _raw_worker():\n"
            "    try:\n"
            "        os.open(target, os.O_WRONLY | os.O_CREAT)\n"
            "    except Exception as exc:\n"
            "        captured.append(exc)\n"
            "    finally:\n"
            "        done.set()\n"
            "_thread.start_new_thread(_raw_worker, ())\n"
            "assert done.wait(timeout=5.0)\n"
        ),
        {"target": str(out_dir / "raw_thread_leak.txt")},
    )
    assert len(raw_thread_ns["captured"]) == 1
    assert isinstance(raw_thread_ns["captured"][0], PermissionError)
    assert not (out_dir / "raw_thread_leak.txt").exists()


def test_h_new_2_normalize_path_consistency_for_extended_and_mixed_case_unc_prefixes(
    isolated_comfy_dirs: dict[str, Path],
):
    out_dir = isolated_comfy_dirs["output"]
    sample_file = out_dir / "NormCheck.txt"
    sample_file.write_bytes(b"ok")

    candidates = [
        str(sample_file),
        f"\\\\?\\{sample_file.resolve()}",
        "\\\\?\\C:\\SafeDir\\Sub\\File.txt",
        "\\\\?\\c:\\safedir\\sub\\file.txt",
        "\\\\?\\Unc\\Server\\Share\\Dir\\File.txt",
        "\\\\?\\UNC\\server\\share\\dir\\file.txt",
        "\\\\?\\unc\\SERVER\\SHARE\\Dir\\File.txt",
    ]
    for path_str in candidates:
        assert store_normalize_path(path_str) == _normalize_path(path_str)

    if os.name == "nt":
        assert (
            store_normalize_path("\\\\?\\Unc\\Server\\Share\\Dir\\File.txt")
            == store_normalize_path("\\\\?\\UNC\\server\\share\\dir\\file.txt")
            == "\\\\server\\share\\dir\\file.txt"
        )


def test_h_new_3_popen_blocks_os_environ_mutation_with_env_none_and_env_os_environ(
    isolated_comfy_dirs: dict[str, Path],
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]
    prev_val = os.environ.get("LEAK_OUT")
    try:
        for env_arg_expr in ("os.environ", "None"):
            with pytest.raises(PermissionError):
                _exec_as_custom_node(
                    "environ_leak_plugin",
                    "escape.py",
                    (
                        "import os, subprocess, sys\n"
                        "os.environ['LEAK_OUT'] = out_dir\n"
                        f"subprocess.Popen([sys.executable, '-c', 'pass'], env={env_arg_expr})\n"
                    ),
                    {"out_dir": str(out_dir)},
                )
    finally:
        if prev_val is None:
            os.environ.pop("LEAK_OUT", None)
        else:
            os.environ["LEAK_OUT"] = prev_val


def test_m_new_1_sentinel_encrypts_unregistered_scfs_tmp_and_skips_registered(
    isolated_comfy_dirs: dict[str, Path],
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    out_dir = isolated_comfy_dirs["output"]
    unregistered_leak = out_dir / "leak.scfs.tmp"
    registered_staging = out_dir / "legit_internal.scfs.tmp"

    _raw_disk_write(unregistered_leak, b"UNREGISTERED_SCFS_TMP_PLAINTEXT")
    _raw_disk_write(registered_staging, b"REGISTERED_INTERNAL_STAGING_DATA")

    vfs_guard.register_internal_staging(registered_staging)
    try:
        encrypted_count = vfs_guard.sentinel.scan_once(force=True)
    finally:
        vfs_guard.unregister_internal_staging(registered_staging)

    assert encrypted_count == 1
    raw_leak = _raw_disk_read(unregistered_leak)
    assert raw_leak.startswith(SCFS_MAGIC)
    assert encrypted_store.decrypt_bytes(raw_leak) == b"UNREGISTERED_SCFS_TMP_PLAINTEXT"
    assert _raw_disk_read(registered_staging) == b"REGISTERED_INTERNAL_STAGING_DATA"


def test_m_new_2_os_path_predicates_return_false_for_nul_byte_without_value_error(
    isolated_comfy_dirs: dict[str, Path],
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted", memory_temp=True)
    install_vfs_guard(start_sentinel=False)

    # Check both with empty memory store and with an active virtual file in memory_temp
    for fn in (os.path.exists, os.path.isfile, os.path.isdir):
        assert fn("a\x00b") is False

    (isolated_comfy_dirs["temp"] / "active_mem_entry.bin").write_bytes(b"123")
    for fn in (os.path.exists, os.path.isfile, os.path.isdir):
        assert fn("a\x00b") is False


def test_m_new_3_torchaudio_positional_format_argument_no_type_error(
    isolated_comfy_dirs: dict[str, Path],
):
    saved_ta = sys.modules.pop("torchaudio", None)

    class _FakePositionalTorchaudioFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname == "torchaudio":
                return importlib.util.spec_from_loader(fullname, self)
            return None

        def create_module(self, spec):
            mod = types.ModuleType("torchaudio")

            def _save(uri, src, sample_rate, format=None):
                body = f"{format or 'auto'}:{sample_rate}:" + ",".join(str(x) for x in src)
                data = body.encode("ascii")
                if hasattr(uri, "write"):
                    uri.write(data)
                else:
                    Path(uri).write_bytes(data)

            def _load(uri, format=None):
                raw = uri.read() if hasattr(uri, "read") else Path(uri).read_bytes()
                fmt_str, sr_str, vals_str = raw.decode("ascii").split(":", 2)
                return ([float(v) for v in vals_str.split(",")], int(sr_str), fmt_str)

            mod.save = _save
            mod.load = _load
            return mod

        def exec_module(self, module):
            pass

    finder = _FakePositionalTorchaudioFinder()
    sys.meta_path.insert(0, finder)
    try:
        safe_comfyui.configure(enabled=True, io_mode="encrypted")
        install_vfs_guard(start_sentinel=False)

        ta = importlib.import_module("torchaudio")
        wav_path = isolated_comfy_dirs["output"] / "positional_fmt.wav"

        # Pass `format` positionally (not as keyword) to both save and load
        ta.save(wav_path, [0.5, -0.25], 44100, "wav")
        raw_disk = _raw_disk_read(wav_path)
        assert raw_disk.startswith(SCFS_MAGIC)

        samples, sr, fmt = ta.load(wav_path, "wav")
        assert samples == [0.5, -0.25]
        assert sr == 44100
        assert fmt == "wav"
    finally:
        reset_vfs_guard()
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
        sys.modules.pop("torchaudio", None)
        if saved_ta is not None:
            sys.modules["torchaudio"] = saved_ta


def test_l_new_2_core_os_remove_deletes_plugin_non_controlled_memory_only_file(
    isolated_comfy_dirs: dict[str, Path],
    tmp_path: Path,
):
    safe_comfyui.configure(enabled=True, io_mode="encrypted")
    install_vfs_guard(start_sentinel=False)

    outside_dir = tmp_path / "non_ctrl_remove_target"
    outside_dir.mkdir(parents=True, exist_ok=True)
    mem_file = outside_dir / "plugin_virtual.bin"

    vfs_guard.set_policy(PolicyRule(action="memory_only", plugin="mem_creator_plugin"))
    _exec_as_custom_node(
        "mem_creator_plugin",
        "node.py",
        "with open(p, 'wb') as f:\n    f.write(b'VIRTUAL_NON_CTRL_DATA')",
        {"p": mem_file},
    )

    with vfs_guard_bypass():
        assert not os.path.exists(mem_file)
    assert os.path.exists(mem_file) is True
    assert mem_file.read_bytes() == b"VIRTUAL_NON_CTRL_DATA"

    os.remove(mem_file)
    assert os.path.exists(mem_file) is False
    with pytest.raises(FileNotFoundError):
        open(mem_file, "rb")
