"""Global Python VFS proxy, sys.addaudithook fence, native extension wrappers, and directory sentinel."""

from __future__ import annotations

import builtins
from collections import deque
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
import errno
import fnmatch
import functools
import importlib
import io
import logging
import mimetypes
import os
import pathlib
import re
import shlex
import shutil
import stat
import subprocess
import sys
import threading
import time
import types
from typing import Any, Callable, Iterable, Iterator, Literal
import uuid

from PIL import Image

from . import get_config, should_strip_metadata
from .encrypted_store import (
    SCFS_MAGIC,
    SCFS_OVERHEAD,
    SCFS_VERSION,
    encrypted_store,
    is_scfs_data,
    is_scfs_file,
    strip_image_metadata_bytes,
)

logger = logging.getLogger("safe_comfyui.vfs_guard")

PolicyAction = Literal["encrypt", "memory_only", "deny", "allow"]

_VALID_ACTIONS = frozenset({"encrypt", "memory_only", "deny", "allow"})
_STAGING_SUFFIXES = (".scfs.tmp", ".senc.tmp", ".plain.tmp", ".log.tmp", ".gguf.tmp")
_NON_SCFS_SAFE_MAGICS = (SCFS_MAGIC, b"SENC", b"SCLG")
_NATIVE_ROOTS = frozenset({"cv2", "imageio", "torchaudio"})
_HARDENED_MEDIA_PLUGINS = frozenset({"comfyui-videohelpersuite", "videohelpersuite"})

_CUSTOM_NODE_RE = re.compile(r"(?:^|[/\\])custom_nodes[/\\]([^/\\]+)(?:([/\\]).*)?$", re.IGNORECASE)
_INLINE_SCRIPT_FLAGS = frozenset({"-c", "-e", "-m", "/c", "/k"})
_SCRIPT_SPLIT_RE = re.compile(r"""[\s'"(),;\[\]{}=<>|&]+""")
_DEFAULT_CONTROLLED_NAMES = frozenset({"output", "input", "user", "temp", "previews"})

_SAFE_COMFYUI_DIR = os.path.dirname(os.path.realpath(__file__))
_VFS_GUARD_FILE = os.path.normcase(os.path.realpath(__file__))
_TRUSTED_CORE_FILE_TO_MOD: dict[str, str] = {
    os.path.normcase(os.path.realpath(os.path.join(_SAFE_COMFYUI_DIR, filename))): mod_name
    for filename, mod_name in (
        ("encrypted_store.py", "safe_comfyui.encrypted_store"),
        ("encrypted_log.py", "safe_comfyui.encrypted_log"),
        ("senc_weights.py", "safe_comfyui.senc_weights"),
        ("tls_manager.py", "safe_comfyui.tls_manager"),
        ("vfs_guard.py", "safe_comfyui.vfs_guard"),
    )
}
_TRUSTED_CORE_FILES = frozenset(
    path for path in _TRUSTED_CORE_FILE_TO_MOD if path != _VFS_GUARD_FILE
)
_TRUSTED_CODE_CACHE: dict[tuple[str, int], frozenset[types.CodeType]] = {}
_TRUSTED_CODE_CACHE_LOCK = threading.Lock()
_ORIG_OS_PATH_EXISTS = os.path.exists
_SHELL_EXECUTABLES = frozenset(
    {
        "cmd",
        "cmd.exe",
        "sh",
        "bash",
        "zsh",
        "dash",
        "fish",
        "ash",
        "ksh",
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
    }
)
_SHELL_EXEC_FLAGS = frozenset({"-c", "/c", "/k", "-command", "-encodedcommand", "-enc"})
_URI_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]+):(.*)$")

_SKIP_FRAME_SUFFIXES = (
    "/safe_comfyui/vfs_guard.py",
    "/pathlib.py",
    "/shutil.py",
    "/io.py",
    "/tempfile.py",
    "/subprocess.py",
    "/contextlib.py",
    "/codecs.py",
    "/threading.py",
    "/posixpath.py",
    "/ntpath.py",
    "/genericpath.py",
    "/os.py",
    "/aiohttp/web_fileresponse.py",
    "/aiohttp/web_response.py",
    "/aiohttp/web_app.py",
)

_SKIP_FRAME_PARTS = (
    "/importlib/",
    "/asyncio/",
    "/pil/",
)

_TEST_FRAMEWORK_PARTS = (
    "/_pytest/",
    "/pytest/",
    "/pluggy/",
    "/unittest/",
)

_PIL_EXT_TO_FORMAT = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".jpe": "JPEG",
    ".webp": "WEBP",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".gif": "GIF",
    ".ico": "ICO",
}

_bypass_tls = threading.local()
_inherited_caller_tls = threading.local()
_AUDIT_HOOK_REGISTERED = False
_AUDIT_LOCK = threading.Lock()


@contextmanager
def _internal_bypass() -> Iterator[None]:
    """Internal re-entrancy bypass for VFSGuard hook implementations."""
    prev = getattr(_bypass_tls, "depth", 0)
    _bypass_tls.depth = prev + 1
    try:
        yield
    finally:
        _bypass_tls.depth = prev


def _collect_code_objects_from_code(
    root_code: types.CodeType,
    expected_file: str,
    out: set[types.CodeType],
) -> None:
    stack = [root_code]
    while stack:
        code = stack.pop()
        if code in out:
            continue
        co_file = code.co_filename or ""
        if co_file and not co_file.startswith("<"):
            try:
                resolved = os.path.normcase(os.path.realpath(_strip_win_extended_prefix(co_file)))
            except (OSError, ValueError):
                resolved = ""
            if resolved != expected_file:
                continue
        else:
            continue
        out.add(code)
        for const in getattr(code, "co_consts", ()):
            if isinstance(const, types.CodeType) and const not in out:
                stack.append(const)


def _collect_module_code_objects(mod: types.ModuleType, expected_file: str) -> frozenset[types.CodeType]:
    out: set[types.CodeType] = set()
    mod_name = getattr(mod, "__name__", "")
    visited: set[int] = set()
    queue: list[Any] = list(vars(mod).values())

    while queue:
        obj = queue.pop()
        if obj is None:
            continue
        obj_id = id(obj)
        if obj_id in visited:
            continue
        visited.add(obj_id)

        if isinstance(obj, types.CodeType):
            _collect_code_objects_from_code(obj, expected_file, out)
        elif isinstance(obj, types.FunctionType):
            _collect_code_objects_from_code(obj.__code__, expected_file, out)
            wrapped = getattr(obj, "__wrapped__", None)
            if wrapped is not None:
                queue.append(wrapped)
        elif isinstance(obj, (types.MethodType, classmethod, staticmethod)):
            func = getattr(obj, "__func__", None)
            if func is not None:
                queue.append(func)
        elif isinstance(obj, property):
            if obj.fget is not None:
                queue.append(obj.fget)
            if obj.fset is not None:
                queue.append(obj.fset)
            if obj.fdel is not None:
                queue.append(obj.fdel)
        elif isinstance(obj, functools.cached_property):
            queue.append(obj.func)
        elif isinstance(obj, type):
            if getattr(obj, "__module__", None) == mod_name:
                try:
                    queue.extend(obj.__dict__.values())
                except Exception:
                    pass
        else:
            # Handle decorators/descriptors such as lru_cache wrappers or custom descriptors
            wrapped = getattr(obj, "__wrapped__", None)
            if wrapped is not None:
                queue.append(wrapped)
            code = getattr(obj, "__code__", None)
            if isinstance(code, types.CodeType):
                _collect_code_objects_from_code(code, expected_file, out)
            func = getattr(obj, "__func__", None)
            if func is not None:
                queue.append(func)
            desc_func = getattr(obj, "func", None)
            if isinstance(desc_func, (types.FunctionType, types.CodeType)):
                queue.append(desc_func)

    return frozenset(out)


def _find_loaded_module_for_file(resolved_file: str) -> types.ModuleType | None:
    preferred_name = _TRUSTED_CORE_FILE_TO_MOD.get(resolved_file)
    if preferred_name:
        mod = sys.modules.get(preferred_name)
        if mod is not None:
            return mod
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        mod_file = getattr(mod, "__file__", None)
        if not isinstance(mod_file, str) or not mod_file:
            continue
        try:
            mod_resolved = os.path.normcase(os.path.realpath(_strip_win_extended_prefix(mod_file)))
        except (OSError, ValueError):
            continue
        if mod_resolved == resolved_file:
            return mod
    return None


def _get_trusted_code_objects_for_file(resolved_file: str) -> frozenset[types.CodeType]:
    mod = _find_loaded_module_for_file(resolved_file)
    if mod is None:
        return frozenset()
    cache_key = (resolved_file, id(mod))
    with _TRUSTED_CODE_CACHE_LOCK:
        cached = _TRUSTED_CODE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    collected = _collect_module_code_objects(mod, resolved_file)
    spec = getattr(mod, "__spec__", None)
    if not getattr(spec, "_initializing", False):
        with _TRUSTED_CODE_CACHE_LOCK:
            _TRUSTED_CODE_CACHE[cache_key] = collected
    return collected


def _is_vfs_guard_frame(frame: Any) -> bool:
    raw_filename = frame.f_code.co_filename or ""
    if not raw_filename or raw_filename.startswith("<"):
        return False
    try:
        resolved = os.path.normcase(os.path.realpath(_strip_win_extended_prefix(raw_filename)))
    except (OSError, ValueError):
        return False
    if resolved != _VFS_GUARD_FILE:
        return False
    return frame.f_code in _get_trusted_code_objects_for_file(_VFS_GUARD_FILE)


def _is_trusted_core_frame(frame: Any) -> bool:
    raw_filename = frame.f_code.co_filename or ""
    if not _is_trusted_core_file(raw_filename):
        return False
    try:
        resolved = os.path.normcase(os.path.realpath(_strip_win_extended_prefix(raw_filename)))
    except (OSError, ValueError):
        return False
    return frame.f_code in _get_trusted_code_objects_for_file(resolved)


def _is_direct_internal_or_core_caller(skip_depth: int = 3) -> bool:
    try:
        frame = sys._getframe(skip_depth)
    except ValueError:
        return False
    depth = 0
    while frame is not None and depth < 16:
        depth += 1
        raw_filename = frame.f_code.co_filename or ""
        norm_slash = _norm_slashes(raw_filename).lower()
        if norm_slash.endswith("/contextlib.py"):
            frame = frame.f_back
            continue
        if _is_vfs_guard_frame(frame) or _is_trusted_core_frame(frame):
            return True
        return False
    return False


def _deny_if_plugin_control_call(api_name: str, *, allow_internal: bool = False) -> None:
    if not vfs_guard.active:
        return
    if allow_internal and _is_direct_internal_or_core_caller(3):
        return
    caller = inspect_caller(2)
    if caller.is_trusted_core:
        return
    if caller.plugin_name is not None:
        vfs_guard._record_audit(
            api_name,
            (),
            caller,
            True,
            "denied_control_api",
            f"Blocked custom node call to {api_name}()",
            warn=True,
        )
        raise PermissionError(f"Safe-VFS denied custom node call to {api_name}()")


@contextmanager
def vfs_guard_bypass() -> Iterator[None]:
    """Thread-local re-entrancy bypass context for internal Safe-ComfyUI & hook I/O."""
    _deny_if_plugin_control_call("vfs_guard_bypass", allow_internal=True)
    prev = getattr(_bypass_tls, "depth", 0)
    _bypass_tls.depth = prev + 1
    try:
        yield
    finally:
        _bypass_tls.depth = prev


def _is_bypassed() -> bool:
    return getattr(_bypass_tls, "depth", 0) > 0


def _fspath_str(path: Any) -> str:
    return os.fsdecode(os.fspath(path))


def _strip_win_extended_prefix(p: str) -> str:
    if p[:8].lower() == "\\\\?\\unc\\":
        return "\\\\" + p[8:]
    if p.startswith("\\\\?\\"):
        return p[4:]
    return p


def _normalize_path(path: os.PathLike | str | bytes) -> str:
    p = _strip_win_extended_prefix(_fspath_str(path))
    abs_p = os.path.abspath(p)
    try:
        if _ORIG_OS_PATH_EXISTS(abs_p):
            resolved = os.path.realpath(abs_p)
        else:
            tail: list[str] = []
            cur = abs_p
            while cur:
                parent, name = os.path.split(cur)
                if not name or parent == cur:
                    break
                tail.append(name)
                cur = parent
                if _ORIG_OS_PATH_EXISTS(cur):
                    break
            real_cur = os.path.realpath(cur) if cur else abs_p
            resolved = os.path.join(real_cur, *reversed(tail)) if tail else real_cur
    except (OSError, ValueError):
        resolved = abs_p
    resolved = _strip_win_extended_prefix(resolved)
    return os.path.normcase(resolved)


def _norm_slashes(path: str) -> str:
    return path.replace("\\", "/")


def _is_staging_path(path: str) -> bool:
    lower = path.lower()
    return any(lower.endswith(sfx) for sfx in _STAGING_SUFFIXES)


def _is_within_dir(norm_path: str, norm_dir: str) -> bool:
    if norm_path == norm_dir:
        return True
    prefix = norm_dir if norm_dir.endswith(os.sep) else norm_dir + os.sep
    return norm_path.startswith(prefix)


def _is_valid_scfs_envelope(raw: bytes, *, verify_aead: bool = True) -> bool:
    if len(raw) < SCFS_OVERHEAD or raw[:4] != SCFS_MAGIC or tuple(raw[4:7]) != SCFS_VERSION:
        return False
    if not verify_aead:
        return True
    try:
        encrypted_store.decrypt_bytes(raw)
        return True
    except Exception:
        return False


def _get_shm_dir() -> str | None:
    """Return '/dev/shm' on POSIX when present and writable, else None."""
    if os.name == "posix" and os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        return "/dev/shm"
    return None


@dataclass(frozen=True)
class CallerContext:
    plugin_name: str | None = None
    file_path: str | None = None
    class_name: str | None = None
    func_name: str | None = None
    is_trusted_core: bool = False
    _stack_frames: tuple[tuple[str | None, str | None, str | None, str | None], ...] = field(
        default=(), repr=False, compare=False
    )


@dataclass(frozen=True)
class PolicyRule:
    action: PolicyAction
    plugin: str | None = None
    file_pattern: str | None = None
    class_name: str | None = None
    path_pattern: str | None = None
    priority: int = 0

    def __post_init__(self) -> None:
        if self.action not in _VALID_ACTIONS:
            raise ValueError(f"Invalid Safe-VFS policy action: {self.action!r}")

    @property
    def specificity(self) -> int:
        return (
            (8 if self.class_name is not None else 0)
            + (4 if self.file_pattern is not None else 0)
            + (2 if self.plugin is not None else 0)
            + (1 if self.path_pattern is not None else 0)
        )


@dataclass(frozen=True)
class AuditRecord:
    timestamp: float
    event: str
    target_paths: tuple[str, ...]
    caller: CallerContext
    controlled: bool
    action_taken: str
    reason: str


def _extract_class_name(frame: Any) -> str | None:
    try:
        self_obj = frame.f_locals.get("self")
        if self_obj is not None:
            return type(self_obj).__name__
    except Exception:
        pass
    try:
        cls_obj = frame.f_locals.get("cls")
        if isinstance(cls_obj, type):
            return cls_obj.__name__
    except Exception:
        pass
    return None


def _is_skipped_frame(norm_file_slash: str) -> bool:
    lower = norm_file_slash.lower()
    if any(lower.endswith(sfx) for sfx in _SKIP_FRAME_SUFFIXES):
        return True
    if any(part in lower for part in _SKIP_FRAME_PARTS):
        return True
    if lower.startswith("<frozen importlib"):
        return True
    return False


@functools.lru_cache(maxsize=512)
def _is_trusted_core_file(raw_filename: str) -> bool:
    if not raw_filename or raw_filename.startswith("<"):
        return False
    norm_slash = _norm_slashes(raw_filename).lower()
    if "custom_nodes" in norm_slash:
        return False
    try:
        resolved = os.path.normcase(os.path.realpath(_strip_win_extended_prefix(raw_filename)))
    except OSError:
        return False
    return resolved in _TRUSTED_CORE_FILES


def _extract_plugin_from_filename(norm_file_slash: str) -> str | None:
    m = _CUSTOM_NODE_RE.search(norm_file_slash)
    if not m:
        return None
    candidate = m.group(1)
    if not candidate or candidate == "__pycache__":
        return None
    has_subpath = bool(m.group(2))
    if not has_subpath and candidate.lower().endswith(".py"):
        return candidate[:-3]
    return candidate


def inspect_caller(skip_depth: int = 1) -> CallerContext:
    """Inspect Python call stack via sys._getframe without triggering file I/O."""
    try:
        frame = sys._getframe(skip_depth)
    except ValueError:
        return CallerContext()

    first_app: tuple[str | None, str | None, str | None] | None = None
    first_custom: tuple[str, str | None, str | None, str | None] | None = None
    trusted_core = False
    collected: list[tuple[str | None, str | None, str | None, str | None]] = []

    depth = 0
    while frame is not None and depth < 96:
        depth += 1
        raw_filename = frame.f_code.co_filename or ""
        norm_slash = _norm_slashes(raw_filename)
        lower_slash = norm_slash.lower()

        if _is_skipped_frame(norm_slash):
            frame = frame.f_back
            continue

        if _is_trusted_core_frame(frame):
            if first_app is None and first_custom is None:
                return CallerContext(
                    plugin_name=None,
                    file_path=norm_slash,
                    class_name=_extract_class_name(frame),
                    func_name=frame.f_code.co_name,
                    is_trusted_core=True,
                )
            frame = frame.f_back
            continue

        plugin_name = _extract_plugin_from_filename(norm_slash)
        cls_name = _extract_class_name(frame)
        func_name = frame.f_code.co_name

        if not any(part in lower_slash for part in _TEST_FRAMEWORK_PARTS):
            collected.append((plugin_name, norm_slash, cls_name, func_name))

        if first_app is None:
            first_app = (norm_slash, cls_name, func_name)
        if plugin_name is not None and first_custom is None:
            first_custom = (plugin_name, norm_slash, cls_name, func_name)

        frame = frame.f_back

    if first_custom is not None:
        return CallerContext(
            plugin_name=first_custom[0],
            file_path=first_custom[1],
            class_name=first_custom[2],
            func_name=first_custom[3],
            is_trusted_core=False,
            _stack_frames=tuple(collected),
        )
    if not trusted_core:
        inherited: CallerContext | None = getattr(_inherited_caller_tls, "caller", None)
        if inherited is not None and inherited.plugin_name is not None:
            return CallerContext(
                plugin_name=inherited.plugin_name,
                file_path=inherited.file_path,
                class_name=inherited.class_name,
                func_name=inherited.func_name,
                is_trusted_core=False,
                _stack_frames=tuple(collected) + inherited._stack_frames,
            )
    if first_app is not None:
        return CallerContext(
            plugin_name=None,
            file_path=first_app[0],
            class_name=first_app[1],
            func_name=first_app[2],
            is_trusted_core=trusted_core,
            _stack_frames=tuple(collected),
        )
    return CallerContext(is_trusted_core=trusted_core)


def _match_wildcard_or_eq(pattern: str, value: str | None, *, case_insensitive: bool = True) -> bool:
    if value is None:
        return False
    p = pattern.lower() if case_insensitive else pattern
    v = value.lower() if case_insensitive else value
    if any(ch in p for ch in ("*", "?", "[")):
        return fnmatch.fnmatchcase(v, p)
    return p == v


def _match_file_pattern(pattern: str, file_path: str | None) -> bool:
    if not file_path:
        return False
    pat = _norm_slashes(pattern).lower()
    fp = _norm_slashes(file_path).lower()
    if any(ch in pat for ch in ("*", "?", "[")):
        if fnmatch.fnmatchcase(fp, pat):
            return True
        if "/" not in pat:
            return fnmatch.fnmatchcase(fp.rsplit("/", 1)[-1], pat)
        return False
    if fp == pat:
        return True
    if "/" not in pat:
        return fp.rsplit("/", 1)[-1] == pat
    return fp.endswith("/" + pat.lstrip("/")) or pat in fp


def _match_path_pattern(pattern: str, target_path: str | None) -> bool:
    if not target_path:
        return False
    pat = _norm_slashes(pattern).lower()
    tp = _norm_slashes(target_path).lower()
    if any(ch in pat for ch in ("*", "?", "[")):
        return fnmatch.fnmatchcase(tp, pat)
    return pat in tp


class PolicyTable:
    """Thread-safe ordered rule table for Safe-VFS policies."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._rules: list[tuple[int, PolicyRule]] = []
        self._seq = 0

    def add_rule(self, rule: PolicyRule) -> None:
        with self._lock:
            self._seq += 1
            self._rules.append((self._seq, rule))
            self._rules.sort(key=lambda item: (item[1].priority, item[1].specificity, item[0]), reverse=True)

    def set_rules(self, rules: Iterable[PolicyRule]) -> None:
        with self._lock:
            self._rules.clear()
            self._seq = 0
            for rule in rules:
                self.add_rule(rule)

    def clear(self) -> None:
        with self._lock:
            self._rules.clear()

    def list_rules(self) -> list[PolicyRule]:
        with self._lock:
            return [r for _, r in self._rules]

    def load_from_list(self, items: Iterable[dict[str, Any]]) -> None:
        rules: list[PolicyRule] = []
        for item in items:
            rules.append(
                PolicyRule(
                    action=item["action"],
                    plugin=item.get("plugin"),
                    file_pattern=item.get("file_pattern"),
                    class_name=item.get("class_name"),
                    path_pattern=item.get("path_pattern"),
                    priority=int(item.get("priority", 0)),
                )
            )
        self.set_rules(rules)

    def match(self, caller: CallerContext, target_path: str | None = None) -> PolicyRule | None:
        with self._lock:
            snapshot = [r for _, r in self._rules]

        for rule in snapshot:
            if rule.path_pattern is not None and not _match_path_pattern(rule.path_pattern, target_path):
                continue

            if rule.plugin is not None:
                if not _match_wildcard_or_eq(rule.plugin, caller.plugin_name):
                    # Check if any stack frame matches the plugin
                    if not any(_match_wildcard_or_eq(rule.plugin, f[0]) for f in caller._stack_frames):
                        continue

            if rule.file_pattern is not None:
                matched_file = _match_file_pattern(rule.file_pattern, caller.file_path)
                if not matched_file:
                    matched_file = any(_match_file_pattern(rule.file_pattern, f[1]) for f in caller._stack_frames)
                if not matched_file:
                    continue

            if rule.class_name is not None:
                matched_cls = _match_wildcard_or_eq(rule.class_name, caller.class_name, case_insensitive=False)
                if not matched_cls:
                    matched_cls = any(
                        _match_wildcard_or_eq(rule.class_name, f[2], case_insensitive=False)
                        for f in caller._stack_frames
                    )
                if not matched_cls:
                    continue

            return rule
        return None


def _parse_open_mode(mode: str) -> tuple[bool, bool, bool, bool, bool, bool]:
    if not isinstance(mode, str) or not mode:
        raise ValueError(f"Invalid file mode: {mode!r}")
    allowed_chars = set("rwaxbt+U")
    if not set(mode).issubset(allowed_chars):
        raise ValueError(f"invalid mode: {mode!r}")
    if "U" in mode and any(c in mode for c in ("w", "a", "x", "+")):
        raise ValueError("can't use U and writing mode at once")
    primary = [c for c in mode if c in ("r", "w", "a", "x")]
    if len(primary) != 1:
        raise ValueError("must have exactly one of create/read/write/append mode")
    if "b" in mode and "t" in mode:
        raise ValueError("can't have text and binary mode at once")
    if any(mode.count(c) > 1 for c in mode):
        raise ValueError(f"invalid mode: {mode!r}")

    plus = "+" in mode
    binary = "b" in mode
    readable = ("r" in mode) or plus
    writable = ("w" in mode) or ("a" in mode) or ("x" in mode) or plus
    append = "a" in mode
    exclusive = "x" in mode
    truncate_init = "w" in mode
    return binary, readable, writable, append, exclusive, truncate_init


class SCFSFileProxy:
    """In-memory buffered file proxy providing transparent SCFS decrypt-on-open and encrypt-on-close."""

    def __init__(
        self,
        guard: "VFSGuard",
        path: os.PathLike | str,
        mode: str = "r",
        *,
        action: PolicyAction = "encrypt",
        controlled: bool = True,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> None:
        self._guard = guard
        self._raw_name = _fspath_str(path)
        self._abs_path = os.path.abspath(self._raw_name)
        self._norm_path = _normalize_path(self._abs_path)
        self.mode = mode
        self._action: PolicyAction = action
        self._controlled = controlled
        self._closed = False
        self._dirty = False
        self._buf: io.BytesIO | None = None
        self._text: io.TextIOWrapper | None = None

        binary, readable, writable, append, exclusive, truncate_init = _parse_open_mode(mode)
        self._binary = binary
        self._readable = readable
        self._writable = writable
        self._append = append

        if writable:
            guard._acquire_active_write(self._norm_path)

        try:
            exists = guard._vfs_exists(self._abs_path)
            if exclusive:
                if exists:
                    raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), self._raw_name)
                initial = b""
                self._dirty = True
            elif truncate_init:
                initial = b""
                self._dirty = True
            elif "r" in mode:
                if not exists:
                    raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), self._raw_name)
                initial = guard._vfs_read_bytes(self._abs_path)
            else:  # 'a' or 'a+'
                if exists:
                    initial = guard._vfs_read_bytes(self._abs_path)
                else:
                    initial = b""
                    self._dirty = True

            self._buf = io.BytesIO(initial)
            if append:
                self._buf.seek(0, io.SEEK_END)
            else:
                self._buf.seek(0, io.SEEK_SET)

            if not binary:
                self._text = io.TextIOWrapper(
                    self._buf,
                    encoding=encoding or "utf-8",
                    errors=errors or "strict",
                    newline=newline,
                )
                if append:
                    self._text.seek(0, io.SEEK_END)
        except Exception:
            self._closed = True
            self._dirty = False
            if self._text is not None:
                try:
                    self._text.detach()
                except Exception:
                    pass
                self._text = None
            if self._buf is not None:
                try:
                    self._buf.close()
                except Exception:
                    pass
            if writable:
                guard._release_active_write(self._norm_path)
            raise

    @property
    def name(self) -> str:
        return self._raw_name

    @property
    def buffer(self) -> io.BytesIO:
        return self._buf  # type: ignore[return-value]

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def encoding(self) -> str | None:
        return self._text.encoding if self._text is not None else None

    @property
    def errors(self) -> str | None:
        return self._text.errors if self._text is not None else None

    def _ensure_open(self) -> None:
        if self._closed:
            raise ValueError("I/O operation on closed file.")

    def _ensure_readable(self) -> None:
        self._ensure_open()
        if not self._readable:
            raise io.UnsupportedOperation("not readable")

    def _ensure_writable(self) -> None:
        self._ensure_open()
        if not self._writable:
            raise io.UnsupportedOperation("not writable")

    def readable(self) -> bool:
        return not self._closed and self._readable

    def writable(self) -> bool:
        return not self._closed and self._writable

    def seekable(self) -> bool:
        return not self._closed

    def isatty(self) -> bool:
        self._ensure_open()
        return False

    def fileno(self) -> int:
        raise io.UnsupportedOperation("SCFSFileProxy has no OS file descriptor")

    def read(self, size: int | None = -1) -> bytes | str:
        self._ensure_readable()
        if self._text is not None:
            return self._text.read(size)
        return self._buf.read(size)

    def readline(self, size: int | None = -1) -> bytes | str:
        self._ensure_readable()
        if self._text is not None:
            return self._text.readline(size if size is not None else -1)
        return self._buf.readline(size if size is not None else -1)

    def readlines(self, hint: int = -1) -> list[Any]:
        self._ensure_readable()
        if self._text is not None:
            return self._text.readlines(hint)
        return self._buf.readlines(hint)

    def readinto(self, b: Any) -> int:
        self._ensure_readable()
        if not self._binary:
            raise io.UnsupportedOperation("readinto() requires binary mode")
        return self._buf.readinto(b)

    def write(self, data: Any) -> int:
        self._ensure_writable()
        if self._append:
            if self._text is not None:
                self._text.seek(0, io.SEEK_END)
            else:
                self._buf.seek(0, io.SEEK_END)
        self._dirty = True
        if self._text is not None:
            return self._text.write(data)
        return self._buf.write(data)

    def writelines(self, lines: Iterable[Any]) -> None:
        self._ensure_writable()
        if self._append:
            if self._text is not None:
                self._text.seek(0, io.SEEK_END)
            else:
                self._buf.seek(0, io.SEEK_END)
        self._dirty = True
        if self._text is not None:
            self._text.writelines(lines)
        else:
            self._buf.writelines(lines)

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self._ensure_open()
        if self._text is not None:
            return self._text.seek(offset, whence)
        return self._buf.seek(offset, whence)

    def tell(self) -> int:
        self._ensure_open()
        if self._text is not None:
            return self._text.tell()
        return self._buf.tell()

    def truncate(self, size: int | None = None) -> int:
        self._ensure_writable()
        self._dirty = True
        if self._text is not None:
            return self._text.truncate(size)
        return self._buf.truncate(size)

    def _commit_bytes(self, raw: bytes) -> None:
        if _is_valid_scfs_envelope(raw, verify_aead=True):
            # Prevent double SCFS wrapping if caller passed an existing valid SCFS envelope.
            if self._action == "memory_only":
                try:
                    plain = encrypted_store.decrypt_bytes(raw)
                except Exception:
                    plain = raw
                if self._controlled:
                    with _internal_bypass():
                        encrypted_store.write_bytes(self._abs_path, plain, force_memory=True)
                else:
                    self._guard._set_mem_vfs(self._abs_path, plain)
                return
            if self._controlled and self._action == "encrypt":
                self._guard.unregister_allowed_plaintext(self._abs_path)
            with _internal_bypass():
                if encrypted_store._is_memory_path_locked(self._norm_path):
                    try:
                        plain = encrypted_store.decrypt_bytes(raw)
                    except Exception:
                        plain = raw
                    encrypted_store.write_bytes(self._abs_path, plain)
                else:
                    self._guard._atomic_write_raw_disk(self._abs_path, raw)
            return

        self._guard._vfs_write_bytes(
            self._abs_path,
            raw,
            action=self._action,
            controlled=self._controlled,
        )

    def flush(self) -> None:
        self._ensure_open()
        if self._text is not None:
            self._text.flush()
        if self._writable and self._dirty:
            self._commit_bytes(self._buf.getvalue())
            self._dirty = False

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self._text is not None and not self._text.closed:
                self._text.flush()
            raw = self._buf.getvalue()
            if self._writable and self._dirty:
                self._commit_bytes(raw)
        finally:
            self._closed = True
            if self._writable:
                self._guard._release_active_write(self._norm_path)
            if self._text is not None:
                try:
                    self._text.detach()
                except Exception:
                    pass
            try:
                self._buf.close()
            except Exception:
                pass

    def __iter__(self) -> Iterator[Any]:
        self._ensure_readable()
        return self

    def __next__(self) -> Any:
        self._ensure_readable()
        if self._text is not None:
            return next(self._text)
        line = self._buf.readline()
        if not line:
            raise StopIteration
        return line

    def __enter__(self) -> "SCFSFileProxy":
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            if not getattr(self, "_closed", True):
                self.close()
        except Exception:
            pass


class DirectorySentinel:
    """Zero-dependency stdlib background daemon encrypting unencrypted files in output/ and temp/."""

    def __init__(
        self,
        dirs_provider: Callable[[], Iterable[os.PathLike | str]],
        *,
        poll_interval: float = 0.5,
        settle_seconds: float = 1.0,
        is_active_write: Callable[[str], bool] | None = None,
        is_allowed_plaintext: Callable[[str], bool] | None = None,
        is_tls_path: Callable[[str], bool] | None = None,
        is_internal_staging: Callable[[str], bool] | None = None,
    ) -> None:
        self._dirs_provider = dirs_provider
        self.poll_interval = max(0.05, float(poll_interval))
        self.settle_seconds = max(0.0, float(settle_seconds))
        self._is_active_write = is_active_write or (lambda _p: False)
        self._is_allowed_plaintext = is_allowed_plaintext or (lambda _p: False)
        self._is_tls_path = is_tls_path or (lambda _p: False)
        self._is_internal_staging = is_internal_staging or (lambda _p: False)
        self._own_staging: set[str] = set()
        self._own_staging_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def _is_own_staging(self, norm_path: str) -> bool:
        with self._own_staging_lock:
            return norm_path in self._own_staging

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="SafeComfyUI-DirectorySentinel",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        _deny_if_plugin_control_call("DirectorySentinel.stop", allow_internal=True)
        with self._lock:
            th = self._thread
            self._stop_event.set()
        if th is not None and th.is_alive():
            th.join(timeout=timeout)
        with self._lock:
            self._thread = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.scan_once(force=False)
            except Exception as exc:
                logger.debug("DirectorySentinel scan error: %s", exc)
            self._stop_event.wait(self.poll_interval)

    def scan_once(self, *, force: bool = False) -> int:
        """Scan configured output/temp directories and encrypt plaintext files to SCFS."""
        encrypted_count = 0
        seen_dirs: set[str] = set()
        raw_dirs = list(self._dirs_provider() or ())
        for d in raw_dirs:
            if not d:
                continue
            abs_dir = os.path.abspath(_fspath_str(d))
            norm_dir = _normalize_path(abs_dir)
            if norm_dir in seen_dirs:
                continue
            seen_dirs.add(norm_dir)
            if not os.path.isdir(abs_dir):
                continue
            encrypted_count += self._scan_dir(abs_dir, force=force)
        return encrypted_count

    def _scan_dir(self, root_dir: str, *, force: bool) -> int:
        count = 0
        stack = [root_dir]
        now = time.time()
        while stack:
            current = stack.pop()
            try:
                with os.scandir(current) as it:
                    entries = list(it)
            except OSError:
                continue

            for entry in entries:
                try:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        continue
                except OSError:
                    continue

                path = entry.path
                norm = _normalize_path(path)
                if self._is_own_staging(norm) or self._is_internal_staging(norm):
                    continue
                if self._is_tls_path(norm):
                    continue
                if self._is_active_write(norm):
                    continue
                if self._is_allowed_plaintext(norm):
                    continue

                if not force:
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if (now - st.st_mtime) < self.settle_seconds:
                        continue

                if self._encrypt_if_plaintext(path):
                    count += 1
        return count

    def _encrypt_if_plaintext(self, file_path: str) -> bool:
        abs_path = os.path.abspath(_fspath_str(file_path))
        norm = _normalize_path(abs_path)
        tmp_path: str | None = None
        tmp_norm: str | None = None
        try:
            with _internal_bypass():
                o_nofollow = getattr(os, "O_NOFOLLOW", 0)
                if o_nofollow:
                    fd = os.open(abs_path, os.O_RDONLY | o_nofollow)
                    fh_ctx = os.fdopen(fd, "rb")
                else:
                    st_check = os.lstat(abs_path)
                    if stat.S_ISLNK(st_check.st_mode):
                        return False
                    fh_ctx = open(abs_path, "rb")
                with fh_ctx as fh:
                    st_before = os.fstat(fh.fileno())
                    head = fh.read(8)
                    if head[:4] in (b"SENC", b"SCLG"):
                        return False
                    if (
                        len(head) == 8
                        and head[:4] == SCFS_MAGIC
                        and tuple(head[4:7]) == SCFS_VERSION
                        and head[7] == 0
                        and st_before.st_size >= SCFS_OVERHEAD
                    ):
                        return False
                    rest = fh.read()
                raw = head + rest
                # Re-check active/allow right before encrypting & replacing
                if self._is_active_write(norm) or self._is_allowed_plaintext(norm):
                    return False
                envelope = encrypted_store.encrypt_bytes(raw)
                tmp_path = f"{abs_path}.{uuid.uuid4().hex}.scfs.tmp"
                tmp_norm = _normalize_path(tmp_path)
                with self._own_staging_lock:
                    self._own_staging.add(tmp_norm)
                with open(tmp_path, "wb") as tfh:
                    tfh.write(envelope)
                    tfh.flush()
                # TOCTOU check right before atomic replace
                st_after = os.lstat(abs_path)
                if stat.S_ISLNK(st_after.st_mode):
                    return False
                if (st_after.st_size, st_after.st_mtime_ns) != (st_before.st_size, st_before.st_mtime_ns):
                    return False
                if self._is_active_write(norm) or self._is_allowed_plaintext(norm):
                    return False
                os.replace(tmp_path, abs_path)
                tmp_path = None
                return True
        except OSError:
            return False
        finally:
            if tmp_path is not None:
                try:
                    with _internal_bypass():
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)
                except OSError:
                    pass
            if tmp_norm is not None:
                with self._own_staging_lock:
                    self._own_staging.discard(tmp_norm)


def _split_windows_cmdline(cmdline: str) -> list[str]:
    try:
        tokens = shlex.split(cmdline, posix=False)
    except ValueError:
        tokens = cmdline.split()
    cleaned: list[str] = []
    for tok in tokens:
        if len(tok) >= 2 and ((tok[0] == '"' and tok[-1] == '"') or (tok[0] == "'" and tok[-1] == "'")):
            cleaned.append(tok[1:-1])
        else:
            cleaned.append(tok)
    return cleaned


def _parse_popen_audit_tokens(executable: Any, cmd_args: Any) -> list[str]:
    tokens: list[str] = []
    if executable is not None:
        try:
            tokens.append(_fspath_str(executable))
        except TypeError:
            tokens.append(os.fsdecode(executable) if isinstance(executable, (bytes, bytearray)) else str(executable))
    if isinstance(cmd_args, (list, tuple)):
        for item in cmd_args:
            try:
                tokens.append(_fspath_str(item))
            except TypeError:
                tokens.append(os.fsdecode(item) if isinstance(item, (bytes, bytearray)) else str(item))
    elif isinstance(cmd_args, (bytes, bytearray)):
        tokens.extend(_split_windows_cmdline(os.fsdecode(cmd_args)))
    elif isinstance(cmd_args, str):
        tokens.extend(_split_windows_cmdline(cmd_args))
    elif cmd_args is not None:
        tokens.append(str(cmd_args))
    return tokens


def _strip_uri_scheme(item: str) -> str | None:
    lower = item.lower()
    if lower.startswith("file:///"):
        rest = item[8:]
        return rest if os.name == "nt" else "/" + rest.lstrip("/")
    if lower.startswith("file://"):
        rest = item[7:]
        if rest.lower().startswith("localhost/"):
            rest = rest[10:]
            return rest if os.name == "nt" else "/" + rest.lstrip("/")
        return rest
    if lower.startswith("file:"):
        return item[5:]
    m = _URI_SCHEME_RE.match(item)
    if m:
        scheme = m.group(1).lower()
        if len(scheme) >= 2 and scheme not in (
            "http",
            "https",
            "ftp",
            "ftps",
            "rtmp",
            "rtsp",
            "udp",
            "tcp",
            "srt",
        ):
            return m.group(2)
    return None


def _candidate_paths_from_token(tok: str, cwd_abs: str | None) -> list[str]:
    candidates: list[str] = []
    raw_items = [tok]
    stripped = tok.lstrip(">")
    if stripped != tok and stripped:
        raw_items.append(stripped)
    if "=" in tok:
        _, rhs = tok.split("=", 1)
        if rhs:
            raw_items.append(rhs)

    expanded: list[str] = []
    for item in raw_items:
        item_clean = item.strip("\"'")
        if not item_clean or item_clean == "-":
            continue
        expanded.append(item_clean)
        unschemed = _strip_uri_scheme(item_clean)
        if unschemed:
            unschemed_clean = unschemed.strip("\"'")
            if unschemed_clean and unschemed_clean != "-":
                expanded.append(unschemed_clean)

    for item_clean in expanded:
        try:
            candidates.append(_normalize_path(item_clean))
            if cwd_abs and not os.path.isabs(item_clean):
                candidates.append(_normalize_path(os.path.join(cwd_abs, item_clean)))
        except (OSError, ValueError):
            pass
    return candidates


class VFSGuard:
    """Unified Safe-ComfyUI VFS hook, audit fence, native wrapper, and sentinel controller."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._active = False
        self._audit_enabled = True
        self._policy_table = PolicyTable()
        self._controlled_dirs: list[str] = []
        self._mem_vfs: dict[str, bytes] = {}
        self._mem_vfs_names: dict[str, str] = {}
        self._active_writes: dict[str, int] = {}
        self._allowed_plaintext_paths: set[str] = set()
        self._internal_staging_paths: set[str] = set()
        self._audit_records: deque[AuditRecord] = deque(maxlen=2000)

        # Saved original references
        self._orig_builtins_open: Any = None
        self._orig_io_open: Any = None
        self._orig_path_open: Any = None
        self._orig_path_read_bytes: Any = None
        self._orig_path_write_bytes: Any = None
        self._orig_path_unlink: Any = None
        self._orig_path_rename: Any = None
        self._orig_path_replace: Any = None
        self._orig_os_remove: Any = None
        self._orig_os_unlink: Any = None
        self._orig_os_replace: Any = None
        self._orig_os_rename: Any = None
        self._orig_os_path_exists: Any = None
        self._orig_os_path_isfile: Any = None
        self._orig_os_path_isdir: Any = None
        self._orig_os_path_getsize: Any = None
        self._orig_os_listdir: Any = None
        self._orig_shutil_copy2: Any = None
        self._orig_shutil_copytree: Any = None
        self._orig_shutil_move: Any = None
        self._orig_pil_open: Any = None
        self._orig_pil_save: Any = None
        self._orig_fr_init: Any = None
        self._orig_fr_prepare: Any = None
        self._orig_popen_init: Any = None
        self._orig_import: Any = None
        self._orig_import_module: Any = None
        self._orig_thread_init: Any = None
        self._orig_thread_start: Any = None
        self._orig_thread_bootstrap_inner: Any = None
        self._orig_thread_run: Any = None
        self._orig_tpe_submit: Any = None
        self._orig_start_new_thread: Any = None

        self._wrapped_builtins_open: Any = None
        self._open_hooks_installed = False
        self._io_hooks_installed = False
        self._popen_hook_installed = False
        self._import_hook_installed = False
        self._thread_hook_installed = False
        self._native_originals: dict[tuple[str, str], tuple[Any, str, Any]] = {}

        self._sentinel = DirectorySentinel(
            self._sentinel_dirs,
            poll_interval=0.5,
            settle_seconds=1.0,
            is_active_write=self.is_active_write_path,
            is_allowed_plaintext=self.is_allowed_plaintext_path,
            is_tls_path=self._is_tls_path,
            is_internal_staging=self.is_internal_staging_path,
        )

    @property
    def active(self) -> bool:
        return self._active

    @property
    def audit_enabled(self) -> bool:
        return self._audit_enabled

    @property
    def sentinel(self) -> DirectorySentinel:
        return self._sentinel

    @property
    def policy_table(self) -> PolicyTable:
        return self._policy_table

    # --- Policy management ---

    def set_policy(self, rule: PolicyRule) -> None:
        _deny_if_plugin_control_call("VFSGuard.set_policy")
        self._policy_table.add_rule(rule)

    def add_policy(
        self,
        action: PolicyAction,
        *,
        plugin: str | None = None,
        file_pattern: str | None = None,
        class_name: str | None = None,
        path_pattern: str | None = None,
        priority: int = 0,
    ) -> PolicyRule:
        _deny_if_plugin_control_call("VFSGuard.add_policy")
        rule = PolicyRule(
            action=action,
            plugin=plugin,
            file_pattern=file_pattern,
            class_name=class_name,
            path_pattern=path_pattern,
            priority=priority,
        )
        self._policy_table.add_rule(rule)
        return rule

    def clear_policies(self) -> None:
        _deny_if_plugin_control_call("VFSGuard.clear_policies")
        self._policy_table.clear()

    def load_policies_from_dict(self, items: Iterable[dict[str, Any]]) -> None:
        _deny_if_plugin_control_call("VFSGuard.load_policies_from_dict")
        self._policy_table.load_from_list(items)

    # --- Controlled directories & exemptions ---

    def refresh_controlled_dirs(self) -> None:
        dirs: list[str] = []
        try:
            import folder_paths

            for getter in (
                folder_paths.get_output_directory,
                folder_paths.get_input_directory,
                folder_paths.get_user_directory,
                folder_paths.get_temp_directory,
                folder_paths.get_previews_directory,
            ):
                d = getter()
                if d:
                    dirs.append(_normalize_path(d))
        except Exception:
            pass

        with encrypted_store._lock:
            for d in encrypted_store._protected_dirs:
                dirs.append(d)

        dedup: list[str] = []
        for d in dirs:
            if d not in dedup:
                dedup.append(d)
        with self._lock:
            self._controlled_dirs = dedup

    def _sentinel_dirs(self) -> list[str]:
        dirs: list[str] = []
        try:
            import folder_paths

            for getter in (folder_paths.get_output_directory, folder_paths.get_temp_directory):
                d = getter()
                if d:
                    dirs.append(os.path.abspath(d))
        except Exception:
            pass
        return dirs

    def is_controlled_path(self, path: os.PathLike | str) -> bool:
        try:
            norm = _normalize_path(path)
        except (OSError, ValueError, TypeError):
            return False
        if self._is_tls_path(norm):
            return False
        with self._lock:
            dirs = list(self._controlled_dirs)
        if any(_is_within_dir(norm, d) for d in dirs):
            return True
        return encrypted_store.is_protected_path(norm)

    def _is_tls_path(self, norm_path: str) -> bool:
        tls_dirs: list[str] = []
        cfg_tls = get_config().tls_dir
        if cfg_tls:
            tls_dirs.append(_normalize_path(cfg_tls))
        try:
            import folder_paths

            tls_dirs.append(_normalize_path(folder_paths.get_system_user_directory("tls")))
        except Exception:
            pass
        return any(_is_within_dir(norm_path, td) for td in tls_dirs)

    # --- Active write & allow plaintext tracking ---

    def _acquire_active_write(self, norm_path: str) -> None:
        with self._state_lock:
            self._active_writes[norm_path] = self._active_writes.get(norm_path, 0) + 1

    def _release_active_write(self, norm_path: str) -> None:
        with self._state_lock:
            cur = self._active_writes.get(norm_path, 0)
            if cur <= 1:
                self._active_writes.pop(norm_path, None)
            else:
                self._active_writes[norm_path] = cur - 1

    def is_active_write_path(self, norm_path: str) -> bool:
        with self._state_lock:
            return self._active_writes.get(norm_path, 0) > 0

    def register_allowed_plaintext(self, path: os.PathLike | str) -> None:
        norm = _normalize_path(path)
        with self._state_lock:
            self._allowed_plaintext_paths.add(norm)

    def unregister_allowed_plaintext(self, path: os.PathLike | str) -> None:
        norm = _normalize_path(path)
        with self._state_lock:
            self._allowed_plaintext_paths.discard(norm)

    def is_allowed_plaintext_path(self, norm_path: str) -> bool:
        with self._state_lock:
            return norm_path in self._allowed_plaintext_paths

    def _register_internal_staging(self, norm_path: str) -> None:
        with self._state_lock:
            self._internal_staging_paths.add(norm_path)

    def _unregister_internal_staging(self, norm_path: str) -> None:
        with self._state_lock:
            self._internal_staging_paths.discard(norm_path)

    def register_internal_staging(self, path: os.PathLike | str) -> None:
        _deny_if_plugin_control_call("VFSGuard.register_internal_staging", allow_internal=True)
        self._register_internal_staging(_normalize_path(path))

    def unregister_internal_staging(self, path: os.PathLike | str) -> None:
        _deny_if_plugin_control_call("VFSGuard.unregister_internal_staging", allow_internal=True)
        self._unregister_internal_staging(_normalize_path(path))

    def is_internal_staging_path(self, norm_path: str) -> bool:
        with self._state_lock:
            return norm_path in self._internal_staging_paths

    # --- Virtual memory VFS & unified storage helpers ---

    def _set_mem_vfs(self, path: os.PathLike | str, data: bytes) -> None:
        abs_p = os.path.abspath(_fspath_str(path))
        norm = _normalize_path(abs_p)
        with self._lock:
            self._mem_vfs[norm] = data
            self._mem_vfs_names[norm] = os.path.basename(abs_p)

    def _get_mem_vfs(self, path: os.PathLike | str) -> bytes | None:
        norm = _normalize_path(path)
        with self._lock:
            return self._mem_vfs.get(norm)

    def _pop_mem_vfs(self, path: os.PathLike | str) -> bytes | None:
        norm = _normalize_path(path)
        with self._lock:
            self._mem_vfs_names.pop(norm, None)
            return self._mem_vfs.pop(norm, None)

    def is_in_mem_vfs(self, path: os.PathLike | str) -> bool:
        norm = _normalize_path(path)
        with self._lock:
            return norm in self._mem_vfs

    def _vfs_exists(self, path: os.PathLike | str) -> bool:
        norm = _normalize_path(path)
        with self._lock:
            if norm in self._mem_vfs:
                return True
        with _internal_bypass():
            return encrypted_store.exists(path)

    def _vfs_isfile(self, path: os.PathLike | str) -> bool:
        norm = _normalize_path(path)
        with self._lock:
            if norm in self._mem_vfs:
                return True
        with _internal_bypass():
            return encrypted_store.isfile(path)

    def _vfs_read_bytes(self, path: os.PathLike | str) -> bytes:
        norm = _normalize_path(path)
        with self._lock:
            if norm in self._mem_vfs:
                return self._mem_vfs[norm]
        with _internal_bypass():
            return encrypted_store.read_bytes(path, allow_plaintext=True)

    def _vfs_write_bytes(
        self,
        path: os.PathLike | str,
        data: bytes,
        *,
        action: PolicyAction,
        controlled: bool,
    ) -> None:
        abs_path = os.path.abspath(_fspath_str(path))
        if action == "memory_only":
            if controlled:
                with _internal_bypass():
                    encrypted_store.write_bytes(abs_path, data, force_memory=True)
            else:
                self._set_mem_vfs(abs_path, data)
            return

        if controlled and action == "encrypt":
            self.unregister_allowed_plaintext(abs_path)
        with _internal_bypass():
            encrypted_store.write_bytes(abs_path, data)

    def _vfs_remove(self, path: os.PathLike | str) -> None:
        raw_p = _fspath_str(path)
        abs_path = os.path.abspath(raw_p)
        norm = _normalize_path(abs_path)
        self.unregister_allowed_plaintext(abs_path)
        removed = False
        with self._lock:
            if norm in self._mem_vfs:
                del self._mem_vfs[norm]
                self._mem_vfs_names.pop(norm, None)
                removed = True
        with _internal_bypass():
            try:
                encrypted_store.remove(abs_path)
                removed = True
            except FileNotFoundError:
                pass
        if not removed:
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), raw_p)

    def _atomic_write_raw_disk(self, abs_path: str, raw: bytes) -> None:
        with _internal_bypass():
            parent = os.path.dirname(abs_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp_path = f"{abs_path}.{uuid.uuid4().hex}.scfs.tmp"
            tmp_norm = _normalize_path(tmp_path)
            self._register_internal_staging(tmp_norm)
            open_fn = self._orig_builtins_open or builtins.open
            replace_fn = self._orig_os_replace or os.replace
            remove_fn = self._orig_os_remove or os.remove
            try:
                with open_fn(tmp_path, "wb") as fh:
                    fh.write(raw)
                    fh.flush()
                replace_fn(tmp_path, abs_path)
            except Exception:
                try:
                    if os.path.exists(tmp_path):
                        remove_fn(tmp_path)
                except OSError:
                    pass
                raise
            finally:
                self._unregister_internal_staging(tmp_norm)

    # --- Audit logging ---

    def _record_audit(
        self,
        event: str,
        target_paths: tuple[str, ...],
        caller: CallerContext,
        controlled: bool,
        action_taken: str,
        reason: str,
        *,
        warn: bool = False,
    ) -> AuditRecord:
        rec = AuditRecord(
            timestamp=time.time(),
            event=event,
            target_paths=target_paths,
            caller=caller,
            controlled=controlled,
            action_taken=action_taken,
            reason=reason,
        )
        with self._lock:
            self._audit_records.append(rec)
        if warn:
            logger.warning(
                "Safe-VFS audit [%s] plugin=%s controlled=%s action=%s targets=%s reason=%s",
                event,
                caller.plugin_name,
                controlled,
                action_taken,
                target_paths,
                reason,
            )
        return rec

    def get_audit_records(self) -> list[AuditRecord]:
        with self._lock:
            return list(self._audit_records)

    def clear_audit_records(self) -> None:
        with self._lock:
            self._audit_records.clear()

    # --- Policy decision helper ---

    def _resolve_action(
        self,
        caller: CallerContext,
        target_path: os.PathLike | str | None,
    ) -> tuple[PolicyAction, bool]:
        if target_path is None:
            rule = self._policy_table.match(caller, None)
            if rule is not None:
                return rule.action, False
            return "allow", False

        abs_target = os.path.abspath(_fspath_str(target_path))
        norm = _normalize_path(abs_target)

        if self._is_tls_path(norm):
            if caller.is_trusted_core:
                return "allow", False
            return "deny", True

        if _is_staging_path(abs_target) and caller.is_trusted_core:
            return "allow", False

        controlled = self.is_controlled_path(abs_target)
        if caller.is_trusted_core:
            return "allow", controlled

        rule = self._policy_table.match(caller, abs_target)
        if rule is not None:
            return rule.action, controlled

        if controlled:
            return "encrypt", True
        return "allow", False

    # --- Installation & teardown ---

    def _install_thread_hook_locked(self) -> None:
        if self._thread_hook_installed:
            return
        import concurrent.futures
        import concurrent.futures.thread as _cf_thread

        tpe_worker = getattr(_cf_thread, "_worker", None)

        def _is_tpe_worker_thread(th_self: Any) -> bool:
            target = getattr(th_self, "_target", None)
            if tpe_worker is not None and target is tpe_worker:
                return True
            t_mod = getattr(target, "__module__", "")
            t_name = getattr(target, "__name__", "")
            return t_mod == "concurrent.futures.thread" and t_name == "_worker"

        self._orig_thread_init = threading.Thread.__init__
        self._orig_thread_start = threading.Thread.start
        orig_init = self._orig_thread_init
        orig_start = self._orig_thread_start
        guard = self

        def safe_thread_init(th_self, *args, **kwargs):
            orig_init(th_self, *args, **kwargs)
            if guard._active and not _is_bypassed() and not _is_tpe_worker_thread(th_self):
                caller = inspect_caller(1)
                if not caller.is_trusted_core and caller.plugin_name is not None:
                    th_self._safe_vfs_inherited_caller = caller

        def safe_thread_start(th_self):
            if guard._active and not _is_bypassed() and not _is_tpe_worker_thread(th_self):
                if getattr(th_self, "_safe_vfs_inherited_caller", None) is None:
                    caller = inspect_caller(1)
                    if not caller.is_trusted_core and caller.plugin_name is not None:
                        th_self._safe_vfs_inherited_caller = caller
            return orig_start(th_self)

        threading.Thread.__init__ = safe_thread_init
        threading.Thread.start = safe_thread_start

        if hasattr(threading.Thread, "_bootstrap_inner"):
            self._orig_thread_bootstrap_inner = threading.Thread._bootstrap_inner
            orig_bootstrap = self._orig_thread_bootstrap_inner

            def safe_bootstrap_inner(th_self):
                inherited = getattr(th_self, "_safe_vfs_inherited_caller", None)
                if inherited is None:
                    return orig_bootstrap(th_self)
                prev = getattr(_inherited_caller_tls, "caller", None)
                _inherited_caller_tls.caller = inherited
                try:
                    return orig_bootstrap(th_self)
                finally:
                    _inherited_caller_tls.caller = prev

            threading.Thread._bootstrap_inner = safe_bootstrap_inner
        else:
            self._orig_thread_run = threading.Thread.run
            orig_run = self._orig_thread_run

            def safe_thread_run(th_self):
                inherited = getattr(th_self, "_safe_vfs_inherited_caller", None)
                if inherited is None:
                    return orig_run(th_self)
                prev = getattr(_inherited_caller_tls, "caller", None)
                _inherited_caller_tls.caller = inherited
                try:
                    return orig_run(th_self)
                finally:
                    _inherited_caller_tls.caller = prev

            threading.Thread.run = safe_thread_run

        # Wrap concurrent.futures.ThreadPoolExecutor.submit for per-task caller isolation
        self._orig_tpe_submit = concurrent.futures.ThreadPoolExecutor.submit
        orig_tpe_submit = self._orig_tpe_submit

        def safe_tpe_submit(exec_self, fn, /, *args, **kwargs):
            if guard._active and not _is_bypassed():
                submit_caller = inspect_caller(1)
                if not submit_caller.is_trusted_core and submit_caller.plugin_name is not None:
                    orig_fn = fn

                    def _wrapped_task(*t_args, **t_kwargs):
                        prev = getattr(_inherited_caller_tls, "caller", None)
                        _inherited_caller_tls.caller = submit_caller
                        try:
                            return orig_fn(*t_args, **t_kwargs)
                        finally:
                            _inherited_caller_tls.caller = prev

                    return orig_tpe_submit(exec_self, _wrapped_task, *args, **kwargs)
            return orig_tpe_submit(exec_self, fn, *args, **kwargs)

        concurrent.futures.ThreadPoolExecutor.submit = safe_tpe_submit

        # Wrap low-level _thread.start_new_thread
        try:
            import _thread

            self._orig_start_new_thread = _thread.start_new_thread
            orig_start_new_thread = self._orig_start_new_thread

            def safe_start_new_thread(function, args, kwargs=None):
                if guard._active and not _is_bypassed():
                    caller = inspect_caller(1)
                    if not caller.is_trusted_core and caller.plugin_name is not None:
                        orig_fn = function

                        def _wrapped_low_level(*t_args, **t_kwargs):
                            prev = getattr(_inherited_caller_tls, "caller", None)
                            _inherited_caller_tls.caller = caller
                            try:
                                return orig_fn(*t_args, **t_kwargs)
                            finally:
                                _inherited_caller_tls.caller = prev

                        function = _wrapped_low_level
                if kwargs is None:
                    return orig_start_new_thread(function, args)
                return orig_start_new_thread(function, args, kwargs)

            _thread.start_new_thread = safe_start_new_thread
        except Exception:
            self._orig_start_new_thread = None

        self._thread_hook_installed = True

    def _uninstall_thread_hook_locked(self) -> None:
        if not self._thread_hook_installed:
            return
        if self._orig_thread_init is not None:
            threading.Thread.__init__ = self._orig_thread_init
        if self._orig_thread_start is not None:
            threading.Thread.start = self._orig_thread_start
        if self._orig_thread_bootstrap_inner is not None:
            threading.Thread._bootstrap_inner = self._orig_thread_bootstrap_inner
        if self._orig_thread_run is not None:
            threading.Thread.run = self._orig_thread_run
        if self._orig_tpe_submit is not None:
            try:
                import concurrent.futures

                concurrent.futures.ThreadPoolExecutor.submit = self._orig_tpe_submit
            except Exception:
                pass
        if self._orig_start_new_thread is not None:
            try:
                import _thread

                _thread.start_new_thread = self._orig_start_new_thread
            except Exception:
                pass
        self._thread_hook_installed = False

    def install(
        self,
        *,
        install_io_hooks: bool = True,
        install_audit_hook: bool = True,
        install_popen_hook: bool = True,
        install_native_hooks: bool = True,
        start_sentinel: bool = True,
    ) -> "VFSGuard":
        with self._lock:
            self.refresh_controlled_dirs()
            self._audit_enabled = bool(install_audit_hook)

            if not self._thread_hook_installed:
                self._install_thread_hook_locked()

            if install_io_hooks and not self._io_hooks_installed:
                self._install_io_hooks_locked()

            if install_popen_hook and not self._popen_hook_installed:
                self._install_popen_hook_locked()

            if install_audit_hook:
                self._ensure_audit_hook_registered()

            if install_native_hooks:
                if not self._import_hook_installed:
                    self._install_import_hook_locked()
                self.refresh_native_hooks()

            self._active = True

            if start_sentinel:
                self._sentinel.start()

        return self

    def uninstall(self) -> None:
        _deny_if_plugin_control_call("VFSGuard.uninstall", allow_internal=True)
        with self._lock:
            self._active = False
        # Stop sentinel outside self._lock to avoid lock-order inversion with sentinel callbacks.
        self._sentinel.stop()
        with self._lock:
            self._uninstall_native_hooks_locked()
            self._uninstall_import_hook_locked()
            self._uninstall_popen_hook_locked()
            self._uninstall_io_hooks_locked()
            self._uninstall_thread_hook_locked()

    def reset(self) -> None:
        _deny_if_plugin_control_call("VFSGuard.reset", allow_internal=True)
        self.uninstall()
        with self._lock:
            self._policy_table.clear()
            self._mem_vfs.clear()
            self._mem_vfs_names.clear()
            with self._state_lock:
                self._active_writes.clear()
                self._allowed_plaintext_paths.clear()
                self._internal_staging_paths.clear()
            self._audit_records.clear()
            self._controlled_dirs.clear()
            self._audit_enabled = True

    # --- Python I/O hooks ---

    def _install_io_hooks_locked(self) -> None:
        # Save both references BEFORE patching either (io.open is builtins.open in Python 3.12!)
        orig_builtins_open = builtins.open
        orig_io_open = io.open
        self._orig_builtins_open = orig_builtins_open
        self._orig_io_open = orig_io_open

        guard = self

        def safe_open(
            file,
            mode="r",
            buffering=-1,
            encoding=None,
            errors=None,
            newline=None,
            closefd=True,
            opener=None,
        ):
            if not guard._active or _is_bypassed() or isinstance(file, int):
                return orig_builtins_open(
                    file,
                    mode=mode,
                    buffering=buffering,
                    encoding=encoding,
                    errors=errors,
                    newline=newline,
                    closefd=closefd,
                    opener=opener,
                )

            try:
                path_str = _fspath_str(file)
            except TypeError:
                return orig_builtins_open(
                    file,
                    mode=mode,
                    buffering=buffering,
                    encoding=encoding,
                    errors=errors,
                    newline=newline,
                    closefd=closefd,
                    opener=opener,
                )

            caller = inspect_caller(1)
            action, controlled = guard._resolve_action(caller, path_str)
            is_write = any(c in mode for c in ("w", "a", "x", "+"))

            if action == "deny":
                guard._record_audit(
                    "open",
                    (os.path.abspath(path_str),),
                    caller,
                    controlled,
                    "denied",
                    "Denied by Safe-VFS policy",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS denied open({path_str!r}, {mode!r})")

            if action == "allow":
                if not controlled and guard.is_in_mem_vfs(path_str):
                    if "x" in mode:
                        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), path_str)
                    if "w" in mode:
                        guard._pop_mem_vfs(path_str)
                    else:
                        if opener is not None:
                            raise PermissionError(f"Custom opener disallowed on Safe-VFS virtual path: {path_str!r}")
                        return SCFSFileProxy(
                            guard,
                            path_str,
                            mode,
                            action="memory_only",
                            controlled=False,
                            encoding=encoding,
                            errors=errors,
                            newline=newline,
                        )
                if is_write and controlled and not caller.is_trusted_core:
                    guard.register_allowed_plaintext(path_str)
                    guard._record_audit(
                        "open",
                        (os.path.abspath(path_str),),
                        caller,
                        controlled,
                        "allow_plaintext",
                        "Explicit allow policy on controlled path",
                    )
                elif is_write and not controlled and caller.plugin_name:
                    lower_p = path_str.lower()
                    if "__pycache__" not in lower_p and not lower_p.endswith(".pyc"):
                        guard._record_audit(
                            "open",
                            (os.path.abspath(path_str),),
                            caller,
                            False,
                            "audited_write",
                            "Custom node write to non-controlled path",
                            warn=True,
                        )
                with _internal_bypass():
                    return orig_builtins_open(
                        file,
                        mode=mode,
                        buffering=buffering,
                        encoding=encoding,
                        errors=errors,
                        newline=newline,
                        closefd=closefd,
                        opener=opener,
                    )

            # action in ("encrypt", "memory_only")
            if opener is not None:
                raise PermissionError(f"Custom opener disallowed on Safe-VFS protected path: {path_str!r}")

            return SCFSFileProxy(
                guard,
                path_str,
                mode,
                action=action,
                controlled=controlled,
                encoding=encoding,
                errors=errors,
                newline=newline,
            )

        self._wrapped_builtins_open = safe_open
        builtins.open = safe_open
        io.open = safe_open
        self._open_hooks_installed = True

        # pathlib.Path hooks
        self._orig_path_open = pathlib.Path.open
        self._orig_path_read_bytes = pathlib.Path.read_bytes
        self._orig_path_write_bytes = pathlib.Path.write_bytes
        self._orig_path_unlink = pathlib.Path.unlink
        self._orig_path_rename = pathlib.Path.rename
        self._orig_path_replace = pathlib.Path.replace
        orig_path_open = self._orig_path_open
        orig_path_read_bytes = self._orig_path_read_bytes
        orig_path_write_bytes = self._orig_path_write_bytes
        orig_path_unlink = self._orig_path_unlink
        orig_path_rename = self._orig_path_rename
        orig_path_replace = self._orig_path_replace

        def safe_path_open(path_self, mode="r", buffering=-1, encoding=None, errors=None, newline=None):
            if not guard._active or _is_bypassed():
                return orig_path_open(path_self, mode, buffering, encoding, errors, newline)
            return safe_open(
                path_self,
                mode=mode,
                buffering=buffering,
                encoding=encoding,
                errors=errors,
                newline=newline,
            )

        def safe_path_read_bytes(path_self):
            if not guard._active or _is_bypassed():
                return orig_path_read_bytes(path_self)
            with safe_open(path_self, "rb") as fh:
                return fh.read()

        def safe_path_write_bytes(path_self, data):
            if not guard._active or _is_bypassed():
                return orig_path_write_bytes(path_self, data)
            view = memoryview(data)
            with safe_open(path_self, "wb") as fh:
                return fh.write(view)

        def safe_path_unlink(path_self, missing_ok=False):
            if not guard._active or _is_bypassed():
                return orig_path_unlink(path_self, missing_ok=missing_ok)
            try:
                os.unlink(path_self)
            except FileNotFoundError:
                if not missing_ok:
                    raise

        def safe_path_rename(path_self, target):
            if not guard._active or _is_bypassed():
                return orig_path_rename(path_self, target)
            os.rename(path_self, target)
            return type(path_self)(target)

        def safe_path_replace(path_self, target):
            if not guard._active or _is_bypassed():
                return orig_path_replace(path_self, target)
            os.replace(path_self, target)
            return type(path_self)(target)

        pathlib.Path.open = safe_path_open
        pathlib.Path.read_bytes = safe_path_read_bytes
        pathlib.Path.write_bytes = safe_path_write_bytes
        pathlib.Path.unlink = safe_path_unlink
        pathlib.Path.rename = safe_path_rename
        pathlib.Path.replace = safe_path_replace

        # os.path metadata & os.listdir proxies for virtual memory VFS / memory-mode encrypted_store
        self._orig_os_path_exists = os.path.exists
        self._orig_os_path_isfile = os.path.isfile
        self._orig_os_path_isdir = os.path.isdir
        self._orig_os_path_getsize = os.path.getsize
        self._orig_os_listdir = os.listdir
        orig_os_path_exists = self._orig_os_path_exists
        orig_os_path_isfile = self._orig_os_path_isfile
        orig_os_path_isdir = self._orig_os_path_isdir
        orig_os_path_getsize = self._orig_os_path_getsize
        orig_os_listdir = self._orig_os_listdir

        def safe_os_path_exists(path):
            if (
                not guard._active
                or _is_bypassed()
                or isinstance(path, int)
                or (not guard._mem_vfs and not encrypted_store._mem_blobs and not encrypted_store._mem_dirs)
            ):
                return orig_os_path_exists(path)
            try:
                path_str = _fspath_str(path)
            except TypeError:
                return orig_os_path_exists(path)
            if "\x00" in path_str:
                return False
            try:
                norm = _normalize_path(path_str)
            except ValueError:
                return False
            with guard._lock:
                if norm in guard._mem_vfs:
                    return True
            with encrypted_store._lock:
                if norm in encrypted_store._mem_blobs or norm in encrypted_store._mem_dirs:
                    return True
            with _internal_bypass():
                return orig_os_path_exists(path)

        def safe_os_path_isfile(path):
            if (
                not guard._active
                or _is_bypassed()
                or isinstance(path, int)
                or (not guard._mem_vfs and not encrypted_store._mem_blobs and not encrypted_store._mem_dirs)
            ):
                return orig_os_path_isfile(path)
            try:
                path_str = _fspath_str(path)
            except TypeError:
                return orig_os_path_isfile(path)
            if "\x00" in path_str:
                return False
            try:
                norm = _normalize_path(path_str)
            except ValueError:
                return False
            with guard._lock:
                if norm in guard._mem_vfs:
                    return True
            with encrypted_store._lock:
                if norm in encrypted_store._mem_blobs:
                    return True
                if norm in encrypted_store._mem_dirs:
                    return False
            with _internal_bypass():
                return orig_os_path_isfile(path)

        def safe_os_path_isdir(path):
            if (
                not guard._active
                or _is_bypassed()
                or isinstance(path, int)
                or (not guard._mem_vfs and not encrypted_store._mem_blobs and not encrypted_store._mem_dirs)
            ):
                return orig_os_path_isdir(path)
            try:
                path_str = _fspath_str(path)
            except TypeError:
                return orig_os_path_isdir(path)
            if "\x00" in path_str:
                return False
            try:
                norm = _normalize_path(path_str)
            except ValueError:
                return False
            with encrypted_store._lock:
                if norm in encrypted_store._mem_dirs:
                    return True
                if norm in encrypted_store._mem_blobs:
                    return False
            with guard._lock:
                if norm in guard._mem_vfs:
                    return False
            with _internal_bypass():
                return orig_os_path_isdir(path)

        def safe_os_path_getsize(path):
            if (
                not guard._active
                or _is_bypassed()
                or isinstance(path, int)
                or (not guard._mem_vfs and not encrypted_store._mem_blobs and not encrypted_store._mem_dirs)
            ):
                return orig_os_path_getsize(path)
            try:
                path_str = _fspath_str(path)
            except TypeError:
                return orig_os_path_getsize(path)
            norm = _normalize_path(path_str)
            with guard._lock:
                mem_data = guard._mem_vfs.get(norm)
                if mem_data is not None:
                    return len(mem_data)
            with encrypted_store._lock:
                mem_entry = encrypted_store._mem_blobs.get(norm)
                if mem_entry is not None:
                    return max(0, len(mem_entry[1]) - SCFS_OVERHEAD)
            with _internal_bypass():
                return orig_os_path_getsize(path)

        def safe_os_listdir(path="."):
            if (
                not guard._active
                or _is_bypassed()
                or isinstance(path, int)
                or (not guard._mem_vfs and not encrypted_store._mem_blobs and not encrypted_store._mem_dirs)
            ):
                return orig_os_listdir(path)
            try:
                raw_fs = os.fspath(path)
                is_bytes_arg = isinstance(raw_fs, bytes)
                path_str = os.fsdecode(raw_fs)
            except TypeError:
                return orig_os_listdir(path)
            norm_dir = _normalize_path(path_str)
            dir_prefix = norm_dir if norm_dir.endswith(os.sep) else norm_dir + os.sep
            virtual_seen: dict[str, str] = {}
            exists_in_mem = False

            with guard._lock:
                for p_norm in guard._mem_vfs:
                    if p_norm.startswith(dir_prefix):
                        rel = p_norm[len(dir_prefix) :]
                        if rel and os.sep not in rel:
                            virtual_seen.setdefault(rel, guard._mem_vfs_names.get(p_norm, rel))
                            exists_in_mem = True

            with encrypted_store._lock:
                if norm_dir in encrypted_store._mem_dirs:
                    exists_in_mem = True
                for p_norm, (orig_name, _, _) in encrypted_store._mem_blobs.items():
                    if p_norm.startswith(dir_prefix):
                        rel = p_norm[len(dir_prefix) :]
                        if rel and os.sep not in rel:
                            virtual_seen.setdefault(rel, orig_name)
                            exists_in_mem = True
                for sub_norm, orig_name in encrypted_store._mem_dirs.items():
                    if sub_norm.startswith(dir_prefix):
                        rel = sub_norm[len(dir_prefix) :]
                        if rel and os.sep not in rel:
                            virtual_seen.setdefault(rel, orig_name)
                            exists_in_mem = True

            if not exists_in_mem and not virtual_seen:
                with _internal_bypass():
                    return orig_os_listdir(path)

            with _internal_bypass():
                disk_exists = orig_os_path_isdir(path_str)
                if disk_exists:
                    for entry in orig_os_listdir(path_str):
                        if entry.endswith(".scfs.tmp"):
                            continue
                        virtual_seen.setdefault(os.path.normcase(entry), entry)
            names = list(virtual_seen.values())
            if is_bytes_arg:
                return [os.fsencode(n) for n in names]
            return names

        os.path.exists = safe_os_path_exists
        os.path.isfile = safe_os_path_isfile
        os.path.isdir = safe_os_path_isdir
        os.path.getsize = safe_os_path_getsize
        os.listdir = safe_os_listdir

        # os.remove / os.unlink / os.replace / os.rename
        self._orig_os_remove = os.remove
        self._orig_os_unlink = os.unlink
        self._orig_os_replace = os.replace
        self._orig_os_rename = os.rename
        orig_os_remove = self._orig_os_remove
        orig_os_unlink = self._orig_os_unlink
        orig_os_replace = self._orig_os_replace
        orig_os_rename = self._orig_os_rename

        def _make_remove_wrapper(orig_fn, ev_name: str):
            def safe_remove(path, *, dir_fd=None):
                if not guard._active or _is_bypassed():
                    return orig_fn(path, dir_fd=dir_fd)
                caller = inspect_caller(1)
                if dir_fd is not None:
                    action, controlled = guard._resolve_action(caller, None)
                    if action == "deny":
                        raise PermissionError(f"Safe-VFS denied {ev_name}")
                    with _internal_bypass():
                        return orig_fn(path, dir_fd=dir_fd)
                path_str = _fspath_str(path)
                action, controlled = guard._resolve_action(caller, path_str)
                if action == "deny":
                    guard._record_audit(
                        ev_name,
                        (os.path.abspath(path_str),),
                        caller,
                        controlled,
                        "denied",
                        f"Denied {ev_name} by policy",
                        warn=True,
                    )
                    raise PermissionError(f"Safe-VFS denied {ev_name}({path_str!r})")
                if not controlled and caller.plugin_name:
                    guard._record_audit(
                        ev_name,
                        (os.path.abspath(path_str),),
                        caller,
                        False,
                        "audited_remove",
                        "Custom node remove on non-controlled path",
                        warn=True,
                    )
                if guard.is_in_mem_vfs(path_str):
                    guard._vfs_remove(path_str)
                    return None
                if action == "memory_only" or controlled:
                    if action == "allow":
                        guard.unregister_allowed_plaintext(path_str)
                        with _internal_bypass():
                            return orig_fn(path)
                    guard._vfs_remove(path_str)
                    return None
                with _internal_bypass():
                    return orig_fn(path)

            return safe_remove

        def _make_rename_wrapper(orig_fn, ev_name: str):
            def safe_rename(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
                if not guard._active or _is_bypassed():
                    return orig_fn(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
                caller = inspect_caller(1)
                if src_dir_fd is not None or dst_dir_fd is not None:
                    action, _ = guard._resolve_action(caller, None)
                    if action == "deny":
                        raise PermissionError(f"Safe-VFS denied {ev_name}")
                    with _internal_bypass():
                        return orig_fn(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

                src_str = _fspath_str(src)
                dst_str = _fspath_str(dst)
                src_action, src_ctrl = guard._resolve_action(caller, src_str)
                dst_action, dst_ctrl = guard._resolve_action(caller, dst_str)

                if src_action == "deny" or dst_action == "deny":
                    guard._record_audit(
                        ev_name,
                        (os.path.abspath(src_str), os.path.abspath(dst_str)),
                        caller,
                        src_ctrl or dst_ctrl,
                        "denied",
                        f"Denied {ev_name} by policy",
                        warn=True,
                    )
                    raise PermissionError(f"Safe-VFS denied {ev_name}({src_str!r}, {dst_str!r})")

                # Handle directories or symlinks natively when not in virtual memory
                src_in_mem = guard.is_in_mem_vfs(src_str) or encrypted_store.is_in_memory(src_str)
                if not src_in_mem and orig_os_path_isdir(src_str) and dst_action != "memory_only" and not dst_ctrl:
                    with _internal_bypass():
                        return orig_fn(src, dst)

                if dst_action == "memory_only" or src_action == "memory_only" or dst_ctrl or src_ctrl:
                    # Explicit allow on both sides (or allow dst from non-controlled src) -> raw OS move
                    if dst_action == "allow" and (not src_ctrl or src_action == "allow") and not src_in_mem:
                        if dst_ctrl:
                            guard.register_allowed_plaintext(dst_str)
                        with _internal_bypass():
                            return orig_fn(src, dst)

                    if not guard._vfs_exists(src_str):
                        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), src_str)

                    if guard._vfs_isfile(src_str):
                        data = guard._vfs_read_bytes(src_str)
                        if dst_action == "memory_only" or (dst_ctrl and dst_action == "encrypt"):
                            guard._vfs_write_bytes(dst_str, data, action=dst_action, controlled=dst_ctrl)
                        else:
                            # Moving out of controlled/memory to non-controlled plaintext disk
                            if dst_ctrl:
                                guard.register_allowed_plaintext(dst_str)
                            guard._atomic_write_raw_disk(os.path.abspath(dst_str), data)
                        if _normalize_path(src_str) != _normalize_path(dst_str):
                            guard._vfs_remove(src_str)
                        return None

                if caller.plugin_name:
                    guard._record_audit(
                        ev_name,
                        (os.path.abspath(src_str), os.path.abspath(dst_str)),
                        caller,
                        False,
                        "audited_rename",
                        "Custom node rename on non-controlled paths",
                        warn=True,
                    )
                with _internal_bypass():
                    return orig_fn(src, dst)

            return safe_rename

        os.remove = _make_remove_wrapper(orig_os_remove, "os.remove")
        os.unlink = _make_remove_wrapper(orig_os_unlink, "os.unlink")
        os.replace = _make_rename_wrapper(orig_os_replace, "os.replace")
        os.rename = _make_rename_wrapper(orig_os_rename, "os.rename")

        # shutil.copy2 hook (prevents _winapi.CopyFile2 bypass on Windows)
        self._orig_shutil_copy2 = shutil.copy2
        orig_shutil_copy2 = self._orig_shutil_copy2

        def safe_shutil_copy2(src, dst, *, follow_symlinks=True):
            if not guard._active or _is_bypassed():
                return orig_shutil_copy2(src, dst, follow_symlinks=follow_symlinks)
            src_str = _fspath_str(src)
            dst_str = _fspath_str(dst)
            with _internal_bypass():
                dst_is_dir = orig_os_path_isdir(dst_str) or encrypted_store.isdir(dst_str)
            dst_resolved = os.path.join(dst_str, os.path.basename(src_str)) if dst_is_dir else dst_str

            caller = inspect_caller(1)
            src_action, src_ctrl = guard._resolve_action(caller, src_str)
            dst_action, dst_ctrl = guard._resolve_action(caller, dst_resolved)
            if src_action == "deny" or dst_action == "deny":
                guard._record_audit(
                    "shutil.copy2",
                    (os.path.abspath(src_str), os.path.abspath(dst_resolved)),
                    caller,
                    src_ctrl or dst_ctrl,
                    "denied",
                    "Denied shutil.copy2 by policy",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS denied shutil.copy2({src_str!r}, {dst_resolved!r})")

            src_in_mem = guard.is_in_mem_vfs(src_str) or encrypted_store.is_in_memory(src_str)
            if (
                src_in_mem
                or src_action == "memory_only"
                or dst_action == "memory_only"
                or (dst_ctrl and dst_action != "allow")
                or (src_ctrl and src_action != "allow")
            ):
                if not guard._vfs_exists(src_str):
                    raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), src_str)
                data = guard._vfs_read_bytes(src_str)
                if dst_action == "memory_only" or (dst_ctrl and dst_action == "encrypt"):
                    guard._vfs_write_bytes(dst_resolved, data, action=dst_action, controlled=dst_ctrl)
                else:
                    if dst_ctrl:
                        guard.register_allowed_plaintext(dst_resolved)
                    guard._atomic_write_raw_disk(os.path.abspath(dst_resolved), data)
                if dst_action != "memory_only" and not encrypted_store.is_in_memory(dst_resolved):
                    try:
                        with _internal_bypass():
                            shutil.copystat(src_str, dst_resolved, follow_symlinks=follow_symlinks)
                    except OSError:
                        pass
                return dst_resolved if dst_is_dir else dst

            if dst_ctrl and dst_action == "allow" and not caller.is_trusted_core:
                guard.register_allowed_plaintext(dst_resolved)
            elif not dst_ctrl and caller.plugin_name:
                guard._record_audit(
                    "shutil.copy2",
                    (os.path.abspath(src_str), os.path.abspath(dst_resolved)),
                    caller,
                    False,
                    "audited_copy2",
                    "Custom node shutil.copy2 on non-controlled paths",
                    warn=True,
                )
            with _internal_bypass():
                return orig_shutil_copy2(src, dst, follow_symlinks=follow_symlinks)

        shutil.copy2 = safe_shutil_copy2

        self._orig_shutil_copytree = shutil.copytree
        self._orig_shutil_move = shutil.move
        orig_shutil_copytree = self._orig_shutil_copytree
        orig_shutil_move = self._orig_shutil_move

        def safe_shutil_copytree(
            src,
            dst,
            symlinks=False,
            ignore=None,
            copy_function=None,
            ignore_dangling_symlinks=False,
            dirs_exist_ok=False,
        ):
            if not guard._active or _is_bypassed():
                cf = orig_shutil_copy2 if copy_function is None else copy_function
                return orig_shutil_copytree(
                    src,
                    dst,
                    symlinks=symlinks,
                    ignore=ignore,
                    copy_function=cf,
                    ignore_dangling_symlinks=ignore_dangling_symlinks,
                    dirs_exist_ok=dirs_exist_ok,
                )
            src_str = _fspath_str(src)
            dst_str = _fspath_str(dst)
            caller = inspect_caller(1)
            src_action, src_ctrl = guard._resolve_action(caller, src_str)
            dst_action, dst_ctrl = guard._resolve_action(caller, dst_str)
            if src_action == "deny" or dst_action == "deny":
                guard._record_audit(
                    "shutil.copytree",
                    (os.path.abspath(src_str), os.path.abspath(dst_str)),
                    caller,
                    src_ctrl or dst_ctrl,
                    "denied",
                    "Denied shutil.copytree by policy",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS denied shutil.copytree({src_str!r}, {dst_str!r})")

            cf = safe_shutil_copy2 if (copy_function is None or copy_function is orig_shutil_copy2) else copy_function
            return orig_shutil_copytree(
                src,
                dst,
                symlinks=symlinks,
                ignore=ignore,
                copy_function=cf,
                ignore_dangling_symlinks=ignore_dangling_symlinks,
                dirs_exist_ok=dirs_exist_ok,
            )

        def safe_shutil_move(src, dst, copy_function=None):
            if not guard._active or _is_bypassed():
                cf = orig_shutil_copy2 if copy_function is None else copy_function
                return orig_shutil_move(src, dst, copy_function=cf)
            src_str = _fspath_str(src)
            dst_str = _fspath_str(dst)
            with _internal_bypass():
                if not orig_os_path_isdir(dst_str) and encrypted_store.isdir(dst_str):
                    dst = os.path.join(dst_str, os.path.basename(src_str))
                    dst_str = _fspath_str(dst)
            caller = inspect_caller(1)
            src_action, src_ctrl = guard._resolve_action(caller, src_str)
            dst_action, dst_ctrl = guard._resolve_action(caller, dst_str)
            if src_action == "deny" or dst_action == "deny":
                guard._record_audit(
                    "shutil.move",
                    (os.path.abspath(src_str), os.path.abspath(dst_str)),
                    caller,
                    src_ctrl or dst_ctrl,
                    "denied",
                    "Denied shutil.move by policy",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS denied shutil.move({src_str!r}, {dst_str!r})")

            cf = safe_shutil_copy2 if (copy_function is None or copy_function is orig_shutil_copy2) else copy_function
            return orig_shutil_move(src, dst, copy_function=cf)

        shutil.copytree = safe_shutil_copytree
        shutil.move = safe_shutil_move

        # PIL.Image.open & PIL.Image.Image.save
        self._orig_pil_open = Image.open
        self._orig_pil_save = Image.Image.save
        orig_pil_open = self._orig_pil_open
        orig_pil_save = self._orig_pil_save

        def safe_pil_open(fp, mode="r", formats=None):
            if not guard._active or _is_bypassed() or hasattr(fp, "read"):
                return orig_pil_open(fp, mode=mode, formats=formats)
            try:
                path_str = _fspath_str(fp)
            except TypeError:
                return orig_pil_open(fp, mode=mode, formats=formats)

            caller = inspect_caller(1)
            action, controlled = guard._resolve_action(caller, path_str)
            if action == "deny":
                guard._record_audit(
                    "PIL.Image.open",
                    (os.path.abspath(path_str),),
                    caller,
                    controlled,
                    "denied",
                    "Denied PIL.Image.open by policy",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS denied PIL.Image.open({path_str!r})")

            in_mem = guard.is_in_mem_vfs(path_str) or encrypted_store.is_in_memory(path_str)
            if action == "memory_only" or in_mem or (action != "allow" and (controlled or is_scfs_file(path_str))):
                if not guard._vfs_exists(path_str):
                    raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path_str)
                raw = guard._vfs_read_bytes(path_str)
                with _internal_bypass():
                    im = orig_pil_open(io.BytesIO(raw), mode=mode, formats=formats)
                    im.load()
                try:
                    im.filename = path_str
                except Exception:
                    pass
                return im

            with _internal_bypass():
                return orig_pil_open(fp, mode=mode, formats=formats)

        def safe_pil_save(img_self, fp, format=None, **params):
            if not guard._active or _is_bypassed() or hasattr(fp, "write"):
                return orig_pil_save(img_self, fp, format=format, **params)
            try:
                path_str = _fspath_str(fp)
            except TypeError:
                return orig_pil_save(img_self, fp, format=format, **params)

            caller = inspect_caller(1)
            action, controlled = guard._resolve_action(caller, path_str)
            if action == "deny":
                guard._record_audit(
                    "PIL.Image.save",
                    (os.path.abspath(path_str),),
                    caller,
                    controlled,
                    "denied",
                    "Denied PIL.Image.save by policy",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS denied PIL.Image.save({path_str!r})")

            if action == "allow":
                if controlled and not caller.is_trusted_core:
                    guard.register_allowed_plaintext(path_str)
                with _internal_bypass():
                    return orig_pil_save(img_self, fp, format=format, **params)

            fmt = format
            if fmt is None:
                if not Image.registered_extensions():
                    Image.init()
                ext = os.path.splitext(path_str)[1].lower()
                fmt = Image.registered_extensions().get(ext) or _PIL_EXT_TO_FORMAT.get(ext)
                if not fmt:
                    raise ValueError(f"unknown file extension: {ext!r}")

            save_kwargs = dict(params)
            strip = should_strip_metadata()
            fmt_upper = str(fmt).upper()
            if strip:
                save_kwargs.pop("pnginfo", None)
                save_kwargs.pop("exif", None)
                if fmt_upper == "PNG":
                    save_kwargs["pnginfo"] = None
                elif fmt_upper in ("JPEG", "JPG", "WEBP"):
                    save_kwargs["exif"] = b""

            buf = io.BytesIO()
            with _internal_bypass():
                orig_pil_save(img_self, buf, format=fmt, **save_kwargs)
            raw = buf.getvalue()
            if strip:
                raw = strip_image_metadata_bytes(raw, path_str)
            guard._vfs_write_bytes(path_str, raw, action=action, controlled=controlled)
            return None

        Image.open = safe_pil_open
        Image.Image.save = safe_pil_save

        # aiohttp.web.FileResponse hook
        self._install_fileresponse_hook_locked()
        self._io_hooks_installed = True

    def _install_fileresponse_hook_locked(self) -> None:
        from aiohttp import hdrs, web, web_fileresponse
        from aiohttp.helpers import must_be_empty_body
        from aiohttp.web_exceptions import HTTPNotFound, HTTPPartialContent, HTTPRequestRangeNotSatisfiable

        FileResponse = web_fileresponse.FileResponse
        self._orig_fr_init = FileResponse.__init__
        self._orig_fr_prepare = FileResponse.prepare
        orig_fr_init = self._orig_fr_init
        orig_fr_prepare = self._orig_fr_prepare
        guard = self

        def safe_fr_init(fr_self, path, chunk_size=web_fileresponse.DEFAULT_CHUNK_SIZE, status=200, reason=None, headers=None):
            orig_fr_init(fr_self, path, chunk_size=chunk_size, status=status, reason=reason, headers=headers)
            if not guard._active or _is_bypassed():
                fr_self._safe_vfs_ctx = None
                return
            caller = inspect_caller(1)
            action, controlled = guard._resolve_action(caller, fr_self._path)
            if action == "deny":
                guard._record_audit(
                    "aiohttp.FileResponse",
                    (os.path.abspath(_fspath_str(fr_self._path)),),
                    caller,
                    controlled,
                    "denied",
                    "Denied FileResponse by policy",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS denied FileResponse({fr_self._path!r})")
            fr_self._safe_vfs_ctx = (action, controlled)

        async def safe_fr_prepare(fr_self, request):
            if not guard._active or _is_bypassed():
                return await orig_fr_prepare(fr_self, request)

            ctx = getattr(fr_self, "_safe_vfs_ctx", None)
            if ctx is None:
                caller = inspect_caller(1)
                action, controlled = guard._resolve_action(caller, fr_self._path)
            else:
                action, controlled = ctx

            if action == "deny":
                raise PermissionError(f"Safe-VFS denied FileResponse({fr_self._path!r})")

            fr_path_str = _fspath_str(fr_self._path)
            in_mem = guard.is_in_mem_vfs(fr_path_str) or encrypted_store.is_in_memory(fr_path_str)
            needs_proxy = (
                action == "memory_only"
                or in_mem
                or (action != "allow" and (controlled or is_scfs_file(fr_path_str)))
            )
            if not needs_proxy:
                return await orig_fr_prepare(fr_self, request)

            try:
                if not guard._vfs_isfile(fr_path_str):
                    raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), fr_path_str)
                data = guard._vfs_read_bytes(fr_path_str)
            except (FileNotFoundError, IsADirectoryError, OSError):
                fr_self.set_status(HTTPNotFound.status_code)
                return await super(FileResponse, fr_self).prepare(request)

            file_size = len(data)
            status = fr_self._status
            start: int | None = None
            count = file_size

            try:
                rng = request.http_range
                start = rng.start
                end = rng.stop
            except ValueError:
                fr_self._headers[hdrs.CONTENT_RANGE] = f"bytes */{file_size}"
                fr_self.set_status(HTTPRequestRangeNotSatisfiable.status_code)
                return await super(FileResponse, fr_self).prepare(request)

            if start is not None:
                if start < 0 and end is None:
                    start += file_size
                    if start < 0:
                        start = 0
                    count = file_size - start
                else:
                    count = min(end if end is not None else file_size, file_size) - start

                if start >= file_size or count <= 0:
                    fr_self._headers[hdrs.CONTENT_RANGE] = f"bytes */{file_size}"
                    fr_self.set_status(HTTPRequestRangeNotSatisfiable.status_code)
                    return await super(FileResponse, fr_self).prepare(request)

                status = HTTPPartialContent.status_code
                fr_self.set_status(status)

            if hdrs.CONTENT_TYPE not in fr_self._headers:
                guessed, _ = mimetypes.guess_type(fr_path_str, strict=False)
                fr_self.content_type = guessed or "application/octet-stream"

            fr_self._headers[hdrs.ACCEPT_RANGES] = "bytes"
            fr_self.content_length = count
            if status == HTTPPartialContent.status_code:
                real_start = start or 0
                fr_self._headers[hdrs.CONTENT_RANGE] = f"bytes {real_start}-{real_start + count - 1}/{file_size}"

            if count == 0 or must_be_empty_body(request.method, status):
                return await super(FileResponse, fr_self).prepare(request)

            writer = await super(FileResponse, fr_self).prepare(request)
            if writer is None:
                return None

            offset = start or 0
            end_pos = offset + count
            chunk_size = max(1, int(getattr(fr_self, "_chunk_size", 262144) or 262144))
            mv = memoryview(data)
            try:
                pos = offset
                while pos < end_pos:
                    nxt = min(pos + chunk_size, end_pos)
                    await writer.write(mv[pos:nxt])
                    pos = nxt
            finally:
                mv.release()
            await writer.drain()
            await super(FileResponse, fr_self).write_eof()
            return writer

        FileResponse.__init__ = safe_fr_init
        FileResponse.prepare = safe_fr_prepare
        web.FileResponse = FileResponse

    def _uninstall_io_hooks_locked(self) -> None:
        if not self._io_hooks_installed:
            return
        if self._orig_builtins_open is not None:
            builtins.open = self._orig_builtins_open
        if self._orig_io_open is not None:
            io.open = self._orig_io_open
        if self._orig_path_open is not None:
            pathlib.Path.open = self._orig_path_open
        if self._orig_path_read_bytes is not None:
            pathlib.Path.read_bytes = self._orig_path_read_bytes
        if self._orig_path_write_bytes is not None:
            pathlib.Path.write_bytes = self._orig_path_write_bytes
        if self._orig_path_unlink is not None:
            pathlib.Path.unlink = self._orig_path_unlink
        if self._orig_path_rename is not None:
            pathlib.Path.rename = self._orig_path_rename
        if self._orig_path_replace is not None:
            pathlib.Path.replace = self._orig_path_replace
        if self._orig_os_path_exists is not None:
            os.path.exists = self._orig_os_path_exists
        if self._orig_os_path_isfile is not None:
            os.path.isfile = self._orig_os_path_isfile
        if self._orig_os_path_isdir is not None:
            os.path.isdir = self._orig_os_path_isdir
        if self._orig_os_path_getsize is not None:
            os.path.getsize = self._orig_os_path_getsize
        if self._orig_os_listdir is not None:
            os.listdir = self._orig_os_listdir
        if self._orig_os_remove is not None:
            os.remove = self._orig_os_remove
        if self._orig_os_unlink is not None:
            os.unlink = self._orig_os_unlink
        if self._orig_os_replace is not None:
            os.replace = self._orig_os_replace
        if self._orig_os_rename is not None:
            os.rename = self._orig_os_rename
        if self._orig_shutil_copy2 is not None:
            shutil.copy2 = self._orig_shutil_copy2
        if self._orig_shutil_copytree is not None:
            shutil.copytree = self._orig_shutil_copytree
        if self._orig_shutil_move is not None:
            shutil.move = self._orig_shutil_move
        if self._orig_pil_open is not None:
            Image.open = self._orig_pil_open
        if self._orig_pil_save is not None:
            Image.Image.save = self._orig_pil_save

        try:
            from aiohttp import web, web_fileresponse

            if self._orig_fr_init is not None:
                web_fileresponse.FileResponse.__init__ = self._orig_fr_init
            if self._orig_fr_prepare is not None:
                web_fileresponse.FileResponse.prepare = self._orig_fr_prepare
            web.FileResponse = web_fileresponse.FileResponse
        except Exception:
            pass

        self._wrapped_builtins_open = None
        self._open_hooks_installed = False
        self._io_hooks_installed = False

    # --- subprocess.Popen hook ---

    def _install_popen_hook_locked(self) -> None:
        import inspect

        self._orig_popen_init = subprocess.Popen.__init__
        orig_popen_init = self._orig_popen_init
        popen_sig = inspect.signature(orig_popen_init)
        guard = self

        def safe_popen_init(popen_self, *pargs, **kwargs):
            # MUST NOT enter vfs_guard_bypass() here so sys.addaudithook inspects subprocess.Popen!
            if guard._active and not _is_bypassed():
                caller = inspect_caller(1)
                rule = guard._policy_table.match(caller, None)
                if rule is not None and rule.action == "deny":
                    guard._record_audit(
                        "subprocess.Popen",
                        (),
                        caller,
                        False,
                        "denied",
                        "Denied subprocess.Popen by policy",
                        warn=True,
                    )
                    raise PermissionError("Safe-VFS denied subprocess.Popen by policy")

                shm_dir = _get_shm_dir()
                if shm_dir is not None:
                    bound = popen_sig.bind_partial(popen_self, *pargs, **kwargs)
                    orig_env = bound.arguments.get("env")
                    new_env = dict(os.environ if orig_env is None else orig_env)
                    new_env["TMPDIR"] = shm_dir
                    new_env["TEMP"] = shm_dir
                    new_env["TMP"] = shm_dir
                    bound.arguments["env"] = new_env
                    return orig_popen_init(*bound.args, **bound.kwargs)

            return orig_popen_init(popen_self, *pargs, **kwargs)

        subprocess.Popen.__init__ = safe_popen_init
        self._popen_hook_installed = True

    def _uninstall_popen_hook_locked(self) -> None:
        if not self._popen_hook_installed:
            return
        if self._orig_popen_init is not None:
            subprocess.Popen.__init__ = self._orig_popen_init
        self._popen_hook_installed = False

    # --- sys.addaudithook dispatcher ---

    def _ensure_audit_hook_registered(self) -> None:
        global _AUDIT_HOOK_REGISTERED
        with _AUDIT_LOCK:
            if _AUDIT_HOOK_REGISTERED:
                return
            sys.addaudithook(_global_audit_dispatcher)
            _AUDIT_HOOK_REGISTERED = True

    def _handle_audit_event(self, event: str, args: tuple[Any, ...]) -> None:
        if not self._active or not self._audit_enabled or _is_bypassed():
            return

        if event == "open":
            self._audit_open(args)
        elif event == "os.remove":
            self._audit_remove(args)
        elif event == "os.rename":
            self._audit_rename(args)
        elif event == "shutil.copyfile":
            self._audit_copyfile(args)
        elif event == "_winapi.CopyFile2":
            self._audit_copyfile2(args)
        elif event == "subprocess.Popen":
            self._audit_popen(args)
        elif event == "os.system":
            self._audit_os_system(args)
        elif event == "os.spawn":
            self._audit_os_spawn(args)
        elif event == "os.exec":
            self._audit_os_exec(args)
        elif event == "os.startfile":
            self._audit_os_startfile(args)
        elif event in ("os.link", "os.symlink"):
            self._audit_link_or_symlink(event, args)
        elif event == "os.truncate":
            self._audit_os_truncate(args)

    def _audit_open(self, args: tuple[Any, ...]) -> None:
        if len(args) < 3:
            return
        path_or_fd, mode, flags = args[0], args[1], args[2]
        if isinstance(path_or_fd, int) or path_or_fd is None:
            return
        try:
            path_str = _fspath_str(path_or_fd)
        except TypeError:
            return

        is_write = False
        if isinstance(mode, str):
            is_write = any(c in mode for c in ("w", "a", "x", "+"))
        elif mode is None and isinstance(flags, int):
            write_flags = (
                getattr(os, "O_WRONLY", 1)
                | getattr(os, "O_RDWR", 2)
                | getattr(os, "O_APPEND", 0)
                | getattr(os, "O_CREAT", 0)
                | getattr(os, "O_TRUNC", 0)
            )
            is_write = bool(flags & write_flags)

        caller = inspect_caller(2)
        if caller.is_trusted_core:
            return

        action, controlled = self._resolve_action(caller, path_str)
        if action == "deny":
            self._record_audit(
                "open",
                (os.path.abspath(path_str),),
                caller,
                controlled,
                "denied",
                "Audit blocked open() by policy",
                warn=True,
            )
            raise PermissionError(f"Safe-VFS audit denied open({path_str!r})")

        if is_write and controlled and action != "allow":
            if caller.plugin_name is not None or mode is None:
                self._record_audit(
                    "open",
                    (os.path.abspath(path_str),),
                    caller,
                    True,
                    "blocked_bypass_write",
                    "Blocked unproxied plaintext write to controlled directory",
                    warn=True,
                )
                raise PermissionError(
                    f"Safe-VFS audit blocked direct write to controlled path: {path_str!r}"
                )

        if is_write and caller.plugin_name is not None:
            if controlled and action == "allow":
                self.register_allowed_plaintext(path_str)
            if not controlled:
                lower_p = path_str.lower()
                if "__pycache__" not in lower_p and not lower_p.endswith(".pyc"):
                    if action == "memory_only":
                        self._record_audit(
                            "open",
                            (os.path.abspath(path_str),),
                            caller,
                            False,
                            "blocked_memory_only_bypass",
                            "Blocked unproxied write under memory_only policy",
                            warn=True,
                        )
                        raise PermissionError(
                            f"Safe-VFS audit blocked disk write under memory_only policy: {path_str!r}"
                        )
                    self._record_audit(
                        "open",
                        (os.path.abspath(path_str),),
                        caller,
                        False,
                        "audited_write",
                        "Custom node write to non-controlled path",
                        warn=True,
                    )

    def _audit_remove(self, args: tuple[Any, ...]) -> None:
        if not args or args[0] is None:
            return
        try:
            path_str = _fspath_str(args[0])
        except TypeError:
            return
        caller = inspect_caller(2)
        if caller.is_trusted_core:
            return
        action, controlled = self._resolve_action(caller, path_str)
        if action == "deny":
            self._record_audit(
                "os.remove",
                (os.path.abspath(path_str),),
                caller,
                controlled,
                "denied",
                "Audit blocked os.remove by policy",
                warn=True,
            )
            raise PermissionError(f"Safe-VFS audit denied os.remove({path_str!r})")
        if caller.plugin_name is not None:
            if controlled and action != "allow":
                self._record_audit(
                    "os.remove",
                    (os.path.abspath(path_str),),
                    caller,
                    True,
                    "blocked_bypass_remove",
                    "Blocked unproxied os.remove on controlled path",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS audit blocked direct os.remove({path_str!r})")
            if not controlled:
                self._record_audit(
                    "os.remove",
                    (os.path.abspath(path_str),),
                    caller,
                    False,
                    "audited_remove",
                    "Custom node os.remove on non-controlled path",
                    warn=True,
                )

    def _audit_rename(self, args: tuple[Any, ...]) -> None:
        if len(args) < 2:
            return
        try:
            src_str = _fspath_str(args[0])
            dst_str = _fspath_str(args[1])
        except TypeError:
            return
        caller = inspect_caller(2)
        if caller.is_trusted_core:
            return
        src_action, src_ctrl = self._resolve_action(caller, src_str)
        dst_action, dst_ctrl = self._resolve_action(caller, dst_str)
        if src_action == "deny" or dst_action == "deny":
            self._record_audit(
                "os.rename",
                (os.path.abspath(src_str), os.path.abspath(dst_str)),
                caller,
                src_ctrl or dst_ctrl,
                "denied",
                "Audit blocked os.rename by policy",
                warn=True,
            )
            raise PermissionError(f"Safe-VFS audit denied os.rename({src_str!r}, {dst_str!r})")
        if caller.plugin_name is not None:
            if (src_ctrl and src_action != "allow") or (dst_ctrl and dst_action != "allow"):
                self._record_audit(
                    "os.rename",
                    (os.path.abspath(src_str), os.path.abspath(dst_str)),
                    caller,
                    True,
                    "blocked_bypass_rename",
                    "Blocked unproxied os.rename on controlled path",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS audit blocked direct os.rename({src_str!r}, {dst_str!r})")
            self._record_audit(
                "os.rename",
                (os.path.abspath(src_str), os.path.abspath(dst_str)),
                caller,
                False,
                "audited_rename",
                "Custom node os.rename on non-controlled paths",
                warn=True,
            )

    def _audit_copyfile(self, args: tuple[Any, ...]) -> None:
        if len(args) < 2:
            return
        try:
            src_str = _fspath_str(args[0])
            dst_str = _fspath_str(args[1])
        except TypeError:
            return
        caller = inspect_caller(2)
        if caller.is_trusted_core:
            return
        src_action, src_ctrl = self._resolve_action(caller, src_str)
        dst_action, dst_ctrl = self._resolve_action(caller, dst_str)
        if src_action == "deny" or dst_action == "deny":
            self._record_audit(
                "shutil.copyfile",
                (os.path.abspath(src_str), os.path.abspath(dst_str)),
                caller,
                src_ctrl or dst_ctrl,
                "denied",
                "Audit blocked shutil.copyfile by policy",
                warn=True,
            )
            raise PermissionError(f"Safe-VFS audit denied shutil.copyfile({src_str!r}, {dst_str!r})")

        if caller.plugin_name is not None:
            open_proxy_active = (
                self._open_hooks_installed
                and self._wrapped_builtins_open is not None
                and builtins.open is self._wrapped_builtins_open
            )
            if dst_ctrl and dst_action != "allow" and not open_proxy_active:
                self._record_audit(
                    "shutil.copyfile",
                    (os.path.abspath(src_str), os.path.abspath(dst_str)),
                    caller,
                    True,
                    "blocked_bypass_copyfile",
                    "Blocked shutil.copyfile to controlled path while open proxy inactive",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS audit blocked shutil.copyfile to controlled path: {dst_str!r}")
            self._record_audit(
                "shutil.copyfile",
                (os.path.abspath(src_str), os.path.abspath(dst_str)),
                caller,
                dst_ctrl,
                "audited_copyfile",
                "Custom node shutil.copyfile",
                warn=not dst_ctrl,
            )

    def _audit_copyfile2(self, args: tuple[Any, ...]) -> None:
        if len(args) < 2:
            return
        try:
            src_str = _fspath_str(args[0])
            dst_str = _fspath_str(args[1])
        except TypeError:
            return
        caller = inspect_caller(2)
        if caller.is_trusted_core:
            return
        src_action, src_ctrl = self._resolve_action(caller, src_str)
        dst_action, dst_ctrl = self._resolve_action(caller, dst_str)
        if src_action == "deny" or dst_action == "deny":
            self._record_audit(
                "_winapi.CopyFile2",
                (os.path.abspath(src_str), os.path.abspath(dst_str)),
                caller,
                src_ctrl or dst_ctrl,
                "denied",
                "Audit blocked _winapi.CopyFile2 by policy",
                warn=True,
            )
            raise PermissionError(f"Safe-VFS audit denied _winapi.CopyFile2({src_str!r}, {dst_str!r})")

        if dst_action == "memory_only":
            self._record_audit(
                "_winapi.CopyFile2",
                (os.path.abspath(src_str), os.path.abspath(dst_str)),
                caller,
                dst_ctrl,
                "blocked_memory_only_bypass",
                "Blocked _winapi.CopyFile2 disk copy under memory_only policy",
                warn=True,
            )
            raise PermissionError(f"Safe-VFS audit blocked _winapi.CopyFile2 under memory_only: {dst_str!r}")

        if caller.plugin_name is not None:
            if dst_ctrl and dst_action != "allow":
                self._record_audit(
                    "_winapi.CopyFile2",
                    (os.path.abspath(src_str), os.path.abspath(dst_str)),
                    caller,
                    True,
                    "blocked_bypass_copyfile2",
                    "Blocked unproxied _winapi.CopyFile2 write to controlled directory",
                    warn=True,
                )
                raise PermissionError(
                    f"Safe-VFS audit blocked _winapi.CopyFile2 to controlled path: {dst_str!r}"
                )
            if dst_ctrl and dst_action == "allow":
                self.register_allowed_plaintext(dst_str)
            else:
                self._record_audit(
                    "_winapi.CopyFile2",
                    (os.path.abspath(src_str), os.path.abspath(dst_str)),
                    caller,
                    False,
                    "audited_copyfile2",
                    "Custom node _winapi.CopyFile2 on non-controlled path",
                    warn=True,
                )

    def _is_hardened_media_readonly_ffmpeg(
        self,
        caller: CallerContext,
        tokens: list[str],
        cwd_abs: str | None,
    ) -> bool:
        plugin = (caller.plugin_name or "").lower()
        if plugin not in _HARDENED_MEDIA_PLUGINS:
            return False
        if not tokens:
            return False
        exe_base = os.path.basename(tokens[0]).lower()
        if exe_base not in ("ffmpeg", "ffmpeg.exe", "ffprobe", "ffprobe.exe"):
            return False

        # Only permit controlled paths when immediately following '-i' (read-only input).
        i = 1
        while i < len(tokens):
            tok = tokens[i]
            if tok == "-i" and i + 1 < len(tokens):
                i += 2
                continue
            for cand in _candidate_paths_from_token(tok, cwd_abs):
                if self.is_controlled_path(cand):
                    return False
            i += 1
        return True

    def _scan_command_for_controlled_paths(
        self,
        tokens: list[str],
        raw_cmd_str: str,
        cwd_abs: str | None,
        *,
        shell_mode: bool = False,
    ) -> list[str]:
        matched: list[str] = []
        with self._lock:
            ctrl_dirs = list(self._controlled_dirs)
        ctrl_basenames = {
            os.path.basename(cd.rstrip("\\/")).lower()
            for cd in ctrl_dirs
            if os.path.basename(cd.rstrip("\\/"))
        } | _DEFAULT_CONTROLLED_NAMES

        is_script_or_shell = shell_mode or any(
            t.lower() in _INLINE_SCRIPT_FLAGS or ">" in t or "<" in t or "|" in t for t in tokens
        )

        # 1. Direct token path resolution
        for tok in tokens:
            for cand in _candidate_paths_from_token(tok, cwd_abs):
                if self.is_controlled_path(cand):
                    matched.append(cand)

        # 2. Full normalized controlled directory paths inside raw command string
        if is_script_or_shell or raw_cmd_str:
            cmd_norm = os.path.normcase(raw_cmd_str.replace("/", os.sep).replace("\\", os.sep))
            for cd in ctrl_dirs:
                if cd and cd in cmd_norm:
                    matched.append(cd)

        # 3. Sub-token splitting across quotes, parens, commas, whitespace, redirections
        sub_tokens = [t for t in _SCRIPT_SPLIT_RE.split(raw_cmd_str) if t]
        for st in sub_tokens:
            for cand in _candidate_paths_from_token(st, cwd_abs):
                if self.is_controlled_path(cand):
                    matched.append(cand)

            # Relative path fragments (e.g., ../output/x.txt, ../my_custom_vault/leak.txt)
            is_rel = not os.path.isabs(st) and not re.match(r"^[a-zA-Z]:[/\\]", st)
            if is_rel and ("/" in st or "\\" in st):
                segs = [s.lower() for s in re.split(r"[/\\]+", st) if s]
                if len(segs) >= 2 and any(seg in ctrl_basenames for seg in segs):
                    matched.append(st)

        # 4. Sliding window for multi-arg path construction like Path('..', 'output', 'leak.txt')
        path_builders = frozenset({"..", "path", "purepath", "posixpath", "windowspath", "join", "joinpath", "os.path.join"})
        for i in range(len(sub_tokens)):
            w_end = min(len(sub_tokens), i + 5)
            for j in range(i + 2, w_end + 1):
                joined = os.path.join(*sub_tokens[i:j])
                for cand in _candidate_paths_from_token(joined, cwd_abs):
                    if self.is_controlled_path(cand):
                        matched.append(cand)
            if is_script_or_shell and sub_tokens[i].lower() in path_builders:
                for nxt in sub_tokens[i + 1 : min(len(sub_tokens), i + 4)]:
                    nxt_rel = not os.path.isabs(nxt) and not re.match(r"^[a-zA-Z]:[/\\]", nxt)
                    if nxt_rel and nxt.lower() in ctrl_basenames:
                        matched.append(nxt)

        return matched

    @staticmethod
    def _is_shell_invocation(tokens: list[str]) -> bool:
        if not tokens:
            return False
        exe_base = os.path.basename(tokens[0]).lower()
        if exe_base in _SHELL_EXECUTABLES:
            return True
        for tok in tokens[1:4]:
            if tok.lower() in _SHELL_EXEC_FLAGS:
                return True
        return False

    def _scan_env_for_controlled_paths(self, env: Any, cwd_abs: str | None) -> list[str]:
        if not env or not isinstance(env, Mapping):
            return []
        matched: list[str] = []
        with self._lock:
            ctrl_dirs = list(self._controlled_dirs)
        for _k, v in env.items():
            if v is None:
                continue
            val_str = os.fsdecode(v) if isinstance(v, (bytes, bytearray)) else str(v)
            if not val_str:
                continue
            for cand in _candidate_paths_from_token(val_str, cwd_abs):
                if self.is_controlled_path(cand):
                    matched.append(cand)
            val_norm = os.path.normcase(val_str.replace("/", os.sep).replace("\\", os.sep))
            for cd in ctrl_dirs:
                if cd and cd in val_norm:
                    matched.append(cd)
        return matched

    def _audit_command_exec(
        self,
        event_name: str,
        tokens: list[str],
        raw_cmd_str: str,
        cwd: Any,
        caller: CallerContext,
        *,
        shell_mode: bool = False,
        env: Any = None,
    ) -> None:
        if caller.is_trusted_core:
            return

        effective_shell = shell_mode or self._is_shell_invocation(tokens)
        rule = self._policy_table.match(caller, None)
        cwd_abs = os.path.abspath(_fspath_str(cwd)) if cwd is not None else None
        cwd_controlled = bool(cwd_abs and self.is_controlled_path(cwd_abs))

        if rule is not None and rule.action == "deny":
            self._record_audit(
                event_name,
                tuple(tokens[:4]) if tokens else (raw_cmd_str[:120],),
                caller,
                cwd_controlled,
                "denied",
                f"Audit blocked {event_name} by policy",
                warn=True,
            )
            raise PermissionError(f"Safe-VFS audit denied {event_name} by policy")

        if rule is not None and rule.action == "allow":
            return

        if caller.plugin_name is None:
            for cand in ([cwd_abs] if cwd_abs else []) + [
                c for tok in tokens for c in _candidate_paths_from_token(tok, cwd_abs)
            ]:
                p_rule = self._policy_table.match(caller, cand)
                if p_rule is not None and p_rule.action == "deny":
                    self._record_audit(
                        event_name,
                        (cand,),
                        caller,
                        self.is_controlled_path(cand),
                        "denied",
                        f"Audit blocked {event_name} by path policy",
                        warn=True,
                    )
                    raise PermissionError(f"Safe-VFS audit denied {event_name}({cand!r})")
            return

        if cwd_controlled:
            self._record_audit(
                event_name,
                (cwd_abs or "",),
                caller,
                True,
                "blocked_controlled_cwd",
                f"Blocked custom node {event_name} with controlled cwd",
                warn=True,
            )
            raise PermissionError(f"Safe-VFS audit blocked {event_name} with controlled cwd: {cwd_abs!r}")

        matched_controlled_paths = self._scan_command_for_controlled_paths(
            tokens, raw_cmd_str, cwd_abs, shell_mode=effective_shell
        )
        env_controlled_paths = self._scan_env_for_controlled_paths(env, cwd_abs)
        if env_controlled_paths:
            self._record_audit(
                event_name,
                tuple(env_controlled_paths[:4]),
                caller,
                True,
                "blocked_controlled_env",
                f"Blocked custom node {event_name} passing controlled path via env",
                warn=True,
            )
            raise PermissionError(
                f"Safe-VFS audit blocked {event_name} passing controlled path in env: {env_controlled_paths[0]!r}"
            )

        if matched_controlled_paths:
            if not effective_shell and self._is_hardened_media_readonly_ffmpeg(caller, tokens, cwd_abs):
                self._record_audit(
                    event_name,
                    tuple(matched_controlled_paths[:4]),
                    caller,
                    True,
                    "allowed_hardened_media_readonly",
                    "Permitted read-only ffmpeg -i on hardened media plugin",
                )
                return

            self._record_audit(
                event_name,
                tuple(matched_controlled_paths[:4]),
                caller,
                True,
                "blocked_controlled_subprocess",
                f"Blocked custom node {event_name} targeting controlled directory",
                warn=True,
            )
            raise PermissionError(
                f"Safe-VFS audit blocked {event_name} targeting controlled path: {matched_controlled_paths[0]!r}"
            )

        self._record_audit(
            event_name,
            tuple(tokens[:4]) if tokens else (raw_cmd_str[:120],),
            caller,
            False,
            f"audited_{event_name.split('.')[-1].lower()}",
            f"Custom node {event_name} on non-controlled paths",
            warn=True,
        )

    def _audit_popen(self, args: tuple[Any, ...]) -> None:
        if len(args) < 4:
            return
        executable, cmd_args, cwd, env = args[0], args[1], args[2], args[3]
        caller = inspect_caller(2)
        tokens = _parse_popen_audit_tokens(executable, cmd_args)
        if isinstance(cmd_args, (bytes, bytearray)):
            raw_cmd_str = os.fsdecode(cmd_args)
        elif isinstance(cmd_args, str):
            raw_cmd_str = cmd_args
        else:
            raw_cmd_str = " ".join(tokens)
        shell_mode = self._is_shell_invocation(tokens)
        self._audit_command_exec(
            "subprocess.Popen",
            tokens,
            raw_cmd_str,
            cwd,
            caller,
            shell_mode=shell_mode,
            env=os.environ if env is None else env,
        )

    def _audit_os_system(self, args: tuple[Any, ...]) -> None:
        if not args or args[0] is None:
            return
        raw_cmd = args[0]
        cmd_str = os.fsdecode(raw_cmd) if isinstance(raw_cmd, (bytes, bytearray)) else str(raw_cmd)
        caller = inspect_caller(2)
        tokens = _split_windows_cmdline(cmd_str)
        self._audit_command_exec("os.system", tokens, cmd_str, None, caller, shell_mode=True, env=os.environ)

    def _audit_os_spawn(self, args: tuple[Any, ...]) -> None:
        # os.spawn audit event args: (mode, path, args, env)
        if len(args) < 3:
            return
        path, cmd_args = args[1], args[2]
        env = args[3] if len(args) > 3 else None
        caller = inspect_caller(2)
        tokens = _parse_popen_audit_tokens(path, cmd_args)
        raw_cmd_str = " ".join(tokens)
        self._audit_command_exec(
            "os.spawn",
            tokens,
            raw_cmd_str,
            None,
            caller,
            shell_mode=self._is_shell_invocation(tokens),
            env=os.environ if env is None else env,
        )

    def _audit_os_exec(self, args: tuple[Any, ...]) -> None:
        # os.exec audit event args: (path, args, env)
        if len(args) < 2:
            return
        path, cmd_args = args[0], args[1]
        env = args[2] if len(args) > 2 else None
        caller = inspect_caller(2)
        tokens = _parse_popen_audit_tokens(path, cmd_args)
        raw_cmd_str = " ".join(tokens)
        self._audit_command_exec(
            "os.exec",
            tokens,
            raw_cmd_str,
            None,
            caller,
            shell_mode=self._is_shell_invocation(tokens),
            env=os.environ if env is None else env,
        )

    def _audit_os_startfile(self, args: tuple[Any, ...]) -> None:
        if not args or args[0] is None:
            return
        try:
            path_str = _fspath_str(args[0])
        except TypeError:
            return
        caller = inspect_caller(2)
        if caller.is_trusted_core:
            return
        action, controlled = self._resolve_action(caller, path_str)
        if action == "deny":
            self._record_audit(
                "os.startfile",
                (os.path.abspath(path_str),),
                caller,
                controlled,
                "denied",
                "Audit blocked os.startfile by policy",
                warn=True,
            )
            raise PermissionError(f"Safe-VFS audit denied os.startfile({path_str!r})")
        if caller.plugin_name is not None:
            if controlled and action != "allow":
                self._record_audit(
                    "os.startfile",
                    (os.path.abspath(path_str),),
                    caller,
                    True,
                    "blocked_startfile_controlled",
                    "Blocked custom node os.startfile on controlled path",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS audit blocked os.startfile({path_str!r})")
            self._record_audit(
                "os.startfile",
                (os.path.abspath(path_str),),
                caller,
                controlled,
                "audited_startfile",
                "Custom node os.startfile",
                warn=True,
            )

    def _audit_link_or_symlink(self, event_name: str, args: tuple[Any, ...]) -> None:
        if len(args) < 2:
            return
        try:
            src_str = _fspath_str(args[0])
            dst_str = _fspath_str(args[1])
        except TypeError:
            return
        caller = inspect_caller(2)
        if caller.is_trusted_core:
            return
        src_action, src_ctrl = self._resolve_action(caller, src_str)
        dst_action, dst_ctrl = self._resolve_action(caller, dst_str)
        if src_action == "deny" or dst_action == "deny":
            self._record_audit(
                event_name,
                (os.path.abspath(src_str), os.path.abspath(dst_str)),
                caller,
                src_ctrl or dst_ctrl,
                "denied",
                f"Audit blocked {event_name} by policy",
                warn=True,
            )
            raise PermissionError(f"Safe-VFS audit denied {event_name}({src_str!r}, {dst_str!r})")
        if caller.plugin_name is not None:
            if (src_ctrl and src_action != "allow") or (dst_ctrl and dst_action != "allow"):
                self._record_audit(
                    event_name,
                    (os.path.abspath(src_str), os.path.abspath(dst_str)),
                    caller,
                    True,
                    f"blocked_bypass_{event_name.split('.')[-1]}",
                    f"Blocked custom node {event_name} involving controlled path",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS audit blocked {event_name}({src_str!r}, {dst_str!r})")
            self._record_audit(
                event_name,
                (os.path.abspath(src_str), os.path.abspath(dst_str)),
                caller,
                False,
                f"audited_{event_name.split('.')[-1]}",
                f"Custom node {event_name} on non-controlled paths",
                warn=True,
            )

    def _audit_os_truncate(self, args: tuple[Any, ...]) -> None:
        if not args or args[0] is None or isinstance(args[0], int):
            return
        try:
            path_str = _fspath_str(args[0])
        except TypeError:
            return
        caller = inspect_caller(2)
        if caller.is_trusted_core:
            return
        action, controlled = self._resolve_action(caller, path_str)
        if action == "deny":
            self._record_audit(
                "os.truncate",
                (os.path.abspath(path_str),),
                caller,
                controlled,
                "denied",
                "Audit blocked os.truncate by policy",
                warn=True,
            )
            raise PermissionError(f"Safe-VFS audit denied os.truncate({path_str!r})")
        if controlled and action != "allow":
            self._record_audit(
                "os.truncate",
                (os.path.abspath(path_str),),
                caller,
                True,
                "blocked_bypass_truncate",
                "Blocked direct os.truncate on controlled path",
                warn=True,
            )
            raise PermissionError(f"Safe-VFS audit blocked os.truncate({path_str!r})")
        if caller.plugin_name is not None:
            self._record_audit(
                "os.truncate",
                (os.path.abspath(path_str),),
                caller,
                controlled,
                "audited_truncate",
                "Custom node os.truncate",
                warn=True,
            )

    # --- Native extension post-import hook & wrappers ---

    def _install_import_hook_locked(self) -> None:
        self._orig_import = builtins.__import__
        self._orig_import_module = importlib.import_module
        orig_import = self._orig_import
        orig_import_module = self._orig_import_module
        guard = self

        def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
            mod = orig_import(name, globals, locals, fromlist, level)
            if guard._active and name:
                root = name.split(".", 1)[0]
                if root in _NATIVE_ROOTS:
                    try:
                        guard.refresh_native_hooks()
                    except Exception:
                        pass
            return mod

        def safe_import_module(name, package=None):
            mod = orig_import_module(name, package=package)
            if guard._active and name:
                resolved_name = getattr(mod, "__name__", name) or name
                root = resolved_name.lstrip(".").split(".", 1)[0]
                if root in _NATIVE_ROOTS:
                    try:
                        guard.refresh_native_hooks()
                    except Exception:
                        pass
            return mod

        builtins.__import__ = safe_import
        importlib.import_module = safe_import_module
        self._import_hook_installed = True

    def _uninstall_import_hook_locked(self) -> None:
        if not self._import_hook_installed:
            return
        if self._orig_import is not None:
            builtins.__import__ = self._orig_import
        if self._orig_import_module is not None:
            importlib.import_module = self._orig_import_module
        self._import_hook_installed = False

    def refresh_native_hooks(self) -> dict[str, bool]:
        """Wrap already-imported cv2, imageio, and torchaudio modules without eagerly importing them."""
        status = {"cv2": False, "imageio": False, "torchaudio": False}

        # 1. cv2
        cv2_mod = sys.modules.get("cv2")
        if cv2_mod is not None:
            if hasattr(cv2_mod, "imread"):
                self._wrap_cv2_imread(cv2_mod)
            if hasattr(cv2_mod, "imwrite"):
                self._wrap_cv2_imwrite(cv2_mod)
            status["cv2"] = hasattr(cv2_mod, "imread") or hasattr(cv2_mod, "imwrite")

        # 2. imageio (root, v2, v3)
        imageio_mod = sys.modules.get("imageio")
        if imageio_mod is not None:
            targets = [imageio_mod]
            for sub in ("v2", "v3"):
                sub_mod = sys.modules.get(f"imageio.{sub}") or getattr(imageio_mod, sub, None)
                if sub_mod is not None and sub_mod not in targets:
                    targets.append(sub_mod)
            any_hooked = False
            for idx, tgt in enumerate(targets):
                ns = f"imageio.{idx}"
                if hasattr(tgt, "imread"):
                    self._wrap_imageio_imread(tgt, ns)
                    any_hooked = True
                if hasattr(tgt, "imwrite"):
                    self._wrap_imageio_imwrite(tgt, ns)
                    any_hooked = True
            status["imageio"] = any_hooked

        # 3. torchaudio
        ta_mod = sys.modules.get("torchaudio")
        if ta_mod is not None:
            if hasattr(ta_mod, "save"):
                self._wrap_torchaudio_save(ta_mod)
            if hasattr(ta_mod, "load"):
                self._wrap_torchaudio_load(ta_mod)
            status["torchaudio"] = hasattr(ta_mod, "save") or hasattr(ta_mod, "load")

        return status

    def _wrap_cv2_imread(self, cv2_mod: Any) -> None:
        orig = getattr(cv2_mod, "imread", None)
        if orig is None or getattr(orig, "_safe_vfs_wrapped", False):
            return
        self._native_originals[("cv2", "imread")] = (cv2_mod, "imread", orig)
        guard = self

        def safe_cv2_imread(filename, flags=1):
            if not guard._active or _is_bypassed():
                return orig(filename, flags)
            path_str = _fspath_str(filename)
            caller = inspect_caller(1)
            action, controlled = guard._resolve_action(caller, path_str)
            if action == "deny":
                guard._record_audit(
                    "cv2.imread",
                    (os.path.abspath(path_str),),
                    caller,
                    controlled,
                    "denied",
                    "Denied cv2.imread by policy",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS denied cv2.imread({path_str!r})")

            in_mem = guard.is_in_mem_vfs(path_str) or encrypted_store.is_in_memory(path_str)
            if action == "memory_only" or in_mem or (action != "allow" and (controlled or is_scfs_file(path_str))):
                if not guard._vfs_isfile(path_str):
                    return None
                raw = guard._vfs_read_bytes(path_str)
                if hasattr(cv2_mod, "imdecode"):
                    import numpy as np

                    arr = np.frombuffer(raw, dtype=np.uint8)
                    return cv2_mod.imdecode(arr, flags)
                return orig(io.BytesIO(raw), flags)

            with _internal_bypass():
                return orig(filename, flags)

        safe_cv2_imread._safe_vfs_wrapped = True  # type: ignore[attr-defined]
        cv2_mod.imread = safe_cv2_imread

    def _wrap_cv2_imwrite(self, cv2_mod: Any) -> None:
        orig = getattr(cv2_mod, "imwrite", None)
        if orig is None or getattr(orig, "_safe_vfs_wrapped", False):
            return
        self._native_originals[("cv2", "imwrite")] = (cv2_mod, "imwrite", orig)
        guard = self

        def safe_cv2_imwrite(filename, img, params=None):
            if not guard._active or _is_bypassed():
                return orig(filename, img) if params is None else orig(filename, img, params)
            path_str = _fspath_str(filename)
            caller = inspect_caller(1)
            action, controlled = guard._resolve_action(caller, path_str)
            if action == "deny":
                guard._record_audit(
                    "cv2.imwrite",
                    (os.path.abspath(path_str),),
                    caller,
                    controlled,
                    "denied",
                    "Denied cv2.imwrite by policy",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS denied cv2.imwrite({path_str!r})")

            if action == "allow":
                if controlled and not caller.is_trusted_core:
                    guard.register_allowed_plaintext(path_str)
                elif not controlled and caller.plugin_name:
                    guard._record_audit(
                        "cv2.imwrite",
                        (os.path.abspath(path_str),),
                        caller,
                        False,
                        "audited_write",
                        "Custom node cv2.imwrite to non-controlled path",
                        warn=True,
                    )
                with _internal_bypass():
                    return orig(filename, img) if params is None else orig(filename, img, params)

            ext = os.path.splitext(path_str)[1]
            if not ext:
                raise ValueError(f"cv2.imwrite requires a file extension: {path_str!r}")
            ok, encoded = (
                cv2_mod.imencode(ext, img) if params is None else cv2_mod.imencode(ext, img, params)
            )
            if not ok:
                return False
            raw = bytes(encoded)
            guard._vfs_write_bytes(path_str, raw, action=action, controlled=controlled)
            return True

        safe_cv2_imwrite._safe_vfs_wrapped = True  # type: ignore[attr-defined]
        cv2_mod.imwrite = safe_cv2_imwrite

    def _wrap_imageio_imread(self, mod: Any, ns: str) -> None:
        orig = getattr(mod, "imread", None)
        if orig is None or getattr(orig, "_safe_vfs_wrapped", False):
            return
        self._native_originals[(ns, "imread")] = (mod, "imread", orig)
        guard = self

        def safe_imageio_imread(uri, *args, **kwargs):
            if not guard._active or _is_bypassed() or hasattr(uri, "read"):
                return orig(uri, *args, **kwargs)
            try:
                path_str = _fspath_str(uri)
            except TypeError:
                return orig(uri, *args, **kwargs)

            caller = inspect_caller(1)
            action, controlled = guard._resolve_action(caller, path_str)
            if action == "deny":
                guard._record_audit(
                    "imageio.imread",
                    (os.path.abspath(path_str),),
                    caller,
                    controlled,
                    "denied",
                    "Denied imageio.imread by policy",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS denied imageio.imread({path_str!r})")

            in_mem = guard.is_in_mem_vfs(path_str) or encrypted_store.is_in_memory(path_str)
            if action == "memory_only" or in_mem or (action != "allow" and (controlled or is_scfs_file(path_str))):
                if not guard._vfs_isfile(path_str):
                    raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path_str)
                raw = guard._vfs_read_bytes(path_str)
                buf = io.BytesIO(raw)
                ext = os.path.splitext(path_str)[1]
                call_kwargs = dict(kwargs)
                if ext and "extension" not in call_kwargs and "format" not in call_kwargs:
                    try:
                        import inspect

                        sig_params = inspect.signature(orig).parameters
                        if "extension" in sig_params:
                            call_kwargs["extension"] = ext
                        elif "format" in sig_params:
                            call_kwargs["format"] = ext.lstrip(".")
                    except Exception:
                        pass
                with _internal_bypass():
                    return orig(buf, *args, **call_kwargs)

            with _internal_bypass():
                return orig(uri, *args, **kwargs)

        safe_imageio_imread._safe_vfs_wrapped = True  # type: ignore[attr-defined]
        mod.imread = safe_imageio_imread

    def _wrap_imageio_imwrite(self, mod: Any, ns: str) -> None:
        orig = getattr(mod, "imwrite", None)
        if orig is None or getattr(orig, "_safe_vfs_wrapped", False):
            return
        self._native_originals[(ns, "imwrite")] = (mod, "imwrite", orig)
        guard = self

        def safe_imageio_imwrite(uri, image, *args, **kwargs):
            if not guard._active or _is_bypassed() or hasattr(uri, "write"):
                return orig(uri, image, *args, **kwargs)
            try:
                path_str = _fspath_str(uri)
            except TypeError:
                return orig(uri, image, *args, **kwargs)

            caller = inspect_caller(1)
            action, controlled = guard._resolve_action(caller, path_str)
            if action == "deny":
                guard._record_audit(
                    "imageio.imwrite",
                    (os.path.abspath(path_str),),
                    caller,
                    controlled,
                    "denied",
                    "Denied imageio.imwrite by policy",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS denied imageio.imwrite({path_str!r})")

            if action == "allow":
                if controlled and not caller.is_trusted_core:
                    guard.register_allowed_plaintext(path_str)
                with _internal_bypass():
                    return orig(uri, image, *args, **kwargs)

            buf = io.BytesIO()
            ext = os.path.splitext(path_str)[1]
            call_kwargs = dict(kwargs)
            if ext and "extension" not in call_kwargs and "format" not in call_kwargs and not args:
                try:
                    import inspect

                    sig_params = inspect.signature(orig).parameters
                    if "extension" in sig_params:
                        call_kwargs["extension"] = ext
                    elif "format" in sig_params:
                        call_kwargs["format"] = ext.lstrip(".")
                except Exception:
                    pass
            with _internal_bypass():
                orig(buf, image, *args, **call_kwargs)
            guard._vfs_write_bytes(path_str, buf.getvalue(), action=action, controlled=controlled)
            return None

        safe_imageio_imwrite._safe_vfs_wrapped = True  # type: ignore[attr-defined]
        mod.imwrite = safe_imageio_imwrite

    def _wrap_torchaudio_save(self, ta_mod: Any) -> None:
        orig = getattr(ta_mod, "save", None)
        if orig is None or getattr(orig, "_safe_vfs_wrapped", False):
            return
        self._native_originals[("torchaudio", "save")] = (ta_mod, "save", orig)
        guard = self

        def safe_torchaudio_save(uri, src, sample_rate, *args, **kwargs):
            if not guard._active or _is_bypassed() or hasattr(uri, "write"):
                return orig(uri, src, sample_rate, *args, **kwargs)
            try:
                path_str = _fspath_str(uri)
            except TypeError:
                return orig(uri, src, sample_rate, *args, **kwargs)

            caller = inspect_caller(1)
            action, controlled = guard._resolve_action(caller, path_str)
            if action == "deny":
                guard._record_audit(
                    "torchaudio.save",
                    (os.path.abspath(path_str),),
                    caller,
                    controlled,
                    "denied",
                    "Denied torchaudio.save by policy",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS denied torchaudio.save({path_str!r})")

            if action == "allow":
                if controlled and not caller.is_trusted_core:
                    guard.register_allowed_plaintext(path_str)
                with _internal_bypass():
                    return orig(uri, src, sample_rate, *args, **kwargs)

            buf = io.BytesIO()
            call_kwargs = dict(kwargs)
            ext = os.path.splitext(path_str)[1].lstrip(".").lower()
            if ext and "format" not in call_kwargs:
                try:
                    import inspect

                    sig = inspect.signature(orig)
                    bound = sig.bind_partial(buf, src, sample_rate, *args, **call_kwargs)
                    has_format = "format" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    )
                    if has_format and "format" not in bound.arguments:
                        call_kwargs["format"] = ext
                except Exception:
                    pass
            with _internal_bypass():
                orig(buf, src, sample_rate, *args, **call_kwargs)
            guard._vfs_write_bytes(path_str, buf.getvalue(), action=action, controlled=controlled)
            return None

        safe_torchaudio_save._safe_vfs_wrapped = True  # type: ignore[attr-defined]
        ta_mod.save = safe_torchaudio_save

    def _wrap_torchaudio_load(self, ta_mod: Any) -> None:
        orig = getattr(ta_mod, "load", None)
        if orig is None or getattr(orig, "_safe_vfs_wrapped", False):
            return
        self._native_originals[("torchaudio", "load")] = (ta_mod, "load", orig)
        guard = self

        def safe_torchaudio_load(uri, *args, **kwargs):
            if not guard._active or _is_bypassed() or hasattr(uri, "read"):
                return orig(uri, *args, **kwargs)
            try:
                path_str = _fspath_str(uri)
            except TypeError:
                return orig(uri, *args, **kwargs)

            caller = inspect_caller(1)
            action, controlled = guard._resolve_action(caller, path_str)
            if action == "deny":
                guard._record_audit(
                    "torchaudio.load",
                    (os.path.abspath(path_str),),
                    caller,
                    controlled,
                    "denied",
                    "Denied torchaudio.load by policy",
                    warn=True,
                )
                raise PermissionError(f"Safe-VFS denied torchaudio.load({path_str!r})")

            in_mem = guard.is_in_mem_vfs(path_str) or encrypted_store.is_in_memory(path_str)
            if action == "memory_only" or in_mem or (action != "allow" and (controlled or is_scfs_file(path_str))):
                if not guard._vfs_isfile(path_str):
                    raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path_str)
                raw = guard._vfs_read_bytes(path_str)
                buf = io.BytesIO(raw)
                call_kwargs = dict(kwargs)
                ext = os.path.splitext(path_str)[1].lstrip(".").lower()
                if ext and "format" not in call_kwargs:
                    try:
                        import inspect

                        sig = inspect.signature(orig)
                        bound = sig.bind_partial(buf, *args, **call_kwargs)
                        has_format = "format" in sig.parameters or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                        )
                        if has_format and "format" not in bound.arguments:
                            call_kwargs["format"] = ext
                    except Exception:
                        pass
                with _internal_bypass():
                    return orig(buf, *args, **call_kwargs)

            with _internal_bypass():
                return orig(uri, *args, **kwargs)

        safe_torchaudio_load._safe_vfs_wrapped = True  # type: ignore[attr-defined]
        ta_mod.load = safe_torchaudio_load

    def _uninstall_native_hooks_locked(self) -> None:
        for _key, (mod, attr, orig) in list(self._native_originals.items()):
            try:
                setattr(mod, attr, orig)
            except Exception:
                pass
        self._native_originals.clear()


vfs_guard = VFSGuard()


def _global_audit_dispatcher(event: str, args: tuple[Any, ...]) -> None:
    vfs_guard._handle_audit_event(event, args)


def install_vfs_guard(
    *,
    install_io_hooks: bool = True,
    install_audit_hook: bool = True,
    install_popen_hook: bool = True,
    install_native_hooks: bool = True,
    start_sentinel: bool = True,
) -> VFSGuard:
    """Install the global Safe-VFS guard hooks, audit fence, and directory sentinel."""
    return vfs_guard.install(
        install_io_hooks=install_io_hooks,
        install_audit_hook=install_audit_hook,
        install_popen_hook=install_popen_hook,
        install_native_hooks=install_native_hooks,
        start_sentinel=start_sentinel,
    )


def uninstall_vfs_guard() -> None:
    """Deactivate and uninstall all Safe-VFS Python/Native hooks and stop the sentinel."""
    _deny_if_plugin_control_call("uninstall_vfs_guard")
    vfs_guard.uninstall()


def reset_vfs_guard() -> None:
    """Uninstall hooks and clear all virtual VFS, policy, and audit state (primarily for tests)."""
    _deny_if_plugin_control_call("reset_vfs_guard")
    vfs_guard.reset()


def refresh_controlled_dirs() -> None:
    """Synchronize controlled directories from folder_paths and encrypted_store."""
    vfs_guard.refresh_controlled_dirs()


def refresh_native_hooks() -> dict[str, bool]:
    """Scan sys.modules and attach thin wrappers to cv2, imageio, and torchaudio if loaded."""
    return vfs_guard.refresh_native_hooks()


def register_internal_staging(path: os.PathLike | str) -> None:
    """Register an internal staging temp file so DirectorySentinel skips it while in flight."""
    _deny_if_plugin_control_call("register_internal_staging", allow_internal=True)
    vfs_guard._register_internal_staging(_normalize_path(path))


def unregister_internal_staging(path: os.PathLike | str) -> None:
    """Unregister a previously registered internal staging temp file."""
    _deny_if_plugin_control_call("unregister_internal_staging", allow_internal=True)
    vfs_guard._unregister_internal_staging(_normalize_path(path))


__all__ = [
    "PolicyAction",
    "PolicyRule",
    "PolicyTable",
    "CallerContext",
    "AuditRecord",
    "SCFSFileProxy",
    "DirectorySentinel",
    "VFSGuard",
    "vfs_guard",
    "install_vfs_guard",
    "uninstall_vfs_guard",
    "reset_vfs_guard",
    "refresh_controlled_dirs",
    "refresh_native_hooks",
    "register_internal_staging",
    "unregister_internal_staging",
    "vfs_guard_bypass",
    "inspect_caller",
    "_get_shm_dir",
]
