#!/usr/bin/env python3
"""Safe-ComfyUI v0.2.0 一键与目录通配符批量加解密工具。

支持：
- 模型权重 (SENC v1.0.0 反哈希对称加密，默认密码 114514)
- 产物/工作流/任意文件 (SCFS v1.0.0 ChaCha20-Poly1305)
- 加密日志文件 (SCLG v1.0.0 分帧加密日志解密)
- 单文件一键加解密、目录 + 通配符批量加解密、直接通配符路径及交互式菜单
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import os
from pathlib import Path
import sys
from typing import Iterable

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
_COMFY_DIR = _REPO_ROOT / "ComfyUI"
if _COMFY_DIR.is_dir() and str(_COMFY_DIR) not in sys.path:
    sys.path.insert(0, str(_COMFY_DIR))

import safe_comfyui
from safe_comfyui import DEFAULT_SAFE_PASSPHRASE
from safe_comfyui.encrypted_log import SCLG_MAGIC, decrypt_log_file
from safe_comfyui.encrypted_store import SCFS_MAGIC, decrypt_file_scfs, encrypt_file_scfs
from safe_comfyui.senc_weights import (
    DEFAULT_WEIGHT_PASSPHRASE,
    SENC_MAGIC,
    decrypt_weights_file,
    encrypt_weights_file,
    peek_senc_container_kind,
)

WEIGHT_EXTENSIONS = frozenset({".safetensors", ".pt", ".pth", ".ckpt", ".bin", ".gguf"})


def detect_magic(path: Path) -> str | None:
    """Detect Safe-ComfyUI container type by leading 4-byte magic."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(4)
    except OSError:
        return None
    if head == SENC_MAGIC:
        return "weight"
    if head == SCFS_MAGIC:
        return "file"
    if head == SCLG_MAGIC:
        return "log"
    return None


def _has_glob_chars(text: str) -> bool:
    return any(ch in text for ch in ("*", "?", "["))


def collect_target_files(
    target: str,
    patterns: list[str] | None = None,
    recursive: bool = False,
) -> tuple[list[Path], Path | None]:
    """Collect matching files from a file path, directory (+ wildcard patterns), or glob expression.

    Returns (files, base_dir_for_relative_output).
    """
    active_patterns = patterns if patterns else ["*"]

    if _has_glob_chars(target):
        matches = [Path(p).resolve() for p in glob.glob(target, recursive=recursive)]
        files = sorted(p for p in matches if p.is_file())
        base_dir = Path(os.path.commonpath([str(f.parent) for f in files])) if files else None
        return files, base_dir

    target_path = Path(target).resolve()
    if target_path.is_file():
        return [target_path], target_path.parent
    if not target_path.is_dir():
        raise FileNotFoundError(f"目标路径不存在: {target}")

    found: list[Path] = []
    if recursive:
        for root, _, filenames in os.walk(target_path):
            root_path = Path(root)
            for fname in filenames:
                if fname.endswith((".scfs.tmp", ".senc.tmp", ".plain.tmp", ".log.tmp", ".safetensors.tmp")):
                    continue
                if any(fnmatch.fnmatch(fname, pat) for pat in active_patterns):
                    found.append(root_path / fname)
    else:
        for entry in target_path.iterdir():
            if not entry.is_file():
                continue
            fname = entry.name
            if fname.endswith((".scfs.tmp", ".senc.tmp", ".plain.tmp", ".log.tmp", ".safetensors.tmp")):
                continue
            if any(fnmatch.fnmatch(fname, pat) for pat in active_patterns):
                found.append(entry)

    return sorted(found), target_path


def _resolve_output_path(
    src: Path,
    *,
    action: str,
    kind: str,
    is_single_file: bool,
    base_dir: Path | None,
    out: str | None,
    in_place: bool,
    decrypt_weight_ext: str = ".safetensors",
) -> Path:
    if out:
        out_path = Path(out).resolve()
        if is_single_file and not out_path.is_dir():
            return out_path
        rel = src.relative_to(base_dir) if base_dir is not None else Path(src.name)
        dest = out_path / rel
        if action == "encrypt" and kind == "weight":
            return dest.with_suffix(".senc")
        if action == "decrypt" and kind == "weight":
            return dest.with_suffix(decrypt_weight_ext)
        if action == "decrypt" and kind == "file" and dest.name.endswith(".scfs"):
            return dest.with_name(dest.name[:-5])
        return dest

    if in_place:
        if action == "encrypt" and kind == "weight":
            return src.with_suffix(".senc")
        if action == "decrypt" and kind == "weight":
            return src.with_suffix(decrypt_weight_ext)
        return src

    # Default non-destructive output alongside source file
    if action == "encrypt":
        if kind == "weight":
            return src.with_suffix(".senc")
        return src.with_name(src.name + ".scfs")

    # action == "decrypt"
    if kind == "weight":
        return src.with_suffix(decrypt_weight_ext)
    if kind == "file" and src.name.endswith(".scfs"):
        return src.with_name(src.name[:-5])
    if src.suffix:
        return src.with_name(f"{src.stem}.decrypted{src.suffix}")
    return src.with_name(f"{src.name}.decrypted")


def _read_passphrase(passphrase: str | None, key_file: str | None, kind: str) -> str:
    if passphrase is not None:
        if not passphrase:
            raise ValueError("密码不能为空")
        return passphrase
    if key_file:
        val = Path(key_file).read_text(encoding="utf-8").rstrip("\r\n")
        if not val:
            raise ValueError(f"密钥文件为空: {key_file}")
        return val
    return DEFAULT_WEIGHT_PASSPHRASE if kind == "weight" else DEFAULT_SAFE_PASSPHRASE


def process_batch(
    action: str,
    target: str,
    *,
    patterns: list[str] | None = None,
    recursive: bool = False,
    kind: str = "auto",
    out: str | None = None,
    in_place: bool = False,
    delete_source: bool = False,
    passphrase: str | None = None,
    key_file: str | None = None,
    n_log2: int = 14,
    dry_run: bool = False,
) -> dict[str, int]:
    files, base_dir = collect_target_files(target, patterns=patterns, recursive=recursive)
    is_single_file = len(files) == 1 and not Path(target).is_dir() and not _has_glob_chars(target)

    stats = {"processed": 0, "skipped": 0, "failed": 0}
    if not files:
        print(f"[提示] 未匹配到任何文件: {target}")
        return stats

    for src in files:
        magic_kind = detect_magic(src)
        if action == "encrypt":
            if magic_kind is not None:
                print(f"[跳过] 已是加密文件 ({magic_kind}): {src}")
                stats["skipped"] += 1
                continue
            eff_kind = kind
            if eff_kind == "auto":
                eff_kind = "weight" if src.suffix.lower() in WEIGHT_EXTENSIONS else "file"
            if eff_kind == "log":
                print(f"[跳过] 不支持对普通文件直接执行 log 类型加密，请使用 file: {src}")
                stats["skipped"] += 1
                continue
        else:
            if magic_kind is None:
                print(f"[跳过] 非 Safe-ComfyUI 密文文件: {src}")
                stats["skipped"] += 1
                continue
            eff_kind = magic_kind if kind == "auto" else kind
            if kind != "auto" and magic_kind != kind:
                print(f"[跳过] 文件类型为 {magic_kind}，与指定的 --type {kind} 不符: {src}")
                stats["skipped"] += 1
                continue

        decrypt_weight_ext = ".safetensors"
        if action == "decrypt" and eff_kind == "weight":
            try:
                peek_secret = _read_passphrase(passphrase, key_file, eff_kind)
                if peek_senc_container_kind(src, passphrase=peek_secret) == "gguf":
                    decrypt_weight_ext = ".gguf"
            except Exception:
                pass

        dst = _resolve_output_path(
            src,
            action=action,
            kind=eff_kind,
            is_single_file=is_single_file,
            base_dir=base_dir,
            out=out,
            in_place=in_place,
            decrypt_weight_ext=decrypt_weight_ext,
        )

        if dry_run:
            print(f"[预览] {action.upper()} ({eff_kind}) {src} -> {dst}")
            stats["processed"] += 1
            continue

        try:
            secret = _read_passphrase(passphrase, key_file, eff_kind)
            if action == "encrypt":
                if eff_kind == "weight":
                    encrypt_weights_file(src, dst, passphrase=secret, kdf_n_log2=n_log2)
                else:
                    encrypt_file_scfs(src, dst, passphrase=secret)
            else:
                if eff_kind == "weight":
                    decrypt_weights_file(src, dst, passphrase=secret)
                elif eff_kind == "log":
                    decrypt_log_file(src, dst, passphrase=secret)
                else:
                    decrypt_file_scfs(src, dst, passphrase=secret)

            if delete_source and src.resolve() != dst.resolve() and src.exists():
                src.unlink()
            print(f"[成功] {action.upper()} ({eff_kind}) {src} -> {dst}")
            stats["processed"] += 1
        except Exception as exc:
            print(f"[失败] {src}: {exc}", file=sys.stderr)
            stats["failed"] += 1

    print(
        f"完成汇总: 成功 {stats['processed']}，跳过 {stats['skipped']}，失败 {stats['failed']}"
    )
    return stats


def _interactive_menu() -> int:
    print(
        f"=== Safe-ComfyUI v{safe_comfyui.__version__} "
        f"(ComfyUI v{safe_comfyui.get_comfyui_version()}) "
        f"一键加解密工具（默认密码: {DEFAULT_SAFE_PASSPHRASE}）==="
    )
    print("1. 加密单个文件或目录（支持通配符）")
    print("2. 解密单个文件或目录（支持通配符）")
    print("3. 一键解密 ComfyUI 加密日志 (ComfyUI/comfyui_detail.log)")
    print("4. 一键解密 ComfyUI 输出产物目录 (ComfyUI/output -> decrypted_output/)")
    print("5. 一键加密 ComfyUI 模型目录下所有 *.safetensors (ComfyUI/models)")
    print("0. 退出")

    choice = input("请选择操作 [0-5]: ").strip()
    if choice == "0" or not choice:
        return 0
    if choice == "3":
        log_path = _COMFY_DIR / "comfyui_detail.log"
        out_path = _REPO_ROOT / "comfyui_detail.decrypted.log"
        stats = process_batch("decrypt", str(log_path), kind="log", out=str(out_path))
        return 0 if stats["failed"] == 0 else 1
    if choice == "4":
        out_dir = _REPO_ROOT / "decrypted_output"
        stats = process_batch("decrypt", str(_COMFY_DIR / "output"), recursive=True, out=str(out_dir))
        return 0 if stats["failed"] == 0 else 1
    if choice == "5":
        del_src = input("加密成功后是否删除原明文权重文件？[y/N]: ").strip().lower() == "y"
        stats = process_batch(
            "encrypt",
            str(_COMFY_DIR / "models"),
            patterns=["*.safetensors"],
            recursive=True,
            kind="weight",
            delete_source=del_src,
        )
        return 0 if stats["failed"] == 0 else 1
    if choice in ("1", "2"):
        action = "encrypt" if choice == "1" else "decrypt"
        target = input("请输入目标文件、目录或通配符路径: ").strip().strip('"')
        pat_raw = input("请输入通配符过滤（多个用逗号分隔，留空表示 *）: ").strip()
        patterns = [p.strip() for p in pat_raw.split(",") if p.strip()] if pat_raw else None
        recursive = input("是否递归子目录？[y/N]: ").strip().lower() == "y"
        out = input("输出文件或目录路径（留空则输出到源目录旁）: ").strip().strip('"') or None
        in_place = False
        if out is None:
            in_place = input("是否原地覆盖源文件？[y/N]: ").strip().lower() == "y"
        stats = process_batch(
            action,
            target,
            patterns=patterns,
            recursive=recursive,
            out=out,
            in_place=in_place,
        )
        return 0 if stats["failed"] == 0 else 1

    print("无效选项。")
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="safe_crypto.py",
        description=(
            f"Safe-ComfyUI v{safe_comfyui.__version__} "
            f"(ComfyUI v{safe_comfyui.get_comfyui_version()}) "
            f"一键与通配符批量加解密工具（默认密码 {DEFAULT_SAFE_PASSPHRASE}）"
        ),
    )
    sub = parser.add_subparsers(dest="command")

    for cmd_name, help_text in (
        ("encrypt", "加密单个文件或目录中匹配通配符的文件"),
        ("decrypt", "解密单个文件或目录中匹配通配符的文件（自动识别 SENC/SCFS/SCLG）"),
    ):
        p = sub.add_parser(cmd_name, help=help_text)
        p.add_argument("target", help="目标文件路径、目录路径或通配符路径")
        p.add_argument(
            "-p",
            "--pattern",
            action="append",
            default=None,
            help="目录模式通配符过滤（可多次指定，如 -p '*.safetensors' -p '*.pt'）",
        )
        p.add_argument("-r", "--recursive", action="store_true", help="递归处理子目录")
        p.add_argument(
            "-t",
            "--type",
            dest="kind",
            choices=["auto", "file", "weight", "log"],
            default="auto",
            help="加解密类型（默认 auto 自动识别）",
        )
        p.add_argument("-o", "--out", default=None, help="输出文件路径（单文件）或输出根目录（目录批量）")
        p.add_argument("--in-place", action="store_true", help="原地覆盖源文件（权重会自动切换 .senc/.safetensors 扩展名）")
        p.add_argument("--delete-source", action="store_true", help="处理成功后删除源文件")
        p.add_argument("--passphrase", default=None, help=f"对称密码（默认 {DEFAULT_SAFE_PASSPHRASE}）")
        p.add_argument("--key-file", default=None, help="从 UTF-8 文件读取密码")
        p.add_argument("--n-log2", type=int, default=14, help="SENC 权重 scrypt log2(N) 参数（默认 14）")
        p.add_argument("--dry-run", action="store_true", help="仅预览匹配文件与目标路径，不实际修改磁盘")

    sub.add_parser("interactive", help="启动交互式一键加解密菜单")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(argv)
    if ns.command is None or ns.command == "interactive":
        return _interactive_menu()
    stats = process_batch(
        ns.command,
        ns.target,
        patterns=ns.pattern,
        recursive=ns.recursive,
        kind=ns.kind,
        out=ns.out,
        in_place=ns.in_place,
        delete_source=ns.delete_source,
        passphrase=ns.passphrase,
        key_file=ns.key_file,
        n_log2=ns.n_log2,
        dry_run=ns.dry_run,
    )
    return 0 if stats["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
