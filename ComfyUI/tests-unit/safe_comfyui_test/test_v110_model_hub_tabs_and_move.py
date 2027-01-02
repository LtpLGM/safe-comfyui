"""Acceptance and regression tests for Safe-ComfyUI v1.1.0 R1:
- Dual sidebar tabs & UI bugfix contracts (model_hub.js / model_hub.css)
- Local & primary remote model directory migration (move_local_model / move_file_in_repo / POST /safe_comfyui/models/move)
- Strict Directory Move Scope Rule & Fail-Closed enforcement
- Multi-disk path deduplication (FN-2), plaintext-.senc pairing (FN-3), branch/endpoint parsing (FN-4),
  duplicate filename subpath preservation (FN-1), bidirectional transfer locks (FN-5), safe GIT_ASKPASS (FN-6).
"""

from __future__ import annotations

import asyncio
import base64
import errno
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest
import torch
from safetensors.torch import save_file as save_safetensors

import folder_paths
import safe_comfyui
from safe_comfyui import model_hub, model_hub_routes, redactor, repo_providers, senc_weights


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_repo_file(
    category: str,
    relative_subpath: str,
    *,
    size: int = 1024,
    provider: str = "huggingface",
    repo_id: str = "alice/primary-vault",
) -> repo_providers.RepoFile:
    name = relative_subpath.rsplit("/", 1)[-1]
    ext = os.path.splitext(name)[1].lower()
    return repo_providers.RepoFile(
        path=f"scy_models/{category}/{relative_subpath}",
        name=name,
        size=size,
        ext=ext,
        is_encrypted=(ext == ".senc"),
        download_url=f"https://huggingface.co/{repo_id}/resolve/main/scy_models/{category}/{relative_subpath}",
        provider=provider,
        category=category,
        recommended_category=category,
        relative_subpath=relative_subpath,
    )


def _setup_isolated_hub_app(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[web.Application, model_hub.ModelTransferManager, model_hub.PrimaryRepoCache]:
    cache = model_hub.PrimaryRepoCache()
    mgr = model_hub.ModelTransferManager(primary_cache=cache)
    monkeypatch.setattr(model_hub, "_primary_repo_cache", cache)
    monkeypatch.setattr(model_hub_routes, "transfer_manager", mgr)

    routes = web.RouteTableDef()
    model_hub_routes.add_routes(routes)
    app = web.Application()
    app.add_routes(routes)
    return app, mgr, cache


# ---------------------------------------------------------------------------
# 1. Local model move, aliases, EXDEV, SENC integrity & output/<cat> isolation
# ---------------------------------------------------------------------------


def test_move_local_model_aliases_exdev_conflicts_and_senc_integrity(
    isolated_comfy_dirs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    models_root = isolated_comfy_dirs["models"]
    text_enc_dir = models_root / "text_encoders"
    llm_dir = models_root / "LLM"
    text_enc_dir.mkdir(parents=True, exist_ok=True)
    llm_dir.mkdir(parents=True, exist_ok=True)

    # Register text_encoders and LLM in isolated folder_names_and_paths,
    # and deliberately inject controlled output/checkpoints to test FN-2 isolation.
    out_ckpt = isolated_comfy_dirs["output"] / "checkpoints"
    out_ckpt.mkdir(parents=True, exist_ok=True)
    (out_ckpt / "secret_output.safetensors").write_bytes(b"CONTROLLED_OUTPUT_FILE")

    patched = dict(folder_paths.folder_names_and_paths)
    patched["checkpoints"] = (
        [str(isolated_comfy_dirs["checkpoints"]), str(out_ckpt)],
        set(folder_paths.supported_pt_extensions),
    )
    patched["text_encoders"] = ([str(text_enc_dir)], set(folder_paths.supported_pt_extensions))
    patched["LLM"] = ([str(llm_dir)], set(folder_paths.supported_pt_extensions))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", patched)

    # Controlled output/<cat> must be filtered out and inaccessible for move
    safe_ckpt_dirs = model_hub.get_safe_category_folders("checkpoints")
    assert all("output" not in os.path.normcase(d) for d in safe_ckpt_dirs)
    with pytest.raises(FileNotFoundError):
        model_hub.resolve_local_model_path("checkpoints", "secret_output.safetensors")

    # 1. Create a real .senc model inside nested checkpoints subdir and move via alias -> text_encoder
    nested_src = isolated_comfy_dirs["checkpoints"] / "sub" / "qwen_vl.senc"
    nested_src.parent.mkdir(parents=True, exist_ok=True)
    orig_tensor = {"w": torch.arange(12, dtype=torch.float32).reshape(3, 4)}
    senc_weights.encrypt_state_dict(orig_tensor, nested_src, kdf_n_log2=10)

    folder_paths.filename_list_cache["checkpoints"] = (["stale"], {}, 0.0)
    res1 = model_hub.move_local_model(
        src_category="checkpoint",
        relative_path="sub/qwen_vl.senc",
        dst_category="text_encoder",
        dst_relative_path="qwen/qwen_vl.senc",
    )
    assert res1["src_category"] == "checkpoints"
    assert res1["dst_category"] == "text_encoders"
    assert not nested_src.exists()
    # Empty nested source directory cleaned up, root checkpoints dir intact
    assert not nested_src.parent.exists()
    assert isolated_comfy_dirs["checkpoints"].is_dir()
    assert "checkpoints" not in folder_paths.filename_list_cache

    moved_senc = text_enc_dir / "qwen" / "qwen_vl.senc"
    assert moved_senc.is_file()
    sd_dec, _ = senc_weights.decrypt_weights_to_state_dict(str(moved_senc))
    assert torch.equal(sd_dec["w"], orig_tensor["w"])

    # 2. Alias "llm" -> canonical "LLM" (case-sensitive key)
    assert repo_providers.normalize_category("llm") == "LLM"
    res2 = model_hub.move_local_model(
        src_category="text_encoders",
        relative_path="qwen/qwen_vl.senc",
        dst_category="llm",
    )
    assert res2["dst_category"] == "LLM"
    assert res2["dst_relative_path"] == "qwen/qwen_vl.senc"
    llm_target = llm_dir / "qwen" / "qwen_vl.senc"
    assert llm_target.is_file()

    # 3. Identical source & target rejected
    with pytest.raises(ValueError):
        model_hub.move_local_model(
            src_category="LLM",
            relative_path="qwen/qwen_vl.senc",
            dst_category="llm",
            dst_relative_path=None,
        )

    # 4. Path traversal & invalid Windows filename characters rejected
    for bad_rel in ("../../outside.senc", "bad:name.senc", "trailing_dot."):
        with pytest.raises(ValueError):
            model_hub.move_local_model(
                src_category="LLM",
                relative_path="qwen/qwen_vl.senc",
                dst_category="checkpoints",
                dst_relative_path=bad_rel,
            )

    # 5. Conflict FileExistsError then overwrite=True
    conflict_file = isolated_comfy_dirs["checkpoints"] / "existing.senc"
    conflict_file.write_bytes(b"OLD_PLACEHOLDER")
    with pytest.raises(FileExistsError):
        model_hub.move_local_model(
            src_category="LLM",
            relative_path="qwen/qwen_vl.senc",
            dst_category="checkpoints",
            dst_relative_path="existing.senc",
            overwrite=False,
        )
    assert conflict_file.read_bytes() == b"OLD_PLACEHOLDER"

    # 6. Simulated EXDEV cross-volume fallback + overwrite=True + .scymove.part cleanup
    orig_replace = os.replace
    exdev_calls = 0

    def _fake_replace(src, dst):
        nonlocal exdev_calls
        if not os.fspath(src).endswith(".scymove.part") and exdev_calls == 0:
            exdev_calls += 1
            raise OSError(errno.EXDEV, "Cross-device link")
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fake_replace)
    res3 = model_hub.move_local_model(
        src_category="LLM",
        relative_path="qwen/qwen_vl.senc",
        dst_category="checkpoints",
        dst_relative_path="existing.senc",
        overwrite=True,
    )
    assert exdev_calls == 1
    assert not llm_target.exists()
    assert Path(res3["dst_path"]).is_file()
    assert not Path(res3["dst_path"] + ".scymove.part").exists()
    sd_final, _ = senc_weights.decrypt_weights_to_state_dict(res3["dst_path"])
    assert torch.equal(sd_final["w"], orig_tensor["w"])


# ---------------------------------------------------------------------------
# 2. Multi-disk path dedup, default_folder preference, FN-3, FN-4 & FN-1
# ---------------------------------------------------------------------------


def test_multidisk_dedup_default_folder_and_senc_pairing(
    isolated_comfy_dirs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    models_root = isolated_comfy_dirs["models"]
    dir_te = models_root / "text_encoders"
    dir_clip = models_root / "clip"
    dir_unet = models_root / "unet"
    dir_diff = models_root / "diffusion_models"
    for d in (dir_te, dir_clip, dir_unet, dir_diff):
        d.mkdir(parents=True, exist_ok=True)

    # Same filename in two directories of the same category must both be kept
    (dir_te / "t5_shared.safetensors").write_bytes(b"FROM_TE_DIR")
    (dir_clip / "t5_shared.safetensors").write_bytes(b"FROM_CLIP_DIR")
    # Plaintext local file paired with remote .senc (FN-3)
    (isolated_comfy_dirs["checkpoints"] / "flux_dev.safetensors").write_bytes(b"PLAIN_LOCAL")

    patched = dict(folder_paths.folder_names_and_paths)
    patched["text_encoders"] = ([str(dir_te), str(dir_clip)], set(folder_paths.supported_pt_extensions))
    patched["diffusion_models"] = ([str(dir_unet), str(dir_diff)], set(folder_paths.supported_pt_extensions))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", patched)

    cats_meta = {c["name"]: c for c in model_hub.list_available_categories()}
    # default_folder prefers canonical dirname "diffusion_models" over "unet"
    assert Path(cats_meta["diffusion_models"]["default_folder"]).name == "diffusion_models"
    assert cats_meta["diffusion_models"]["default_path_index"] == 1

    safe_comfyui.configure(primary_repo="alice/primary-vault", primary_repo_provider="huggingface")
    fake_remote = repo_providers.RepoInspectResult(
        provider="huggingface",
        repo_id="alice/primary-vault",
        revision="main",
        endpoint="https://huggingface.co",
        mode="scy_models",
        files=[_make_repo_file("checkpoints", "flux_dev.senc", size=2048)],
        categories=["checkpoints"],
    )

    async def _fake_inspect(*args, **kwargs):
        return fake_remote

    monkeypatch.setattr(model_hub, "inspect_repository", _fake_inspect)
    data = asyncio.run(model_hub.get_local_and_primary_models(refresh_primary=True, primary_cache=model_hub.PrimaryRepoCache()))

    cat_map = {c["name"]: c["models"] for c in data["categories"]}
    te_models = [m for m in cat_map["text_encoders"] if m["relative_path"] == "t5_shared.safetensors"]
    assert len(te_models) == 2
    assert {m["folder_label"] for m in te_models} == {"text_encoders", "clip"}
    assert {m["path_index"] for m in te_models} == {0, 1}

    # FN-3: plaintext flux_dev.safetensors paired with remote flux_dev.senc -> synced_encrypted, no remote_only
    ckpt_models = cat_map["checkpoints"]
    assert len(ckpt_models) == 1
    assert ckpt_models[0]["sync_status"] == "synced"
    assert ckpt_models[0]["sync_status_detail"] == "synced_encrypted"
    assert ckpt_models[0]["remote_relative_path"] == "flux_dev.senc"
    assert data["counts"]["synced"] == 1
    assert data["counts"]["remote_only"] == 0


def test_slash_branch_parsing_hf_mirror_cache_key_and_duplicate_subpaths(monkeypatch: pytest.MonkeyPatch):
    # FN-4: slash branches preserved across GitHub, ModelScope, HuggingFace
    t_gh = repo_providers.parse_repo_input("https://github.com/org/repo/tree/release/v1.0")
    assert t_gh.revision == "release/v1.0"

    t_ms = repo_providers.parse_repo_input("https://modelscope.cn/models/org/repo/tree/feat/weights")
    assert t_ms.revision == "feat/weights"

    safe_comfyui.configure(hf_endpoint="https://hf-mirror.com")
    t_hf = repo_providers.parse_repo_input("https://huggingface.co/org/repo/tree/exp/q4")
    assert t_hf.revision == "exp/q4"
    assert t_hf.endpoint == "https://hf-mirror.com"
    assert any("hf-mirror.com" in w for w in t_hf.warnings)

    # FN-1: duplicate filename across subdirs preserves full relative_subpath in Mode 1
    raw = [
        {"path": "fp16/model.safetensors", "size": 100},
        {"path": "bf16/model.safetensors", "size": 200},
        {"path": "unique.safetensors", "size": 300},
    ]
    files, _, _ = repo_providers._filter_entries_by_mode(raw, "extensions", "huggingface", lambda p, _e: f"https://x/{p}")
    sub_map = {f.path: f.relative_subpath for f in files}
    assert sub_map["fp16/model.safetensors"] == "fp16/model.safetensors"
    assert sub_map["bf16/model.safetensors"] == "bf16/model.safetensors"
    assert sub_map["unique.safetensors"] == "unique.safetensors"

    # PrimaryRepoCache key includes hf_endpoint
    seen_endpoints: list[str | None] = []

    async def _fake_inspect(repo_id, **kwargs):
        ep = kwargs.get("endpoint")
        seen_endpoints.append(ep)
        return repo_providers.RepoInspectResult(
            provider="huggingface",
            repo_id=repo_id,
            revision="main",
            endpoint=ep or "https://huggingface.co",
            mode="scy_models",
            files=[],
        )

    monkeypatch.setattr(model_hub, "inspect_repository", _fake_inspect)
    cache = model_hub.PrimaryRepoCache()
    safe_comfyui.configure(primary_repo="org/repo", primary_repo_provider="huggingface", hf_endpoint="https://ep-a.test")
    asyncio.run(cache.get())
    safe_comfyui.configure(primary_repo="org/repo", primary_repo_provider="huggingface", hf_endpoint="https://ep-b.test")
    asyncio.run(cache.get())
    assert seen_endpoints == ["https://ep-a.test", "https://ep-b.test"]


# ---------------------------------------------------------------------------
# 3. Remote move_file_in_repo: HuggingFace CommitOperationCopy/Delete & Git LFS
# ---------------------------------------------------------------------------


def test_move_file_in_repo_huggingface_operations(monkeypatch: pytest.MonkeyPatch):
    captured_commits: list[dict[str, Any]] = []

    class FakeCommitOperationCopy:
        def __init__(self, src_path_in_repo: str, path_in_repo: str):
            self.src_path_in_repo = src_path_in_repo
            self.path_in_repo = path_in_repo

    class FakeCommitOperationDelete:
        def __init__(self, path_in_repo: str):
            self.path_in_repo = path_in_repo

    class FakeHfApi:
        def __init__(self, endpoint: str, token: str):
            self.endpoint = endpoint
            self.token = token

        def create_commit(self, **kwargs):
            captured_commits.append(kwargs)
            return types.SimpleNamespace(commit_url="https://huggingface.co/alice/vault/commit/abc123")

    fake_hf_mod = types.ModuleType("huggingface_hub")
    fake_hf_mod.HfApi = FakeHfApi
    fake_hf_mod.CommitOperationCopy = FakeCommitOperationCopy
    fake_hf_mod.CommitOperationDelete = FakeCommitOperationDelete
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_mod)

    async def _fake_inspect(*args, **kwargs):
        return repo_providers.RepoInspectResult(
            provider="huggingface",
            repo_id="alice/vault",
            revision="main",
            endpoint="https://huggingface.co",
            mode="scy_models",
            files=[
                _make_repo_file("checkpoints", "model_a.senc"),
                _make_repo_file("loras", "existing.senc"),
            ],
            categories=["checkpoints", "loras"],
        )

    monkeypatch.setattr(repo_providers, "inspect_repository", _fake_inspect)

    # Conflict check when overwrite=False
    with pytest.raises(FileExistsError):
        asyncio.run(
            repo_providers.move_file_in_repo(
                repo_input="alice/vault",
                provider="huggingface",
                token="hf_TEST_TOKEN_123",
                src_category="checkpoints",
                src_relative_subpath="model_a.senc",
                dst_category="loras",
                dst_relative_subpath="existing.senc",
                overwrite=False,
            )
        )

    # Valid move issues CommitOperationCopy + CommitOperationDelete
    res = asyncio.run(
        repo_providers.move_file_in_repo(
            repo_input="alice/vault",
            provider="huggingface",
            token="hf_TEST_TOKEN_123",
            src_category="checkpoints",
            src_relative_subpath="model_a.senc",
            dst_category="text_encoders",
            dst_relative_subpath="model_a.senc",
        )
    )
    assert res["src_remote_path"] == "scy_models/checkpoints/model_a.senc"
    assert res["dst_remote_path"] == "scy_models/text_encoders/model_a.senc"
    assert len(captured_commits) == 1
    ops = captured_commits[0]["operations"]
    assert isinstance(ops[0], FakeCommitOperationCopy)
    assert ops[0].src_path_in_repo == "scy_models/checkpoints/model_a.senc"
    assert ops[0].path_in_repo == "scy_models/text_encoders/model_a.senc"
    assert isinstance(ops[1], FakeCommitOperationDelete)
    assert ops[1].path_in_repo == "scy_models/checkpoints/model_a.senc"


def test_move_file_in_repo_bare_git_lfs_skip_smudge_and_token_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    if not shutil.which("git"):
        pytest.skip("git CLI not available")

    bare_dir = tmp_path / "remote_vault.git"
    work_dir = tmp_path / "seed_work"
    subprocess.run(["git", "init", "--bare", str(bare_dir)], check=True, capture_output=True)
    subprocess.run(["git", "clone", str(bare_dir), str(work_dir)], check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=str(work_dir), check=True)
    subprocess.run(["git", "config", "user.email", "tester@example.com"], cwd=str(work_dir), check=True)

    src_file = work_dir / "scy_models" / "checkpoints" / "demo.senc"
    src_file.parent.mkdir(parents=True, exist_ok=True)
    src_file.write_bytes(b"SENC_GIT_POINTER_OR_BLOB")
    subprocess.run(["git", "add", "."], cwd=str(work_dir), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(work_dir), check=True)
    subprocess.run(["git", "push", "origin", "HEAD"], cwd=str(work_dir), check=True, capture_output=True)

    secret_token = "glpat_TEST_SECRET_%&!_9988"
    expected_b64 = base64.b64encode(f"oauth2:{secret_token}".encode("utf-8")).decode("ascii")

    observed_envs: list[dict[str, str]] = []
    observed_args: list[list[str]] = []
    orig_run_git = repo_providers._run_git_sync

    def _spy_run_git(args, cwd=None, timeout=120, env_overrides=None):
        observed_args.append(list(args))
        observed_envs.append(dict(env_overrides or {}))
        return orig_run_git(args, cwd=cwd, timeout=timeout, env_overrides=env_overrides)

    monkeypatch.setattr(repo_providers, "_run_git_sync", _spy_run_git)

    res = asyncio.run(
        repo_providers.move_file_in_repo(
            repo_input=str(bare_dir),
            provider="git",
            token=secret_token,
            src_category="checkpoints",
            src_relative_subpath="demo.senc",
            dst_category="text_encoders",
            dst_relative_subpath="sub/demo.senc",
        )
    )
    assert res["dst_remote_path"] == "scy_models/text_encoders/sub/demo.senc"

    # Verify GIT_LFS_SKIP_SMUDGE=1 and git mv were used, and no plaintext/base64 token in CLI args
    assert any(env.get("GIT_LFS_SKIP_SMUDGE") == "1" for env in observed_envs)
    assert any(args[:1] == ["mv"] for args in observed_args)
    joined_args = " ".join(" ".join(a) for a in observed_args)
    assert secret_token not in joined_args
    assert expected_b64 not in joined_args
    assert "extraHeader" not in joined_args

    # Verify bare repo HEAD tree reflects moved path
    tree = subprocess.run(
        ["git", "--git-dir", str(bare_dir), "ls-tree", "-r", "--name-only", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    paths = set(tree.stdout.splitlines())
    assert "scy_models/text_encoders/sub/demo.senc" in paths
    assert "scy_models/checkpoints/demo.senc" not in paths

    # Verify error redaction hides token and base64 form if git fails
    bad_msg = repo_providers._redact_git_text(f"fatal: auth failed for {secret_token} Basic {expected_b64}")
    assert secret_token not in bad_msg
    assert expected_b64 not in bad_msg
    assert redactor.REDACTED_TOKEN in bad_msg


# ---------------------------------------------------------------------------
# 4. POST /safe_comfyui/models/move HTTP routes & strict Scope/Fail-Closed/409
# ---------------------------------------------------------------------------


def test_http_move_route_scope_rules_fail_closed_and_partial_failure(
    isolated_comfy_dirs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    models_root = isolated_comfy_dirs["models"]
    te_dir = models_root / "text_encoders"
    te_dir.mkdir(parents=True, exist_ok=True)
    patched = dict(folder_paths.folder_names_and_paths)
    patched["text_encoders"] = ([str(te_dir)], set(folder_paths.supported_pt_extensions))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", patched)

    app, mgr, _cache = _setup_isolated_hub_app(monkeypatch)

    async def _run():
        async with TestClient(TestServer(app)) as client:
            # --- Case A: Unconfigured primary_repo (local only) ---
            local_only = isolated_comfy_dirs["checkpoints"] / "local_unconfigured.safetensors"
            local_only.write_bytes(b"LOCAL_UNCONFIGURED")

            for bad_scope in ("remote", "both"):
                r_bad = await client.post("/safe_comfyui/models/move", json={
                    "scope": bad_scope,
                    "src_category": "checkpoints",
                    "relative_path": "local_unconfigured.safetensors",
                    "dst_category": "text_encoders",
                })
                assert r_bad.status == 400

            # Omitted / null / "" dst_relative_path all fallback to relative_path
            for dst_rel_val in (None, "", "local_unconfigured.safetensors"):
                cur_src_cat = "checkpoints" if local_only.exists() else "text_encoders"
                cur_dst_cat = "text_encoders" if cur_src_cat == "checkpoints" else "checkpoints"
                payload: dict[str, Any] = {
                    "scope": "local",
                    "src_category": cur_src_cat,
                    "relative_path": "local_unconfigured.safetensors",
                    "dst_category": cur_dst_cat,
                }
                if dst_rel_val is not None:
                    payload["dst_relative_path"] = dst_rel_val
                r_ok = await client.post("/safe_comfyui/models/move", json=payload)
                assert r_ok.status == 200
                body = await r_ok.json()
                assert body["mode"] == "sync"
                assert body["local_moved"] is True
                assert body["remote_moved"] is False
                assert body["target"]["dst_relative_path"] == "local_unconfigured.safetensors"

            # --- Case B: Configured primary_repo, remote index fails -> Fail-Closed 502 ---
            safe_comfyui.configure(
                primary_repo="alice/vault",
                primary_repo_provider="huggingface",
                hf_token="hf_MOVE_TEST_TOKEN",
            )

            async def _fail_inspect(*args, **kwargs):
                raise RuntimeError("upstream network down")

            monkeypatch.setattr(model_hub, "inspect_repository", _fail_inspect)
            _cache.invalidate()

            r_fail_closed = await client.post("/safe_comfyui/models/move", json={
                "scope": "local",
                "src_category": "checkpoints",
                "relative_path": "local_unconfigured.safetensors",
                "dst_category": "loras",
            })
            assert r_fail_closed.status == 502

            # --- Case C: Configured primary_repo with synced (exact & .senc-paired), local_only, remote_only ---
            (isolated_comfy_dirs["checkpoints"] / "exact_sync.senc").write_bytes(b"SENC_EXACT")
            (isolated_comfy_dirs["checkpoints"] / "paired_plain.safetensors").write_bytes(b"PLAIN_PAIRED")
            (isolated_comfy_dirs["loras"] / "only_here.safetensors").write_bytes(b"ONLY_LOCAL")

            remote_files = [
                _make_repo_file("checkpoints", "exact_sync.senc"),
                _make_repo_file("checkpoints", "paired_plain.senc"),
                _make_repo_file("checkpoints", "only_remote.senc"),
            ]

            async def _ok_inspect(*args, **kwargs):
                return repo_providers.RepoInspectResult(
                    provider="huggingface",
                    repo_id="alice/vault",
                    revision="main",
                    endpoint="https://huggingface.co",
                    mode="scy_models",
                    files=list(remote_files),
                    categories=["checkpoints"],
                )

            move_repo_calls: list[dict[str, Any]] = []

            async def _fake_move_file_in_repo(**kwargs):
                move_repo_calls.append(kwargs)
                return {
                    "provider": "huggingface",
                    "repo_id": "alice/vault",
                    "src_remote_path": f"scy_models/{kwargs['src_category']}/{kwargs['src_relative_subpath']}",
                    "dst_remote_path": f"scy_models/{kwargs['dst_category']}/{kwargs['dst_relative_subpath']}",
                }

            monkeypatch.setattr(model_hub, "inspect_repository", _ok_inspect)
            monkeypatch.setattr(model_hub, "move_file_in_repo", _fake_move_file_in_repo)
            _cache.invalidate()

            # 1) synced_exact & synced_encrypted must reject local/remote with 400
            for target_rel in ("exact_sync.senc", "paired_plain.safetensors"):
                for forbidden in ("local", "remote"):
                    r_forbid = await client.post("/safe_comfyui/models/move", json={
                        "scope": forbidden,
                        "src_category": "checkpoints",
                        "relative_path": target_rel,
                        "dst_category": "text_encoders",
                    })
                    assert r_forbid.status == 400

            # synced_encrypted with scope="both" -> 202 and moves remote .senc + local plaintext
            r_both = await client.post("/safe_comfyui/models/move", json={
                "scope": "both",
                "src_category": "checkpoints",
                "relative_path": "paired_plain.safetensors",
                "dst_category": "text_encoders",
                "dst_relative_path": "renamed_plain.safetensors",
            })
            assert r_both.status == 202
            both_data = await r_both.json()
            task_both = await mgr.wait_for_task(both_data["task"]["task_id"])
            assert task_both is not None and task_both.status == "completed"
            assert task_both.remote_moved is True
            assert task_both.local_moved is True
            assert move_repo_calls[-1]["src_relative_subpath"] == "paired_plain.senc"
            assert move_repo_calls[-1]["dst_relative_subpath"] == "renamed_plain.senc"
            assert (te_dir / "renamed_plain.safetensors").is_file()
            assert not (isolated_comfy_dirs["checkpoints"] / "paired_plain.safetensors").exists()

            # 2) local_only rejects remote/both (400), accepts local (200)
            for forbidden in ("remote", "both"):
                r_lo = await client.post("/safe_comfyui/models/move", json={
                    "scope": forbidden,
                    "src_category": "loras",
                    "relative_path": "only_here.safetensors",
                    "dst_category": "checkpoints",
                })
                assert r_lo.status == 400
            r_lo_ok = await client.post("/safe_comfyui/models/move", json={
                "scope": "local",
                "src_category": "loras",
                "relative_path": "only_here.safetensors",
                "dst_category": "checkpoints",
            })
            assert r_lo_ok.status == 200

            # 3) remote_only rejects local/both (400), accepts remote (202)
            for forbidden in ("local", "both"):
                r_ro = await client.post("/safe_comfyui/models/move", json={
                    "scope": forbidden,
                    "src_category": "checkpoints",
                    "relative_path": "only_remote.senc",
                    "dst_category": "loras",
                })
                assert r_ro.status == 400
            r_ro_ok = await client.post("/safe_comfyui/models/move", json={
                "scope": "remote",
                "src_category": "checkpoints",
                "relative_path": "only_remote.senc",
                "dst_category": "loras",
            })
            assert r_ro_ok.status == 202
            ro_task = await mgr.wait_for_task((await r_ro_ok.json())["task"]["task_id"])
            assert ro_task is not None and ro_task.status == "completed"

            # --- Case D: scope="both" partial failure (remote succeeds, local fails) ---
            def _boom_local(**kwargs):
                raise OSError("disk full during local move")

            monkeypatch.setattr(model_hub, "move_local_model", _boom_local)
            r_partial = await client.post("/safe_comfyui/models/move", json={
                "scope": "both",
                "src_category": "checkpoints",
                "relative_path": "exact_sync.senc",
                "dst_category": "loras",
            })
            assert r_partial.status == 202
            partial_task = await mgr.wait_for_task((await r_partial.json())["task"]["task_id"])
            assert partial_task is not None
            assert partial_task.status == "failed"
            assert partial_task.partial is True
            assert partial_task.remote_moved is True
            assert partial_task.local_moved is False

    asyncio.run(_run())


def test_http_bidirectional_concurrency_conflict_returns_409(
    isolated_comfy_dirs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    models_root = isolated_comfy_dirs["models"]
    te_dir = models_root / "text_encoders"
    te_dir.mkdir(parents=True, exist_ok=True)
    patched = dict(folder_paths.folder_names_and_paths)
    patched["text_encoders"] = ([str(te_dir)], set(folder_paths.supported_pt_extensions))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", patched)

    safe_comfyui.configure(
        primary_repo="alice/vault",
        primary_repo_provider="huggingface",
        hf_token="hf_CONFLICT_TOKEN",
    )
    app, mgr, cache = _setup_isolated_hub_app(monkeypatch)

    (isolated_comfy_dirs["checkpoints"] / "busy.senc").write_bytes(b"SENC_BUSY")

    async def _run():
        move_gate = asyncio.Event()
        move_started = asyncio.Event()
        remote_files = [_make_repo_file("checkpoints", "busy.senc")]

        async def _ok_inspect(*args, **kwargs):
            return repo_providers.RepoInspectResult(
                provider="huggingface",
                repo_id="alice/vault",
                revision="main",
                endpoint="https://huggingface.co",
                mode="scy_models",
                files=list(remote_files),
                categories=["checkpoints", "text_encoders"],
            )

        async def _slow_move_repo(**kwargs):
            move_started.set()
            await move_gate.wait()
            remote_files[:] = [_make_repo_file(kwargs["dst_category"], kwargs["dst_relative_subpath"])]
            return {"dst_remote_path": f"scy_models/{kwargs['dst_category']}/{kwargs['dst_relative_subpath']}"}

        monkeypatch.setattr(model_hub, "inspect_repository", _ok_inspect)
        monkeypatch.setattr(model_hub, "move_file_in_repo", _slow_move_repo)

        async with TestClient(TestServer(app)) as client:
            # Direction 1: Active move blocks download & upload with 409
            r_mv = await client.post("/safe_comfyui/models/move", json={
                "scope": "both",
                "src_category": "checkpoints",
                "relative_path": "busy.senc",
                "dst_category": "text_encoders",
            })
            assert r_mv.status == 202
            mv_tid = (await r_mv.json())["task"]["task_id"]
            await move_started.wait()

            r_dl_conflict = await client.post("/safe_comfyui/models/download", json={
                "provider": "huggingface",
                "download_url": "https://example.test/busy.senc",
                "target_category": "text_encoders",
                "relative_subpath": "busy.senc",
                "overwrite": True,
            })
            assert r_dl_conflict.status == 409

            r_ul_conflict = await client.post("/safe_comfyui/models/upload", json={
                "category": "checkpoints",
                "relative_path": "busy.senc",
                "upload_mode": "raw",
            })
            assert r_ul_conflict.status == 409

            move_gate.set()
            await mgr.wait_for_task(mv_tid)
            cache.invalidate()

            # Direction 2: Active upload blocks move with 409
            ul_gate = asyncio.Event()
            ul_started = asyncio.Event()

            async def _slow_upload(*args, **kwargs):
                ul_started.set()
                await ul_gate.wait()
                return {"remote_path": "scy_models/text_encoders/busy.senc"}

            monkeypatch.setattr(model_hub, "upload_file_to_repo", _slow_upload)
            r_ul = await client.post("/safe_comfyui/models/upload", json={
                "category": "text_encoders",
                "relative_path": "busy.senc",
                "upload_mode": "raw",
            })
            assert r_ul.status == 200
            ul_tid = (await r_ul.json())["task"]["task_id"]
            await ul_started.wait()

            r_mv_conflict = await client.post("/safe_comfyui/models/move", json={
                "scope": "both",
                "src_category": "text_encoders",
                "relative_path": "busy.senc",
                "dst_category": "loras",
            })
            assert r_mv_conflict.status == 409

            ul_gate.set()
            await mgr.wait_for_task(ul_tid)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. Frontend model_hub.js & model_hub.css contract verification
# ---------------------------------------------------------------------------


def test_frontend_dual_tabs_ui_fixes_and_css_contracts():
    web_dir = Path(safe_comfyui.__file__).resolve().parent / "web"
    js_files = sorted(p.name for p in web_dir.glob("*.js"))
    assert js_files == ["model_hub.js"]

    js_text = (web_dir / "model_hub.js").read_text(encoding="utf-8")
    css_text = (web_dir / "model_hub.css").read_text(encoding="utf-8")

    # Dual registerSidebarTab entries
    assert js_text.count("registerSidebarTab(") >= 2
    assert '"safe-comfyui-model-download"' in js_text
    assert '"safe-comfyui-repo-manager"' in js_text

    # Move API & 3-state scope locking + Fail-Closed UI handling
    assert "/safe_comfyui/models/move" in js_text
    assert "_resolveLockedMoveScope" in js_text
    assert "syncBlocked" in js_text
    assert 'lockedScope: "both"' in js_text
    assert 'lockedScope: "local"' in js_text
    assert 'lockedScope: "remote"' in js_text

    # UI-1 / UI-3 / UI-4 / UI-5 / UI-7 contracts
    assert "compositionstart" in js_text and "compositionend" in js_text
    assert "updateProgressElementInPlace" in js_text
    assert "this.rootEl.innerHTML" not in js_text
    assert "AbortController" in js_text
    assert '"scroll"' in js_text and '"resize"' in js_text
    assert 'this.state.syncFilter = "all"' in js_text
    assert 'm.sync_status === "remote_only"' in js_text

    # UI-6 CSS fixes
    assert ".scy-select option" in css_text
    assert ".scy-transfer-top .scy-model-name" in css_text
    assert ".scy-model-meta span" in css_text
    assert "overflow-wrap: anywhere" in css_text

    # Gate 2 regression: partial move preserves managerError across loadLocalModels refresh
    assert "preserveError" in js_text
    assert "loadLocalModels(true, { preserveError: true })" in js_text
    assert "loadLocalModels(true, { preserveError: newlyPartialFailed.length > 0 })" in js_text


# ---------------------------------------------------------------------------
# 6. Gate 2 Regression Probes (bypass, stale cache, case rename)
# ---------------------------------------------------------------------------


def test_gate2_forged_remote_relative_path_and_stale_cache_fail_closed(
    isolated_comfy_dirs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    models_root = isolated_comfy_dirs["models"]
    te_dir = models_root / "text_encoders"
    te_dir.mkdir(parents=True, exist_ok=True)
    patched = dict(folder_paths.folder_names_and_paths)
    patched["text_encoders"] = ([str(te_dir)], set(folder_paths.supported_pt_extensions))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", patched)

    (isolated_comfy_dirs["checkpoints"] / "synced_guard.senc").write_bytes(b"SENC_GUARD")
    safe_comfyui.configure(
        primary_repo="alice/vault",
        primary_repo_provider="huggingface",
        hf_token="hf_GATE2_TOKEN",
    )
    app, _mgr, cache = _setup_isolated_hub_app(monkeypatch)

    should_fail = False

    async def _inspect(*args, **kwargs):
        if should_fail:
            raise RuntimeError("refresh failed")
        return repo_providers.RepoInspectResult(
            provider="huggingface",
            repo_id="alice/vault",
            revision="main",
            endpoint="https://huggingface.co",
            mode="scy_models",
            files=[_make_repo_file("checkpoints", "synced_guard.senc")],
            categories=["checkpoints"],
        )

    monkeypatch.setattr(model_hub, "inspect_repository", _inspect)

    async def _run():
        nonlocal should_fail
        async with TestClient(TestServer(app)) as client:
            # 1. Warm cache via initial inspect
            res, err = await cache.get(force_refresh=True)
            assert res is not None and err is None

            # Forging nonexistent remote_relative_path with scope="local" on synced model must return 400
            r_bypass = await client.post("/safe_comfyui/models/move", json={
                "scope": "local",
                "src_category": "checkpoints",
                "relative_path": "synced_guard.senc",
                "remote_relative_path": "nonexistent.senc",
                "dst_category": "text_encoders",
            })
            assert r_bypass.status == 400

            # Forging nonexistent remote_relative_path with scope="both" must return 404
            r_missing_remote = await client.post("/safe_comfyui/models/move", json={
                "scope": "both",
                "src_category": "checkpoints",
                "relative_path": "synced_guard.senc",
                "remote_relative_path": "nonexistent.senc",
                "dst_category": "text_encoders",
            })
            assert r_missing_remote.status == 404

            # 2. Failed force_refresh must clear stale cache so subsequent move fails closed with 502
            should_fail = True
            res2, err2 = await cache.get(force_refresh=True)
            assert res2 is None and err2 is not None

            r_fail_closed = await client.post("/safe_comfyui/models/move", json={
                "scope": "local",
                "src_category": "checkpoints",
                "relative_path": "synced_guard.senc",
                "dst_category": "text_encoders",
            })
            assert r_fail_closed.status == 502

    asyncio.run(_run())


def test_gate2_windows_case_only_rename_succeeds_while_exact_same_rejects(
    isolated_comfy_dirs: dict[str, Path],
):
    ckpt_dir = isolated_comfy_dirs["checkpoints"]
    src_file = ckpt_dir / "FooCase.safetensors"
    src_file.write_bytes(b"CASE_RENAME_PAYLOAD")

    # Identical exact case & path must still raise ValueError
    with pytest.raises(ValueError):
        model_hub.move_local_model(
            src_category="checkpoints",
            relative_path="FooCase.safetensors",
            dst_category="checkpoints",
            dst_relative_path="FooCase.safetensors",
        )

    # Case-only rename must succeed even when os.path.normcase matches on Windows
    res = model_hub.move_local_model(
        src_category="checkpoints",
        relative_path="FooCase.safetensors",
        dst_category="checkpoints",
        dst_relative_path="foocase.safetensors",
    )
    assert res["dst_relative_path"] == "foocase.safetensors"
    assert Path(res["dst_path"]).name == "foocase.safetensors"
    assert (ckpt_dir / "foocase.safetensors").read_bytes() == b"CASE_RENAME_PAYLOAD"


def test_gate2_primary_repo_cache_invalidate_during_inflight_get_no_stale_writeback(
    monkeypatch: pytest.MonkeyPatch,
):
    """If PrimaryRepoCache.invalidate() runs while get() is awaiting inspect_repository,
    the stale pre-invalidation result must NOT be written back into the cache."""
    safe_comfyui.configure(
        primary_repo="alice/vault",
        primary_repo_provider="huggingface",
        hf_token="hf_CACHE_RACE_TOKEN",
    )
    cache = model_hub.PrimaryRepoCache()

    async def _run():
        step = 0
        inflight = asyncio.Event()
        gate = asyncio.Event()

        async def _racing_inspect(*args, **kwargs):
            nonlocal step
            step += 1
            if step == 1:
                inflight.set()
                await gate.wait()
                return repo_providers.RepoInspectResult(
                    provider="huggingface",
                    repo_id="alice/vault",
                    revision="main",
                    endpoint="https://huggingface.co",
                    mode="scy_models",
                    files=[_make_repo_file("checkpoints", "stale_before_move.senc")],
                    categories=["checkpoints"],
                )
            return repo_providers.RepoInspectResult(
                provider="huggingface",
                repo_id="alice/vault",
                revision="main",
                endpoint="https://huggingface.co",
                mode="scy_models",
                files=[_make_repo_file("text_encoders", "fresh_after_move.senc")],
                categories=["text_encoders"],
            )

        monkeypatch.setattr(model_hub, "inspect_repository", _racing_inspect)

        get_task = asyncio.create_task(cache.get(force_refresh=True))
        await inflight.wait()
        cache.invalidate()
        gate.set()
        await get_task

        res, err = await cache.get(force_refresh=False)
        assert err is None and res is not None
        assert [f.path for f in res.files] == ["scy_models/text_encoders/fresh_after_move.senc"]

    asyncio.run(_run())


def test_gate2_git_askpass_special_chars_and_noninteractive_gcm_guard(tmp_path: Path):
    """Verify GIT_ASKPASS roundtrips special characters without leakage and disables GCM GUI popups."""
    import http.server
    import socketserver
    import threading

    git_exe = shutil.which("git")
    if not git_exe:
        pytest.skip("git CLI not available")

    special_tokens = [
        "tok_%PATH%_test",
        "tok_&whoami",
        'tok_"quoted"',
        "tok_'single'",
        "tok_!bang!test!",
        "tok with spaces and %ENV% & | ^ ( ) !",
    ]

    class _AuthCaptureHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            auth = self.headers.get("Authorization")
            if auth:
                self.server.auths.append(auth)
            body = b"Unauthorized\n"
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="SafeComfyTest"')
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    for tok in special_tokens:
        with socketserver.TCPServer(("127.0.0.1", 0), _AuthCaptureHandler) as httpd:
            httpd.auths = []
            port = httpd.server_address[1]
            srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            srv_thread.start()
            try:
                with repo_providers._git_askpass_env(
                    tok,
                    extra_env={"GCM_INTERACTIVE": "never"},
                ) as env_ov:
                    # Script on disk must not contain plaintext token
                    askpass_path = Path(env_ov["GIT_ASKPASS"])
                    assert tok not in askpass_path.read_text(encoding="utf-8")

                    res = repo_providers._run_git_sync(
                        ["-c", "credential.helper=", "ls-remote", f"http://127.0.0.1:{port}/org/repo.git"],
                        cwd=str(tmp_path),
                        timeout=15,
                        env_overrides=env_ov,
                    )
                    decoded = [
                        base64.b64decode(a[6:].strip()).decode("utf-8", errors="replace")
                        for a in httpd.auths
                        if a.startswith("Basic ")
                    ]
                    expected_cred = f"oauth2:{tok}"
                    assert expected_cred in decoded
                    assert tok not in (res.stderr or "")
                    assert tok not in (res.stdout or "")
                    expected_b64 = base64.b64encode(expected_cred.encode("utf-8")).decode("ascii")
                    assert expected_b64 not in (res.stderr or "")
            finally:
                httpd.shutdown()

    # Non-interactive guard: _git_askpass_env must set GCM_INTERACTIVE=never so Windows
    # Git Credential Manager never pops up a GUI modal on HTTP 401.
    with repo_providers._git_askpass_env("tok_guard_check") as default_env:
        assert default_env.get("GCM_INTERACTIVE") == "never"


