"""HTTP API routes for Safe-ComfyUI Model Hub (local scan, repo/Civitai inspect, parallel download/upload)."""

from __future__ import annotations

import logging
from typing import Any

from aiohttp import web

import safe_comfyui
from safe_comfyui.model_hub import (
    PrimaryRepoUnavailableError,
    TransferConflictError,
    get_local_and_primary_models,
    transfer_manager,
)
from safe_comfyui.repo_providers import inspect_repository

logger = logging.getLogger("safe_comfyui.model_hub_routes")


def _json_error(message: str, status: int = 400) -> web.Response:
    return web.json_response({"error": message}, status=status)


def _parse_optional_path_index(body: dict[str, Any], key: str) -> int | None:
    raw = body.get(key)
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"{key} 必须为非负整数")
    return raw


def _parse_bool_flag(raw: Any, *, field_name: str = "overwrite", default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        lower = raw.strip().lower()
        if lower in ("true", "1", "yes"):
            return True
        if lower in ("false", "0", "no"):
            return False
        raise ValueError(f"{field_name} 必须为布尔值")
    raise ValueError(f"{field_name} 必须为布尔值")


def add_routes(routes: web.RouteTableDef) -> None:
    """Register Safe-ComfyUI Model Hub endpoints on PromptServer.routes."""

    @routes.get("/safe_comfyui/models/local")
    async def get_local_models(request: web.Request) -> web.Response:
        refresh_param = (request.query.get("refresh_primary") or "").strip().lower()
        refresh_primary = refresh_param in ("1", "true", "yes")
        try:
            payload = await get_local_and_primary_models(refresh_primary=refresh_primary)
            return web.json_response(payload)
        except Exception as exc:
            logger.exception("Failed to scan local/primary models")
            return _json_error(str(exc), status=500)

    @routes.post("/safe_comfyui/models/repo/inspect")
    async def post_inspect_repo(request: web.Request) -> web.Response:
        try:
            body: dict[str, Any] = await request.json()
        except Exception:
            return _json_error("请求体必须是有效的 JSON", status=400)

        repo_input = str(body.get("repo") or "").strip()
        if not repo_input:
            return _json_error("请提供仓库地址或 Civitai 链接", status=400)

        provider = str(body.get("provider") or "auto").strip()
        mode = str(body.get("mode") or "extensions").strip()
        revision = str(body.get("revision") or "").strip() or None
        endpoint = str(body.get("endpoint") or "").strip() or None
        token = str(body.get("token") or "").strip() or None

        try:
            result = await inspect_repository(
                repo_input,
                provider=provider,
                mode=mode,
                revision=revision,
                endpoint=endpoint,
                token=token,
            )
            return web.json_response(result.to_dict())
        except ValueError as exc:
            return _json_error(str(exc), status=400)
        except Exception as exc:
            logger.warning("Repo inspect failed (%s): %s", repo_input, exc)
            return _json_error(str(exc), status=502)

    @routes.post("/safe_comfyui/models/download")
    async def post_start_download(request: web.Request) -> web.Response:
        try:
            body: dict[str, Any] = await request.json()
            if not isinstance(body, dict):
                return _json_error("请求体必须是 JSON 对象", status=400)
        except Exception:
            return _json_error("请求体必须是有效的 JSON", status=400)

        provider = str(body.get("provider") or "huggingface").strip().lower()
        download_url = str(body.get("download_url") or "").strip()
        target_category = str(body.get("target_category") or "").strip()
        relative_subpath = str(body.get("relative_subpath") or body.get("name") or "").strip()
        token = str(body.get("token") or "").strip() or None
        expected_size = body.get("size")
        if expected_size is not None:
            try:
                expected_size = int(expected_size)
            except (TypeError, ValueError):
                expected_size = None

        if not download_url:
            return _json_error("缺少 download_url", status=400)
        if not target_category:
            return _json_error("缺少目标分类 target_category", status=400)
        if not relative_subpath:
            return _json_error("缺少目标文件名 relative_subpath", status=400)

        try:
            overwrite = _parse_bool_flag(body.get("overwrite", False), field_name="overwrite")
            path_index = _parse_optional_path_index(body, "path_index")
            task = await transfer_manager.start_download(
                provider=provider,
                download_url=download_url,
                target_category=target_category,
                relative_subpath=relative_subpath,
                token=token,
                expected_size=expected_size,
                overwrite=overwrite,
                path_index=path_index,
            )
            return web.json_response({"task": task.to_dict()})
        except (FileExistsError, TransferConflictError) as exc:
            return _json_error(str(exc), status=409)
        except ValueError as exc:
            return _json_error(str(exc), status=400)
        except Exception as exc:
            logger.exception("Failed to start download")
            return _json_error(str(exc), status=500)

    @routes.post("/safe_comfyui/models/upload")
    async def post_start_upload(request: web.Request) -> web.Response:
        try:
            body: dict[str, Any] = await request.json()
            if not isinstance(body, dict):
                return _json_error("请求体必须是 JSON 对象", status=400)
        except Exception:
            return _json_error("请求体必须是有效的 JSON", status=400)

        category = str(body.get("category") or "").strip()
        relative_path = str(body.get("relative_path") or "").strip()
        upload_mode = str(body.get("upload_mode") or "raw").strip().lower()
        commit_message = str(body.get("commit_message") or "").strip() or None

        if not category or not relative_path:
            return _json_error("缺少 category 或 relative_path", status=400)

        try:
            path_index = _parse_optional_path_index(body, "path_index")
            task = await transfer_manager.start_upload(
                category=category,
                relative_path=relative_path,
                upload_mode=upload_mode,
                commit_message=commit_message,
                path_index=path_index,
            )
            return web.json_response({"task": task.to_dict()})
        except FileNotFoundError as exc:
            return _json_error(str(exc), status=404)
        except TransferConflictError as exc:
            return _json_error(str(exc), status=409)
        except ValueError as exc:
            return _json_error(str(exc), status=400)
        except RuntimeError as exc:
            return _json_error(str(exc), status=400)
        except Exception as exc:
            logger.exception("Failed to start upload")
            return _json_error(str(exc), status=500)

    @routes.post("/safe_comfyui/models/move")
    async def post_move_model(request: web.Request) -> web.Response:
        try:
            body: dict[str, Any] = await request.json()
            if not isinstance(body, dict):
                return _json_error("请求体必须是 JSON 对象", status=400)
        except Exception:
            return _json_error("请求体必须是有效的 JSON", status=400)

        scope = str(body.get("scope") or "").strip().lower()
        src_category = str(body.get("src_category") or "").strip()
        relative_path = str(body.get("relative_path") or "")
        dst_category = str(body.get("dst_category") or "").strip()

        if not scope or not src_category or not relative_path.strip() or not dst_category:
            return _json_error("缺少必填字段: scope / src_category / relative_path / dst_category", status=400)

        raw_dst_rel = body.get("dst_relative_path")
        dst_relative_path = str(raw_dst_rel) if raw_dst_rel is not None else None
        remote_relative_path = str(body.get("remote_relative_path")).strip() if body.get("remote_relative_path") else None
        dst_remote_relative_path = (
            str(body.get("dst_remote_relative_path")).strip() if body.get("dst_remote_relative_path") else None
        )
        commit_message = str(body.get("commit_message") or "").strip() or None

        try:
            overwrite = _parse_bool_flag(body.get("overwrite", False), field_name="overwrite")
            src_path_index = _parse_optional_path_index(body, "src_path_index")
            dst_path_index = _parse_optional_path_index(body, "dst_path_index")
            result = await transfer_manager.start_move(
                scope=scope,
                src_category=src_category,
                relative_path=relative_path,
                dst_category=dst_category,
                dst_relative_path=dst_relative_path,
                src_path_index=src_path_index,
                dst_path_index=dst_path_index,
                remote_relative_path=remote_relative_path,
                dst_remote_relative_path=dst_remote_relative_path,
                overwrite=overwrite,
                commit_message=commit_message,
            )
            if isinstance(result, dict):
                return web.json_response(result, status=200)
            return web.json_response({"mode": "async", "task": result.to_dict()}, status=202)
        except ValueError as exc:
            return _json_error(str(exc), status=400)
        except FileNotFoundError as exc:
            return _json_error(str(exc), status=404)
        except (FileExistsError, TransferConflictError) as exc:
            return _json_error(str(exc), status=409)
        except (PrimaryRepoUnavailableError, RuntimeError) as exc:
            return _json_error(str(exc), status=502)
        except Exception as exc:
            logger.exception("Failed to move model")
            return _json_error(str(exc), status=500)

    @routes.get("/safe_comfyui/models/transfers")
    async def get_transfers(request: web.Request) -> web.Response:
        return web.json_response({
            "tasks": transfer_manager.list_tasks(),
            "primary_repo": safe_comfyui.get_primary_repo_info(),
        })

    @routes.post("/safe_comfyui/models/transfers/{task_id}/cancel")
    async def post_cancel_transfer(request: web.Request) -> web.Response:
        task_id = request.match_info.get("task_id", "").strip()
        if not task_id:
            return _json_error("缺少 task_id", status=400)
        task = await transfer_manager.cancel_task(task_id)
        if task is None:
            return _json_error("未找到对应的传输任务", status=404)
        return web.json_response({"task": task.to_dict()})
