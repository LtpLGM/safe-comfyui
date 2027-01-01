import importlib.metadata
import os
import json
from aiohttp import web
import logging
from safe_comfyui import is_safe_mode
from safe_comfyui.encrypted_store import encrypted_store

_FALLBACK_INSTALLED_FRONTEND_VERSION = "1.24.1"


def _get_default_installed_version() -> str:
    try:
        return importlib.metadata.version("comfyui-frontend-package")
    except Exception:
        return _FALLBACK_INSTALLED_FRONTEND_VERSION


def _apply_default_settings(settings) -> dict:
    """Ensure Comfy.InstalledVersion is populated when missing so versioned
    frontend defaults (e.g. Comfy.LinkRelease.Action -> 'search box' since
    1.24.1) stay active even if comfy.settings.json is empty/imported while
    browser localStorage already has workflow drafts."""
    if not isinstance(settings, dict):
        settings = {}
    if not settings.get("Comfy.InstalledVersion"):
        settings = {
            **settings,
            "Comfy.InstalledVersion": _get_default_installed_version(),
        }
    return settings


class AppSettings():
    def __init__(self, user_manager):
        self.user_manager = user_manager

    def get_settings(self, request):
        try:
            file = self.user_manager.get_request_user_filepath(
                request,
                "comfy.settings.json"
            )
        except KeyError as e:
            logging.error("User settings not found.")
            raise web.HTTPUnauthorized() from e
        if is_safe_mode():
            if encrypted_store.isfile(file):
                try:
                    return _apply_default_settings(encrypted_store.read_json(file))
                except Exception:
                    logging.error(f"The user settings file is corrupted: {file}")
                    return _apply_default_settings({})
            return _apply_default_settings({})
        if os.path.isfile(file):
            try:
                with open(file) as f:
                    return _apply_default_settings(json.load(f))
            except:
                logging.error(f"The user settings file is corrupted: {file}")
                return _apply_default_settings({})
        else:
            return _apply_default_settings({})

    def save_settings(self, request, settings):
        file = self.user_manager.get_request_user_filepath(
            request, "comfy.settings.json")
        if is_safe_mode():
            encrypted_store.write_json(file, settings, indent=4)
            return
        with open(file, "w") as f:
            f.write(json.dumps(settings, indent=4))

    def add_routes(self, routes):
        @routes.get("/settings")
        async def get_settings(request):
            return web.json_response(self.get_settings(request))

        @routes.get("/settings/{id}")
        async def get_setting(request):
            value = None
            settings = self.get_settings(request)
            setting_id = request.match_info.get("id", None)
            if setting_id and setting_id in settings:
                value = settings[setting_id]
            return web.json_response(value)

        @routes.post("/settings")
        async def post_settings(request):
            settings = self.get_settings(request)
            new_settings = await request.json()
            self.save_settings(request, {**settings, **new_settings})
            return web.Response(status=200)

        @routes.post("/settings/{id}")
        async def post_setting(request):
            setting_id = request.match_info.get("id", None)
            if not setting_id:
                return web.Response(status=400)
            settings = self.get_settings(request)
            settings[setting_id] = await request.json()
            self.save_settings(request, settings)
            return web.Response(status=200)
