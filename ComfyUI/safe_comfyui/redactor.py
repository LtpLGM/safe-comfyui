"""Thread-safe prompt/workflow redaction for logs, streams, and error payloads."""

from __future__ import annotations

from collections import OrderedDict
import json
import logging
import re
import threading
import traceback
from typing import Any

REDACTED_TOKEN = "[REDACTED]"

# ComfyUI node inputs and structural keys that identify models, files, or node wiring
# rather than user prompt / conditioning text.
_EXCLUDED_INPUT_KEYS = frozenset({
    "class_type",
    "ckpt_name",
    "unet_name",
    "lora_name",
    "vae_name",
    "clip_name",
    "clip_name1",
    "clip_name2",
    "clip_name3",
    "clip_name4",
    "control_net_name",
    "style_model_name",
    "upscale_model_name",
    "model_name",
    "hypernetwork_name",
    "gligen_name",
    "ipadapter_name",
    "lbw_model",
    "pulid_file",
    "instantid_file",
    "ipadapter_model",
    "style_model_file",
    "clip_vision_file",
    "clip_vision_model",
    "lora_model",
    "insightface",
    "insightface_provider",
    "insightface_model_name",
    "model_name1",
    "model_name2",
    "model_name3",
    "stage_b",
    "stage_c",
    "provider",
    "bbox_detector",
    "cache_mode",
    "preset",
    "image",
    "mask",
    "video",
    "audio",
    "latent",
    "filename",
    "filename_prefix",
    "subfolder",
    "type",
    "sampler_name",
    "scheduler",
    "device",
    "dtype",
    "mode",
    "method",
    "format",
    "channel",
})

# Keys that are explicitly prompt/text/error-value fields when scrubbing objects.
_PROMPT_TEXT_KEYS = frozenset({
    "text",
    "prompt",
    "positive",
    "negative",
    "caption",
    "lyrics",
    "system_prompt",
    "user_prompt",
    "description",
    "query",
    "received_value",
})

_NON_SECRET_EXTENSIONS = (
    ".safetensors",
    ".ckpt",
    ".pt",
    ".pt2",
    ".pth",
    ".bin",
    ".pkl",
    ".sft",
    ".senc",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".avif",
    ".exr",
    ".svg",
    ".mp4",
    ".webm",
    ".wav",
    ".flac",
    ".mp3",
    ".ogg",
    ".opus",
    ".latent",
    ".glb",
    ".yaml",
    ".onnx",
)

_BENIGN_WORKFLOW_STRINGS = frozenset({
    "euler",
    "euler_ancestral",
    "heun",
    "dpm_2",
    "dpm_2_ancestral",
    "lms",
    "dpmpp_2s_ancestral",
    "dpmpp_sde",
    "dpmpp_2m",
    "dpmpp_2m_sde",
    "dpmpp_3m_sde",
    "ddim",
    "uni_pc",
    "normal",
    "karras",
    "exponential",
    "sgm_uniform",
    "simple",
    "ddim_uniform",
    "beta",
    "default",
    "enable",
    "disable",
    "enabled",
    "disabled",
    "randomize",
    "fixed",
    "increment",
    "decrement",
    "nearest",
    "bilinear",
    "bicubic",
    "lanczos",
    "area",
    "ComfyUI",
})

# Output/file reference keys that identify generated artifacts or media paths and must never be mangled
# when scrubbing output_ui / history outputs.
_PROTECTED_OUTPUT_REF_KEYS = frozenset({
    "filename",
    "subfolder",
    "type",
    "format",
    "id",
    "preview_id",
    "hash",
    "asset_hash",
    "mime_type",
    "content_type",
    "kind",
})

# Workflow node types whose widgets_values hold file/path prefixes or selectors rather than prompts.
_NON_PROMPT_WORKFLOW_NODE_TYPES = frozenset({
    "SaveImage",
    "PreviewImage",
    "SaveAnimatedWEBP",
    "SaveAnimatedPNG",
    "SaveVideo",
    "SaveWEBM",
    "SaveAudio",
    "SaveAudioMP3",
    "SaveAudioOpus",
    "SaveLatent",
    "LoadImage",
    "LoadImageMask",
    "LoadImageOutput",
    "LoadVideo",
    "LoadAudio",
    "LoadLatent",
    "Load3D",
    "Load3DAnimation",
    "CheckpointLoaderSimple",
    "CheckpointLoader",
    "LoraLoader",
    "LoraLoaderModelOnly",
    "VAELoader",
    "CLIPLoader",
    "DualCLIPLoader",
    "UNETLoader",
    "ControlNetLoader",
    "UpscaleModelLoader",
})

_ANNOTATED_SUFFIX_RE = re.compile(r"\s*\[(input|output|temp)\]\s*$", flags=re.IGNORECASE)

_CLAUSE_SPLIT_RE = re.compile(r"[\r\n,;]+")


def _is_link_ref(val: Any) -> bool:
    """Return True if val looks like a ComfyUI node link [node_id, slot_index]."""
    return (
        isinstance(val, list)
        and len(val) == 2
        and isinstance(val[0], str)
        and isinstance(val[1], int)
        and not isinstance(val[1], bool)
    )


def _looks_like_non_secret_selector(val: str) -> bool:
    stripped = val.strip()
    if not stripped:
        return True
    if stripped in _BENIGN_WORKFLOW_STRINGS:
        return True
    if stripped.lower().startswith("blake3:"):
        return True
    base = _ANNOTATED_SUFFIX_RE.sub("", stripped).strip()
    if base in _BENIGN_WORKFLOW_STRINGS:
        return True
    lower = base.lower()
    if lower.endswith(_NON_SECRET_EXTENSIONS) and "\n" not in stripped:
        return True
    return False


class PromptRedactor:
    """Thread-safe prompt/workflow pattern registry and redactor."""

    def __init__(self, max_patterns: int = 512) -> None:
        self._lock = threading.RLock()
        self._max_patterns = max(1, int(max_patterns))
        # OrderedDict[base_pattern, list_of_variants]
        self._patterns: OrderedDict[str, list[str]] = OrderedDict()
        self._regex: re.Pattern[str] | None = None
        self._dirty = False

    def clear(self) -> None:
        with self._lock:
            self._patterns.clear()
            self._regex = None
            self._dirty = False

    def has_patterns(self) -> bool:
        with self._lock:
            return bool(self._patterns)

    def _add_pattern_locked(self, pattern: str) -> None:
        if not pattern or pattern.isspace():
            return
        variants: list[str] = [pattern]
        json_ascii = json.dumps(pattern, ensure_ascii=True)[1:-1]
        if json_ascii and json_ascii not in variants:
            variants.append(json_ascii)
        json_utf8 = json.dumps(pattern, ensure_ascii=False)[1:-1]
        if json_utf8 and json_utf8 not in variants:
            variants.append(json_utf8)
        repr_form = repr(pattern)[1:-1]
        if repr_form and repr_form not in variants:
            variants.append(repr_form)

        if pattern in self._patterns:
            self._patterns.move_to_end(pattern)
        else:
            self._patterns[pattern] = variants
            while len(self._patterns) > self._max_patterns:
                self._patterns.popitem(last=False)
        self._dirty = True

    def _register_string_locked(self, raw: str) -> None:
        if not isinstance(raw, str) or not raw or raw.isspace():
            return
        if len(raw) >= 4:
            self._add_pattern_locked(raw)
        stripped = raw.strip()
        if len(stripped) >= 4 and stripped != raw:
            self._add_pattern_locked(stripped)
        for part in _CLAUSE_SPLIT_RE.split(raw):
            clause = part.strip()
            if len(clause) >= 6:
                self._add_pattern_locked(clause)

    def _extract_from_prompt_dict_locked(self, obj: Any, *, in_inputs: bool = False) -> None:
        if isinstance(obj, str):
            if in_inputs and not _looks_like_non_secret_selector(obj):
                self._register_string_locked(obj)
            return
        if isinstance(obj, (list, tuple)):
            if _is_link_ref(obj):
                return
            for item in obj:
                self._extract_from_prompt_dict_locked(item, in_inputs=in_inputs)
            return
        if not isinstance(obj, dict):
            return

        # Standard ComfyUI prompt graph node: {"class_type": ..., "inputs": {...}}
        if "inputs" in obj and isinstance(obj["inputs"], dict):
            for k, v in obj["inputs"].items():
                if k in _EXCLUDED_INPUT_KEYS:
                    continue
                if isinstance(v, str):
                    self._register_string_locked(v)
                else:
                    self._extract_from_prompt_dict_locked(v, in_inputs=True)
            return

        for k, v in obj.items():
            if k in ("class_type", "_meta") or k in _EXCLUDED_INPUT_KEYS:
                continue
            if isinstance(v, str):
                if k in _PROMPT_TEXT_KEYS or in_inputs:
                    self._register_string_locked(v)
                elif not _looks_like_non_secret_selector(v):
                    self._register_string_locked(v)
            else:
                self._extract_from_prompt_dict_locked(v, in_inputs=in_inputs)

    def _extract_from_extra_locked(self, obj: Any, *, in_widgets: bool = False) -> None:
        if isinstance(obj, str):
            if in_widgets and not _looks_like_non_secret_selector(obj):
                self._register_string_locked(obj)
            return
        if isinstance(obj, (list, tuple)):
            for item in obj:
                self._extract_from_extra_locked(item, in_widgets=in_widgets)
            return
        if not isinstance(obj, dict):
            return

        # Workflow node object
        if "widgets_values" in obj and isinstance(obj["widgets_values"], list):
            node_type = obj.get("type")
            if node_type not in _NON_PROMPT_WORKFLOW_NODE_TYPES:
                for item in obj["widgets_values"]:
                    self._extract_from_extra_locked(item, in_widgets=True)
            # Also check any explicit prompt/extra keys without touching type/slots
            for k, v in obj.items():
                if k in (
                    "id",
                    "type",
                    "pos",
                    "size",
                    "flags",
                    "order",
                    "mode",
                    "inputs",
                    "outputs",
                    "widgets_values",
                    "properties",
                    "color",
                    "bgcolor",
                    "title",
                ):
                    continue
                self._extract_from_extra_locked(v, in_widgets=False)
            return

        for k, v in obj.items():
            if k in (
                "class_type",
                "links",
                "groups",
                "version",
                "revision",
                "last_node_id",
                "last_link_id",
                "client_id",
            ) or k in _EXCLUDED_INPUT_KEYS:
                continue
            if isinstance(v, str):
                if k in _PROMPT_TEXT_KEYS:
                    self._register_string_locked(v)
                elif not _looks_like_non_secret_selector(v) and k not in ("name", "type", "id"):
                    self._register_string_locked(v)
            else:
                self._extract_from_extra_locked(v, in_widgets=False)

    def register_secret(self, secret: str | None) -> None:
        """Register an exact sensitive token/credential string for redaction."""
        if not isinstance(secret, str):
            return
        cleaned = secret.strip()
        if len(cleaned) < 4:
            return
        with self._lock:
            self._add_pattern_locked(cleaned)

    def register_prompt(self, prompt_dict: dict[str, Any] | None, extra_data: dict[str, Any] | None = None) -> None:
        """Extract and register prompt/workflow strings without splitting on spaces."""
        with self._lock:
            if prompt_dict:
                self._extract_from_prompt_dict_locked(prompt_dict, in_inputs=False)
            if extra_data:
                self._extract_from_extra_locked(extra_data, in_widgets=False)

    def _ensure_regex_locked(self) -> re.Pattern[str] | None:
        if not self._dirty:
            return self._regex
        if not self._patterns:
            self._regex = None
            self._dirty = False
            return None

        all_variants: set[str] = set()
        for variants in self._patterns.values():
            for v in variants:
                if v:
                    all_variants.add(v)
        if not all_variants:
            self._regex = None
            self._dirty = False
            return None

        sorted_variants = sorted(all_variants, key=len, reverse=True)
        self._regex = re.compile("|".join(re.escape(v) for v in sorted_variants))
        self._dirty = False
        return self._regex

    def redact_text(self, text: str) -> str:
        """Replace any registered secret patterns (and escaped forms) with [REDACTED]."""
        if not text or not isinstance(text, str):
            return text
        with self._lock:
            regex = self._ensure_regex_locked()
            if regex is None:
                return text
        return regex.sub(REDACTED_TOKEN, text)

    def redact_obj(self, obj: Any, *, redact_prompt_inputs: bool = False) -> Any:
        """Recursively redact strings in dicts/lists/tuples.

        When ``redact_prompt_inputs=True``, string inputs inside node ``inputs`` dicts
        (excluding ``class_type`` and model/image filename selectors) and workflow
        ``widgets_values`` / prompt fields are scrubbed even if short (<4 chars).
        """
        return self._redact_obj_impl(
            obj,
            redact_prompt_inputs=redact_prompt_inputs,
            in_node_inputs=False,
            in_workflow_widgets=False,
        )

    def _redact_obj_impl(
        self,
        obj: Any,
        *,
        redact_prompt_inputs: bool,
        in_node_inputs: bool,
        in_workflow_widgets: bool,
    ) -> Any:
        if isinstance(obj, str):
            if redact_prompt_inputs and (in_node_inputs or in_workflow_widgets):
                if in_workflow_widgets and _looks_like_non_secret_selector(obj):
                    return self.redact_text(obj)
                return REDACTED_TOKEN if obj else obj
            return self.redact_text(obj)

        if isinstance(obj, list):
            if _is_link_ref(obj):
                return list(obj)
            return [
                self._redact_obj_impl(
                    item,
                    redact_prompt_inputs=redact_prompt_inputs,
                    in_node_inputs=in_node_inputs,
                    in_workflow_widgets=in_workflow_widgets,
                )
                for item in obj
            ]

        if isinstance(obj, tuple):
            return tuple(
                self._redact_obj_impl(
                    item,
                    redact_prompt_inputs=redact_prompt_inputs,
                    in_node_inputs=in_node_inputs,
                    in_workflow_widgets=in_workflow_widgets,
                )
                for item in obj
            )

        if not isinstance(obj, dict):
            return obj

        out: dict[Any, Any] = {}
        is_workflow_node = "widgets_values" in obj and "type" in obj
        for k, v in obj.items():
            if k == "class_type":
                out[k] = v
                continue

            if not redact_prompt_inputs and k in _PROTECTED_OUTPUT_REF_KEYS and isinstance(v, str):
                out[k] = v
                continue

            if redact_prompt_inputs and k in _EXCLUDED_INPUT_KEYS and not is_workflow_node:
                out[k] = v
                continue

            if is_workflow_node and k in ("type", "id", "pos", "size", "flags", "order", "mode", "inputs", "outputs"):
                out[k] = v
                continue

            if k == "inputs" and isinstance(v, dict):
                out[k] = self._redact_obj_impl(
                    v,
                    redact_prompt_inputs=redact_prompt_inputs,
                    in_node_inputs=True,
                    in_workflow_widgets=False,
                )
                continue

            if is_workflow_node and k == "widgets_values" and isinstance(v, list):
                out[k] = self._redact_obj_impl(
                    v,
                    redact_prompt_inputs=redact_prompt_inputs,
                    in_node_inputs=False,
                    in_workflow_widgets=True,
                )
                continue

            if redact_prompt_inputs and k in _PROMPT_TEXT_KEYS and isinstance(v, str):
                out[k] = REDACTED_TOKEN if v else v
                continue

            out[k] = self._redact_obj_impl(
                v,
                redact_prompt_inputs=redact_prompt_inputs,
                in_node_inputs=in_node_inputs,
                in_workflow_widgets=in_workflow_widgets,
            )
        return out


redactor = PromptRedactor()


class RedactingLogFilter(logging.Filter):
    """Logging filter that scrubs registered prompt secrets from log records."""

    def __init__(self, redactor_instance: PromptRedactor | None = None) -> None:
        super().__init__()
        self._redactor = redactor_instance or redactor

    def filter(self, record: logging.LogRecord) -> bool:
        if not self._redactor.has_patterns():
            return True

        try:
            msg = record.getMessage()
        except Exception:
            msg = str(record.msg)
        redacted_msg = self._redactor.redact_text(msg)
        if redacted_msg != msg:
            record.msg = redacted_msg
            record.args = ()

        if record.exc_info and not record.exc_text:
            try:
                tb_text = "".join(traceback.format_exception(*record.exc_info))
                record.exc_text = self._redactor.redact_text(tb_text).rstrip("\r\n")
            except Exception:
                pass
        elif record.exc_text:
            record.exc_text = self._redactor.redact_text(record.exc_text)

        return True


def redact_stream_data(data: str, redactor_instance: PromptRedactor | None = None) -> str:
    """Redact a string chunk using the global (or provided) PromptRedactor."""
    target = redactor_instance or redactor
    return target.redact_text(data)


class LineRedactingBuffer:
    """Buffers incomplete lines so prompts split across write() chunks are still redacted."""

    def __init__(
        self,
        redactor_instance: PromptRedactor | None = None,
        max_buffer_chars: int = 65536,
        overlap_chars: int = 4096,
    ) -> None:
        self._redactor = redactor_instance or redactor
        self._max_buffer_chars = max(1024, int(max_buffer_chars))
        self._overlap_chars = min(self._max_buffer_chars // 2, max(128, int(overlap_chars)))
        self._lock = threading.Lock()
        self._buf = ""

    def feed(self, data: str) -> str:
        """Append chunk and return redacted complete lines (holding incomplete tail)."""
        if not data:
            return ""
        with self._lock:
            self._buf += data
            split_idx = -1

            last_nl = self._buf.rfind("\n")
            if last_nl != -1:
                split_idx = last_nl + 1

            # Also emit completed \r-terminated segments when followed by another character
            # (avoid splitting a trailing '\r' that might be the first byte of '\r\n').
            last_cr = self._buf.rfind("\r")
            if last_cr != -1 and last_cr < len(self._buf) - 1:
                if last_cr + 1 > split_idx:
                    split_idx = last_cr + 1

            if split_idx > 0:
                ready = self._buf[:split_idx]
                self._buf = self._buf[split_idx:]
                return self._redactor.redact_text(ready)

            if len(self._buf) > self._max_buffer_chars:
                cut = len(self._buf) - self._overlap_chars
                ready = self._buf[:cut]
                self._buf = self._buf[cut:]
                return self._redactor.redact_text(ready)

            return ""

    write = feed

    def flush(self) -> str:
        """Flush and redact any buffered incomplete line."""
        with self._lock:
            if not self._buf:
                return ""
            rem = self._buf
            self._buf = ""
            return self._redactor.redact_text(rem)

    def clear(self) -> None:
        with self._lock:
            self._buf = ""


__all__ = [
    "REDACTED_TOKEN",
    "PromptRedactor",
    "RedactingLogFilter",
    "LineRedactingBuffer",
    "redact_stream_data",
    "redactor",
]
