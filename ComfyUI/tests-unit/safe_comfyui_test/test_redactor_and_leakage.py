"""Tests for prompt/workflow redaction, stream line buffering, log filtering, and error scrubbing (R2)."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import execution
import nodes
import safe_comfyui
from comfy_execution.graph_utils import GraphBuilder
from safe_comfyui.redactor import (
    REDACTED_TOKEN,
    LineRedactingBuffer,
    PromptRedactor,
    RedactingLogFilter,
    redact_stream_data,
    redactor,
)

from safe_comfyui_test_helpers import CANARY_CLAUSE_CJK, CANARY_CLAUSE_EN, CANARY_PROMPT, COMFY_ROOT


# ---------------------------------------------------------------------------
# M1 Core Unit Tests: PromptRedactor, LineRedactingBuffer, RedactingLogFilter
# ---------------------------------------------------------------------------


def test_prompt_redactor_full_clauses_and_escaped_variants():
    r = PromptRedactor()
    prompt = {
        "1": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": f"{CANARY_CLAUSE_EN}, {CANARY_CLAUSE_CJK}\nsecond secret line here",
                "clip": ["2", 0],
            },
        },
        "2": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {
                "ckpt_name": "my_model_checkpoint.safetensors",
            },
        },
    }
    extra = {
        "extra_pnginfo": {
            "workflow": {
                "nodes": [
                    {
                        "id": 1,
                        "type": "CLIPTextEncode",
                        "widgets_values": [CANARY_PROMPT],
                    }
                ]
            }
        }
    }
    r.register_prompt(prompt, extra)

    # Full strings & clauses (English and CJK) must be redacted
    assert CANARY_PROMPT not in r.redact_text(f"Prompt was: {CANARY_PROMPT}")
    assert REDACTED_TOKEN in r.redact_text(f"Prompt was: {CANARY_PROMPT}")
    assert CANARY_CLAUSE_EN not in r.redact_text(f"clause={CANARY_CLAUSE_EN}")
    assert CANARY_CLAUSE_CJK not in r.redact_text(f"关键词={CANARY_CLAUSE_CJK}")
    assert "second secret line here" not in r.redact_text("debug: second secret line here")

    # JSON-escaped (ensure_ascii=True) and repr-escaped forms must also be redacted
    json_escaped = json.dumps(CANARY_PROMPT, ensure_ascii=True)[1:-1]
    assert "\\u" in json_escaped
    redacted_json = r.redact_text(f'{{"text": "{json_escaped}"}}')
    assert json_escaped not in redacted_json
    assert REDACTED_TOKEN in redacted_json

    # Structural fields / filenames must NOT be registered as secrets
    assert r.redact_text("CheckpointLoaderSimple") == "CheckpointLoaderSimple"
    assert r.redact_text("my_model_checkpoint.safetensors") == "my_model_checkpoint.safetensors"


def test_prompt_redactor_no_space_word_false_positives():
    r = PromptRedactor()
    r.register_prompt({
        "1": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "red fox loading model error occurred in forest"},
        }
    })

    # Full string is redacted
    assert r.redact_text("text=red fox loading model error occurred in forest") == f"text={REDACTED_TOKEN}"
    # Individual common English words separated by spaces must NOT be redacted in system logs
    assert r.redact_text("loading model complete, no error occurred") == "loading model complete, no error occurred"
    assert r.redact_text("fox color is red") == "fox color is red"


def test_prompt_redactor_redact_obj_short_inputs():
    r = PromptRedactor()
    payload = {
        "1": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "hi", "ckpt_name": "tiny.safetensors", "clip": ["2", 0]},
        },
        "workflow": {
            "nodes": [
                {
                    "id": 1,
                    "type": "CLIPTextEncode",
                    "widgets_values": ["ok", "euler"],
                }
            ]
        },
    }
    scrubbed = r.redact_obj(payload, redact_prompt_inputs=True)
    assert scrubbed["1"]["class_type"] == "CLIPTextEncode"
    assert scrubbed["1"]["inputs"]["ckpt_name"] == "tiny.safetensors"
    assert scrubbed["1"]["inputs"]["clip"] == ["2", 0]
    assert scrubbed["1"]["inputs"]["text"] == REDACTED_TOKEN
    assert scrubbed["workflow"]["nodes"][0]["widgets_values"] == [REDACTED_TOKEN, "euler"]


def test_line_redacting_buffer_split_chunk_writes():
    r = PromptRedactor()
    r.register_prompt({"1": {"class_type": "CLIPTextEncode", "inputs": {"text": CANARY_PROMPT}}})
    buf = LineRedactingBuffer(redactor_instance=r)

    # Split canary across 3 separate write() chunks before newline
    p1 = CANARY_PROMPT[:10]
    p2 = CANARY_PROMPT[10:25]
    p3 = CANARY_PROMPT[25:]
    assert buf.write(f"log prefix {p1}") == ""
    assert buf.write(p2) == ""
    emitted = buf.write(f"{p3} suffix\n")
    assert CANARY_PROMPT not in emitted
    assert p1 not in emitted
    assert p3 not in emitted
    assert emitted == f"log prefix {REDACTED_TOKEN} suffix\n"

    # Remaining incomplete buffer must be redacted on flush()
    assert buf.write(f"tail={p1}") == ""
    assert buf.write(p2 + p3) == ""
    flushed = buf.flush()
    assert CANARY_PROMPT not in flushed
    assert flushed == f"tail={REDACTED_TOKEN}"


def test_redacting_log_filter_messages_and_tracebacks():
    r = PromptRedactor()
    r.register_prompt({"1": {"class_type": "CLIPTextEncode", "inputs": {"text": CANARY_PROMPT}}})

    stream = io.StringIO()
    logger = logging.getLogger("safe_comfyui_test.redactor_filter")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.handlers.clear()
    handler = logging.StreamHandler(stream)
    handler.addFilter(RedactingLogFilter(r))
    logger.addHandler(handler)

    logger.info("Processing prompt: %s", CANARY_PROMPT)
    try:
        raise RuntimeError(f"Failure while handling {CANARY_PROMPT}")
    except RuntimeError:
        logger.exception("Caught failure for %s", CANARY_PROMPT)

    output = stream.getvalue()
    assert CANARY_PROMPT not in output
    assert REDACTED_TOKEN in output
    assert redact_stream_data(f"stream={CANARY_PROMPT}", r) == f"stream={REDACTED_TOKEN}"


# ---------------------------------------------------------------------------
# M2 Integration Tests: execution.py Scrubbing & app/logger.py Zero Disk Log
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_execution_validate_prompt_scrubs_canary_and_logs(caplog):
    safe_comfyui.configure(enabled=True, redact_prompts=True)
    secret_val = f"CANARY_VALIDATE_{CANARY_PROMPT}"
    prompt = {
        "1": {
            "class_type": "SaveImage",
            "inputs": {
                # Missing required 'images' and invalid non-string or invalid combo/value in another node
                "filename_prefix": "test",
            },
        },
        "2": {
            "class_type": "KSampler",
            "inputs": {
                "seed": secret_val,  # INT expected -> validation error with received_value!
                "steps": 1,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
    }
    redactor.register_prompt(prompt)

    with caplog.at_level(logging.ERROR):
        valid, error, _, node_errors = await execution.validate_prompt("p-val-1", prompt, None)

    assert not valid
    serialized = json.dumps({"error": error, "node_errors": node_errors}, ensure_ascii=False)
    assert secret_val not in serialized
    assert CANARY_PROMPT not in serialized
    assert secret_val not in caplog.text
    assert CANARY_PROMPT not in caplog.text


@pytest.mark.asyncio
async def test_execution_runtime_error_scrubs_current_inputs_and_traceback(caplog):
    safe_comfyui.configure(enabled=True, redact_prompts=True)
    secret_prompt = f"CANARY_RUNTIME_ERR_{CANARY_PROMPT}"

    class _DummyServer:
        def __init__(self):
            self.events: list[tuple[str, Any, Any]] = []
            self.client_id = None
            self.last_prompt_id = None
            self.last_node_id = None

        def send_sync(self, event, data, sid=None):
            self.events.append((event, data, sid))

        def queue_updated(self):
            pass

    # Build a prompt using SaveText with an invalid format or force an exception in a real node
    # Register a temporary test node in NODE_CLASS_MAPPINGS that raises with its prompt input
    class _ExplodingPromptNode:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"text": ("STRING", {"default": ""})}}

        RETURN_TYPES = ("STRING",)
        FUNCTION = "run"
        OUTPUT_NODE = True
        CATEGORY = "test"

        def run(self, text):
            raise ValueError(f"boom while encoding: {text}")

    nodes.NODE_CLASS_MAPPINGS["_SafeTestExplodingPromptNode"] = _ExplodingPromptNode
    try:
        dummy_server = _DummyServer()
        executor = execution.PromptExecutor(
            dummy_server,
            cache_type=execution.CacheType.NONE,
            cache_args={"lru": 0, "ram": 0, "ram_inactive": 0},
        )
        prompt = {
            "1": {
                "class_type": "_SafeTestExplodingPromptNode",
                "inputs": {"text": secret_prompt},
            }
        }
        redactor.register_prompt(prompt)

        with caplog.at_level(logging.ERROR):
            run = await executor.execute_async(prompt, "p-err-1", extra_data={"client_id": "c1"}, execute_outputs=["1"])

        assert not run.success
        err_events = [data for evt, data, _ in dummy_server.events if evt == "execution_error"]
        assert len(err_events) == 1
        err_payload_str = json.dumps(err_events[0], ensure_ascii=False)
        assert secret_prompt not in err_payload_str
        assert CANARY_PROMPT not in err_payload_str
        assert REDACTED_TOKEN in err_payload_str
        assert secret_prompt not in caplog.text
        assert CANARY_PROMPT not in caplog.text
    finally:
        nodes.NODE_CLASS_MAPPINGS.pop("_SafeTestExplodingPromptNode", None)


def test_app_logger_safe_mode_no_detail_log_and_split_chunk_redaction(tmp_path: Path):
    """Run app.logger.setup_logger in Safe Mode: stdout/stderr redact prompts while comfyui_detail.log stores SCLG ciphertext."""
    script = (
        "import logging, os, sys; "
        "import safe_comfyui; "
        "safe_comfyui.configure(enabled=True, redact_prompts=True); "
        "from safe_comfyui.redactor import redactor; "
        "from app import logger as app_logger; "
        "app_logger.setup_logger(log_level='INFO'); "
        f"secret = {CANARY_PROMPT!r}; "
        "redactor.register_prompt({'1': {'class_type': 'CLIPTextEncode', 'inputs': {'text': secret}}}); "
        "sys.stdout.write('split_start:' + secret[:12]); "
        "sys.stdout.write(secret[12:] + '\\n'); "
        "sys.stdout.flush(); "
        "logging.error('logged secret: %s', secret); "
        "assert os.path.exists('comfyui_detail.log'), 'encrypted comfyui_detail.log must exist in Safe Mode'; "
        "mem_logs = ''.join(entry['m'] for entry in (app_logger.get_logs() or [])); "
        "assert secret not in mem_logs, f'Leaked into in-memory logs: {mem_logs!r}'; "
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(COMFY_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    detail_log = tmp_path / "comfyui_detail.log"
    assert detail_log.exists()
    raw_disk = detail_log.read_bytes()
    from safe_comfyui.encrypted_log import decrypt_log_bytes, is_sclg_data

    assert is_sclg_data(raw_disk)
    assert CANARY_PROMPT.encode("utf-8") not in raw_disk
    decrypted = decrypt_log_bytes(raw_disk).decode("utf-8")
    assert f"logged secret: {CANARY_PROMPT}" in decrypted
    assert f"split_start:{CANARY_PROMPT}" in decrypted
    assert CANARY_PROMPT not in proc.stdout
    assert CANARY_PROMPT not in proc.stderr
    assert REDACTED_TOKEN in proc.stdout
    assert REDACTED_TOKEN in proc.stderr
