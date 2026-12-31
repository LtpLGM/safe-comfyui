from collections import deque
from datetime import datetime
import io
import logging
import os
import sys
import threading

import comfy.internal_logging
from safe_comfyui import get_config, is_safe_mode
from safe_comfyui.encrypted_log import EncryptedLogFileHandler
from safe_comfyui.redactor import LineRedactingBuffer, RedactingLogFilter

ANSI_NAMED_COLORS = {
    'black':   '\033[30m',
    'red':     '\033[31m',
    'green':   '\033[32m',
    'yellow':  '\033[33m',
    'blue':    '\033[34m',
    'magenta': '\033[35m',
    'cyan':    '\033[36m',
    'white':   '\033[37m',
}

ANSI_LEVEL_COLORS = {
    'DEBUG':    ANSI_NAMED_COLORS['cyan'],
    'DETAIL':   ANSI_NAMED_COLORS['blue'],
    'INFO':     ANSI_NAMED_COLORS['green'],
    'WARNING':  ANSI_NAMED_COLORS['yellow'],
    'ERROR':    ANSI_NAMED_COLORS['red'],
    'CRITICAL': ANSI_NAMED_COLORS['magenta'],
}

ANSI_RESET = '\033[0m'
ANSI_BOLD  = '\033[1m'


class ColoredFormatter(logging.Formatter):
    def format(self, record):
        color = ANSI_LEVEL_COLORS.get(record.levelname, '')
        bold  = ANSI_BOLD if record.levelno >= logging.WARNING else ''
        level_tag = f"{bold}{color}[{record.levelname}]{ANSI_RESET} "
        message = super().format(record)
        line_color = ANSI_NAMED_COLORS.get(getattr(record, 'color', ''), '')
        if line_color:
            return f"{level_tag}{line_color}{message}{ANSI_RESET}"
        return level_tag + message

logs = None
stdout_interceptor = None
stderr_interceptor = None
encrypted_log_handlers: list[EncryptedLogFileHandler] = []
_stream_emit_state = threading.local()


class _SafeModeRedactingFilter(RedactingLogFilter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not (is_safe_mode() and get_config().redact_prompts):
            return True
        return super().filter(record)


class _GuardedStreamHandler(logging.StreamHandler):
    """StreamHandler that marks thread-local state so LogInterceptor avoids duplicating logging records."""

    def emit(self, record: logging.LogRecord) -> None:
        prev = getattr(_stream_emit_state, "active", False)
        _stream_emit_state.active = True
        try:
            super().emit(record)
        finally:
            _stream_emit_state.active = prev


def _attach_redacting_filter(target) -> None:
    if isinstance(target, EncryptedLogFileHandler):
        return
    if not any(isinstance(f, RedactingLogFilter) for f in getattr(target, "filters", ())):
        target.addFilter(_SafeModeRedactingFilter())


def _mirror_raw_to_encrypted_logs(text: str) -> None:
    if not text or not encrypted_log_handlers:
        return
    if getattr(_stream_emit_state, "active", False):
        return
    for handler in list(encrypted_log_handlers):
        try:
            handler.write_raw_text(text)
        except Exception:
            pass


class LogInterceptor(io.TextIOWrapper):
    def __init__(self, stream,  *args, **kwargs):
        buffer = stream.buffer
        encoding = stream.encoding
        super().__init__(buffer, *args, **kwargs, encoding=encoding, line_buffering=stream.line_buffering)
        self._lock = threading.Lock()
        self._flush_callbacks = []
        self._logs_since_flush = []
        self._line_buffer = LineRedactingBuffer()

    @staticmethod
    def _append_log_entry_locked(self_logs_since_flush, text: str) -> None:
        entry = {"t": datetime.now().isoformat(), "m": text}
        self_logs_since_flush.append(entry)
        if logs is not None:
            if isinstance(text, str) and text.startswith("\r") and logs and not logs[-1]["m"].endswith("\n"):
                logs.pop()
            logs.append(entry)

    def write(self, data):
        if isinstance(data, str) and is_safe_mode() and get_config().redact_prompts:
            _mirror_raw_to_encrypted_logs(data)
            with self._lock:
                redacted = self._line_buffer.feed(data)
                if not redacted:
                    return len(data)
                self._append_log_entry_locked(self._logs_since_flush, redacted)
            super().write(redacted)
            return len(data)

        entry = {"t": datetime.now().isoformat(), "m": data}
        with self._lock:
            self._logs_since_flush.append(entry)

            # Simple handling for cr to overwrite the last output if it isnt a full line
            # else logs just get full of progress messages
            if logs is not None:
                if isinstance(data, str) and data.startswith("\r") and logs and not logs[-1]["m"].endswith("\n"):
                    logs.pop()
                logs.append(entry)
        return super().write(data)

    def flush(self):
        with self._lock:
            if is_safe_mode() and get_config().redact_prompts:
                rem = self._line_buffer.flush()
                if rem:
                    self._append_log_entry_locked(self._logs_since_flush, rem)
                    super().write(rem)
            super().flush()
            callbacks = list(self._flush_callbacks)
            if not callbacks:
                return
            pending = self._logs_since_flush
            self._logs_since_flush = []
        for cb in callbacks:
            cb(pending)
            pending = []

    def on_flush(self, callback):
        with self._lock:
            self._flush_callbacks.append(callback)


def reconfigure_logger_for_safe_mode():
    """Ensure stdout/stderr handlers redact prompts while disk file logs remain SCLG-encrypted."""
    logger = logging.getLogger()
    if is_safe_mode():
        # Remove any root-level RedactingLogFilter so EncryptedLogFileHandler receives full unredacted records
        for flt in list(logger.filters):
            if isinstance(flt, RedactingLogFilter):
                logger.removeFilter(flt)
        for handler in list(logger.handlers):
            if isinstance(handler, logging.FileHandler) and not isinstance(handler, EncryptedLogFileHandler):
                logger.removeHandler(handler)
                try:
                    handler.close()
                except Exception:
                    pass
        # Keep EncryptedLogFileHandler first so StreamHandler redaction never mutates records before encryption
        enc_handlers = [h for h in logger.handlers if isinstance(h, EncryptedLogFileHandler)]
        other_handlers = [h for h in logger.handlers if not isinstance(h, EncryptedLogFileHandler)]
        logger.handlers = enc_handlers + other_handlers
        for handler in other_handlers:
            _attach_redacting_filter(handler)


def get_logs():
    return logs


def on_flush(callback):
    if stdout_interceptor is not None:
        stdout_interceptor.on_flush(callback)
    if stderr_interceptor is not None:
        stderr_interceptor.on_flush(callback)


def get_log_level(level):
    return comfy.internal_logging.DETAIL if level == "DETAIL" else logging.getLevelName(level)


def setup_logger(log_level: str = 'INFO', file_outputs=None, capacity: int = 300, use_stdout: bool = False):
    global logs
    if logs:
        return

    # Override output streams and log to buffer
    logs = deque(maxlen=capacity)

    global stdout_interceptor
    global stderr_interceptor
    stdout_interceptor = sys.stdout = LogInterceptor(sys.stdout)
    stderr_interceptor = sys.stderr = LogInterceptor(sys.stderr)

    # Setup default global logger
    if file_outputs is None or (is_safe_mode() and get_config().encrypted_disk_log and not file_outputs):
        file_outputs = [('DETAIL', 'comfyui_detail.log')]
    if is_safe_mode() and not get_config().encrypted_disk_log:
        file_outputs = []
    logger = logging.getLogger()
    console_level = get_log_level(log_level)
    file_levels = [get_log_level(level) for level, _ in file_outputs]
    logger.setLevel(min([console_level, *file_levels]))

    formatter = ColoredFormatter("%(message)s")

    stream_handler = _GuardedStreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(console_level)

    if use_stdout:
        # Only errors and critical to stderr
        stream_handler.addFilter(lambda record: not record.levelno < logging.ERROR)

        # Lesser to stdout
        stdout_handler = _GuardedStreamHandler(sys.stdout)
        stdout_handler.setFormatter(formatter)
        stdout_handler.setLevel(console_level)
        stdout_handler.addFilter(lambda record: record.levelno < logging.ERROR)
        logger.addHandler(stdout_handler)

    logger.addHandler(stream_handler)

    for output_level, output_path in file_outputs:
        output_path = os.path.abspath(output_path)
        if is_safe_mode():
            try:
                output_handler = EncryptedLogFileHandler(output_path, encoding="utf-8")
            except OSError as e:
                logging.warning("Could not open encrypted %s log %s: %s", output_level, output_path, e)
                continue
            output_handler.setLevel(get_log_level(output_level))
            output_handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s"))
            logger.addHandler(output_handler)
            encrypted_log_handlers.append(output_handler)
            logging.info("Encrypted %s log: %s", output_level.title(), output_path)
        else:
            try:
                output_handler = logging.FileHandler(output_path, encoding="utf-8")
            except OSError as e:
                logging.warning("Could not open %s log %s: %s", output_level, output_path, e)
                continue
            output_handler.setLevel(get_log_level(output_level))
            output_handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s"))
            logger.addHandler(output_handler)
            logging.info("%s log: %s", output_level.title(), output_path)

    if is_safe_mode():
        reconfigure_logger_for_safe_mode()


STARTUP_WARNINGS = []


def log_startup_warning(msg):
    logging.warning(msg)
    STARTUP_WARNINGS.append(msg)


def print_startup_warnings():
    for s in STARTUP_WARNINGS:
        logging.warning(s)
    STARTUP_WARNINGS.clear()
