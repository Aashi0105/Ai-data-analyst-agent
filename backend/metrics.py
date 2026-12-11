import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

_DEFAULT_METRICS_PATH = (os.getenv("METRICS_LOG_FILE", "metrics_log.jsonl") or "metrics_log.jsonl").strip()
METRICS_FILE = Path(_DEFAULT_METRICS_PATH) if _DEFAULT_METRICS_PATH else Path("metrics_log.jsonl")
_lock = threading.Lock()
_logger = logging.getLogger("product_metrics")


def _stdout_logging_enabled() -> bool:
    return (os.getenv("METRICS_LOG_STDOUT", "true") or "true").strip().lower() in ("true", "1", "yes")


def _disk_logging_enabled() -> bool:
    raw = os.getenv("METRICS_LOG_FILE")
    if raw is not None and raw.strip() == "" and METRICS_FILE == Path("metrics_log.jsonl"):
        return False
    return True


def log_event(event_type: str, data: dict) -> None:
    """
    Log a product metric event as append-only JSON Lines (JSONL) and optional
    structured stdout JSON log. Thread-safe, O(1) append, fail-silent.
    """
    try:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event_type,
            **data,
        }
        serialized = json.dumps(entry, default=str)

        if _stdout_logging_enabled():
            _logger.info(serialized)

        if not _disk_logging_enabled():
            return

        with _lock:
            needs_leading_newline = False
            if METRICS_FILE.exists():
                try:
                    size = METRICS_FILE.stat().st_size
                    if size > 0:
                        with open(METRICS_FILE, "rb") as rf:
                            rf.seek(-1, os.SEEK_END)
                            if rf.read(1) != b"\n":
                                needs_leading_newline = True
                except OSError:
                    pass

            with open(METRICS_FILE, "a", encoding="utf-8") as f:
                if needs_leading_newline:
                    f.write("\n")
                f.write(serialized + "\n")
    except Exception:
        pass  # Never crash the main application


def load_metrics_entries(metrics_file: Path) -> List[Dict[str, Any]]:
    """
    Loads metric records from append-only JSONL files while remaining
    backwards-compatible with legacy JSON array files (metrics_log.json).
    Skips corrupt lines cleanly instead of failing.
    """
    if not metrics_file.exists():
        return []

    raw_text = metrics_file.read_text(encoding="utf-8", errors="ignore")
    stripped = raw_text.strip()
    if not stripped:
        return []

    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict)]
        except json.JSONDecodeError:
            pass

    entries: List[Dict[str, Any]] = []
    for line in raw_text.splitlines():
        line_str = line.strip()
        if not line_str:
            continue
        try:
            item = json.loads(line_str)
            if isinstance(item, dict):
                entries.append(item)
        except json.JSONDecodeError:
            continue
    return entries
