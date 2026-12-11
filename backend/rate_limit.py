"""
backend/rate_limit.py
---------------------
Dependency-light in-process demo-mode helpers, bounded-memory IP rate limiter,
and global daily Gemini call cap.

Deployment caveat:
  Counters live in Python process memory and assume single-worker Uvicorn (`--workers 1`).
  With N > 1 workers, each worker maintains independent counters unless replaced by a
  shared store such as Redis.
"""

from collections import OrderedDict, deque
from datetime import datetime, timezone
import math
import os
import threading
import time
from typing import Callable, Deque, Optional, Tuple
from fastapi import HTTPException, Request

WINDOW_SECONDS = 3600.0  # 1-hour sliding window
DEFAULT_MAX_TRACKED_IPS = 10_000


def is_demo_mode() -> bool:
    """Strictly enables demo mode only when DEMO_MODE is 'true', '1', or 'yes'."""
    return (os.getenv("DEMO_MODE", "") or "").strip().lower() in ("true", "1", "yes")


def _is_truthy(val: str) -> bool:
    return val.strip().lower() in ("true", "1", "yes")


def _parse_non_negative_int(env_name: str, default: int) -> int:
    raw = (os.getenv(env_name, "") or "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
        return max(0, parsed)
    except ValueError:
        return default


def get_client_ip(request: Request) -> str:
    """
    Extracts client IP from request.client.host.
    When TRUST_PROXY_HEADERS=true, inspects X-Forwarded-For TRUST_PROXY_HOPS
    hops from the right (default 1) to prevent client header spoofing.
    """
    direct_ip = request.client.host if (request.client and request.client.host) else "unknown"
    if not _is_truthy(os.getenv("TRUST_PROXY_HEADERS", "false") or "false"):
        return direct_ip

    hops = max(1, _parse_non_negative_int("TRUST_PROXY_HOPS", 1))
    xff = request.headers.get("x-forwarded-for", "")
    parts = [part.strip() for part in xff.split(",") if part.strip()]
    if len(parts) >= hops:
        return parts[-hops]
    return direct_ip


class BoundedIPRateLimiter:
    """Thread-safe, memory-bounded sliding-window IP rate limiter."""

    def __init__(
        self,
        max_tracked_ips: int = DEFAULT_MAX_TRACKED_IPS,
        window_seconds: float = WINDOW_SECONDS,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_tracked_ips = max(1, max_tracked_ips)
        self._window_seconds = float(window_seconds)
        self._time_fn = time_fn
        self._lock = threading.Lock()
        self._entries: OrderedDict[Tuple[str, str], Deque[float]] = OrderedDict()

    def _prune_stale_locked(self, now: float) -> None:
        cutoff = now - self._window_seconds
        stale_keys = [
            key for key, dq in self._entries.items()
            if not dq or dq[-1] <= cutoff
        ]
        for key in stale_keys:
            del self._entries[key]

    def check_and_record(
        self,
        bucket: str,
        client_ip: str,
        limit: int,
    ) -> Tuple[bool, int]:
        """
        Records a request for (bucket, client_ip) if within `limit`.
        Returns (allowed, retry_after_seconds). Zero/negative limit disables limiting.
        """
        if limit <= 0:
            return True, 0

        now = self._time_fn()
        cutoff = now - self._window_seconds
        key = (bucket, client_ip)

        with self._lock:
            dq = self._entries.get(key)
            if dq is not None:
                while dq and dq[0] <= cutoff:
                    dq.popleft()
                if len(dq) >= limit:
                    self._entries.move_to_end(key)
                    retry_after = max(1, int(math.ceil((dq[0] + self._window_seconds) - now)))
                    return False, retry_after
                dq.append(now)
                self._entries.move_to_end(key)
                return True, 0

            # New key: prune expired entries first and cap total tracked entries
            if len(self._entries) >= self._max_tracked_ips:
                self._prune_stale_locked(now)
            while len(self._entries) >= self._max_tracked_ips:
                self._entries.popitem(last=False)

            new_dq: Deque[float] = deque([now])
            self._entries[key] = new_dq
            return True, 0

    def tracked_count(self) -> int:
        with self._lock:
            return len(self._entries)

    def reset(self) -> None:
        with self._lock:
            self._entries.clear()


class DailyGeminiCap:
    """Thread-safe UTC daily counter capping outbound Gemini API calls."""

    def __init__(
        self,
        date_fn: Optional[Callable[[], str]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._date_fn = date_fn or (lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d"))
        self._current_date: str = self._date_fn()
        self._count: int = 0

    def current_usage(self) -> Tuple[str, int]:
        today = self._date_fn()
        with self._lock:
            if today != self._current_date:
                self._current_date = today
                self._count = 0
            return self._current_date, self._count

    def try_consume(self) -> bool:
        """
        Checks GEMINI_DAILY_CAP (0 = unlimited).
        Returns True and increments count if allowed, False when daily cap is exhausted.
        """
        cap = _parse_non_negative_int("GEMINI_DAILY_CAP", 0)
        if cap <= 0:
            return True

        today = self._date_fn()
        with self._lock:
            if today != self._current_date:
                self._current_date = today
                self._count = 0
            if self._count >= cap:
                return False
            self._count += 1
            return True

    def reset(self) -> None:
        with self._lock:
            self._current_date = self._date_fn()
            self._count = 0


RATE_LIMITER = BoundedIPRateLimiter()
GEMINI_DAILY_LIMITER = DailyGeminiCap()


def enforce_rate_limit(
    request: Request,
    bucket: str,
    env_var_name: str,
    default_limit: int,
) -> None:
    """Enforces per-IP hourly rate limit; raises HTTP 429 with Retry-After when exceeded."""
    limit = _parse_non_negative_int(env_var_name, default_limit)
    client_ip = get_client_ip(request)
    allowed, retry_after = RATE_LIMITER.check_and_record(bucket, client_ip, limit)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded for this endpoint. Please retry in {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )


def try_consume_gemini_call() -> bool:
    """Global daily cap guard shared across Data Exploration and Process Mining."""
    return GEMINI_DAILY_LIMITER.try_consume()


def reset_all_limiters() -> None:
    """Resets rate limiter and daily Gemini counter (for test isolation)."""
    RATE_LIMITER.reset()
    GEMINI_DAILY_LIMITER.reset()
