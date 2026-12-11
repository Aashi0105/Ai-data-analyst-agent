"""
tests/test_demo_hardening.py
----------------------------
Tests for DEMO_MODE, bounded IP rate limiting, TRUST_PROXY_HOPS,
PROCESS_MINING_MAX_UPLOAD_MB, global GEMINI_DAILY_CAP, and METRICS_ADMIN_TOKEN.
All tests run offline with mocked Gemini / zero real network calls.
"""

import io
from fastapi.testclient import TestClient
import pytest
from starlette.requests import Request

import backend.main as backend_main
from backend.main import app, DATASET_STORE
from backend.rate_limit import (
    BoundedIPRateLimiter,
    DailyGeminiCap,
    get_client_ip,
    is_demo_mode,
)


@pytest.fixture(autouse=True)
def forbid_real_gemini_and_clear_store(monkeypatch):
    """Prevent any real Gemini network calls during hardening tests and keep store isolated."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("DEMO_MODE", raising=False)
    monkeypatch.delenv("METRICS_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("GEMINI_DAILY_CAP", raising=False)
    monkeypatch.delenv("PROCESS_MINING_MAX_UPLOAD_MB", raising=False)
    monkeypatch.delenv("TRUST_PROXY_HEADERS", raising=False)
    monkeypatch.delenv("TRUST_PROXY_HOPS", raising=False)

    from google import genai

    def _forbid_client(*args, **kwargs):
        raise AssertionError("Real Gemini network calls are forbidden in tests.")

    monkeypatch.setattr(genai, "Client", _forbid_client)
    DATASET_STORE.clear()
    yield
    DATASET_STORE.clear()


@pytest.fixture
def client():
    return TestClient(app)


def _make_request(client_host: str = "198.51.100.1", xff: str = "") -> Request:
    headers = []
    if xff:
        headers.append((b"x-forwarded-for", xff.encode("ascii")))
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": headers,
        "client": (client_host, 12345),
    }
    return Request(scope)


def test_health_default_vs_demo_mode_hides_datasets_in_memory(client, monkeypatch):
    """GET /api/health returns demo_mode=False with datasets_in_memory by default, and hides it in DEMO_MODE."""
    res_default = client.get("/api/health")
    assert res_default.status_code == 200
    body_default = res_default.json()
    assert body_default["demo_mode"] is False
    assert "datasets_in_memory" in body_default

    monkeypatch.setenv("DEMO_MODE", "true")
    res_demo = client.get("/api/health")
    assert res_demo.status_code == 200
    body_demo = res_demo.json()
    assert body_demo["demo_mode"] is True
    assert "datasets_in_memory" not in body_demo


def test_demo_mode_strict_parsing(monkeypatch):
    """Only 'true', '1', and 'yes' (case-insensitive) enable DEMO_MODE."""
    for truthy in ("true", "TRUE", " 1 ", "Yes"):
        monkeypatch.setenv("DEMO_MODE", truthy)
        assert is_demo_mode() is True

    for falsy in ("", "false", "0", "no", "on", "enabled", "2"):
        monkeypatch.setenv("DEMO_MODE", falsy)
        assert is_demo_mode() is False


def test_demo_mode_blocks_custom_upload_and_analyze_with_403(client, monkeypatch):
    """In DEMO_MODE, custom uploads and POST /api/analyze return 403 and never touch Gemini or sandbox."""
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setattr(
        backend_main.DataAnalystAgent,
        "generate_code",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Agent must not run in DEMO_MODE")),
    )

    csv_bytes = b"region,revenue\nNorth,100\nSouth,200\n"
    res_upload = client.post(
        "/api/datasets/upload",
        files={"file": ("sales.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert res_upload.status_code == 403
    detail_upload = res_upload.json()["detail"].lower()
    assert "saved examples" in detail_upload
    assert "event log analysis" in detail_upload

    res_analyze = client.post(
        "/api/analyze",
        json={"dataset_id": "any-id", "question": "What is total revenue?"},
    )
    assert res_analyze.status_code == 403
    assert "disabled in the public demo" in res_analyze.json()["detail"].lower()


def test_demo_mode_allows_sample_examples_and_process_mining_without_gemini(client, monkeypatch):
    """In DEMO_MODE, sample dataset, saved examples, and process mining work without calling Gemini."""
    monkeypatch.setenv("DEMO_MODE", "true")

    res_sample = client.post("/api/datasets/sample")
    assert res_sample.status_code == 200
    assert res_sample.json()["num_rows"] > 0

    res_examples = client.get("/api/examples")
    assert res_examples.status_code == 200
    assert len(res_examples.json()) == 5

    pm_csv = (
        b"case_id,activity,timestamp\n"
        b"C1,Submit,2026-01-01 10:00:00\n"
        b"C1,Approve,2026-01-01 10:15:00\n"
    )
    res_pm = client.post(
        "/process-mining/analyze",
        files={"file": ("pm.csv", io.BytesIO(pm_csv), "text/csv")},
    )
    assert res_pm.status_code == 200
    assert res_pm.json()["total_cases"] == 1
    assert res_pm.json()["insights"]["status"] == "unavailable"


def test_rate_limiter_enforces_ip_limits_and_bounds_memory():
    """BoundedIPRateLimiter prunes stale entries and caps total tracked IPs."""
    now = [1000.0]
    limiter = BoundedIPRateLimiter(
        max_tracked_ips=3,
        window_seconds=60.0,
        time_fn=lambda: now[0],
    )

    assert limiter.check_and_record("pm", "10.0.0.1", limit=2) == (True, 0)
    assert limiter.check_and_record("pm", "10.0.0.1", limit=2) == (True, 0)
    allowed, retry_after = limiter.check_and_record("pm", "10.0.0.1", limit=2)
    assert allowed is False
    assert retry_after >= 1

    # Different IP has independent quota
    assert limiter.check_and_record("pm", "10.0.0.2", limit=2) == (True, 0)
    assert limiter.check_and_record("pm", "10.0.0.3", limit=2) == (True, 0)
    # Adding a 4th IP enforces cap of 3 tracked IPs
    assert limiter.check_and_record("pm", "10.0.0.4", limit=2) == (True, 0)
    assert limiter.tracked_count() <= 3

    # Advance past window: stale entries prune cleanly when a new IP arrives
    now[0] += 120.0
    assert limiter.check_and_record("pm", "10.0.0.5", limit=2) == (True, 0)
    assert limiter.tracked_count() == 1


def test_trust_proxy_headers_uses_rightmost_hops(monkeypatch):
    """X-Forwarded-For is ignored by default and selects TRUST_PROXY_HOPS from the right when enabled."""
    req = _make_request("10.0.0.99", "203.0.113.9, 198.51.100.42, 172.16.0.5")

    monkeypatch.setenv("TRUST_PROXY_HEADERS", "false")
    assert get_client_ip(req) == "10.0.0.99"

    monkeypatch.setenv("TRUST_PROXY_HEADERS", "true")
    monkeypatch.setenv("TRUST_PROXY_HOPS", "1")
    assert get_client_ip(req) == "172.16.0.5"

    monkeypatch.setenv("TRUST_PROXY_HOPS", "2")
    assert get_client_ip(req) == "198.51.100.42"

    # Insufficient hops falls back to direct socket host
    monkeypatch.setenv("TRUST_PROXY_HOPS", "5")
    assert get_client_ip(req) == "10.0.0.99"


def test_process_mining_rate_limit_and_custom_upload_mb_limit(client, monkeypatch):
    """Process mining enforces IP rate limit (429) and PROCESS_MINING_MAX_UPLOAD_MB (413)."""
    monkeypatch.setenv("RATE_LIMIT_PROCESS_MINING_PER_HOUR", "2")
    pm_csv = (
        b"case_id,activity,timestamp\n"
        b"C1,Start,2026-01-01 10:00:00\n"
        b"C1,End,2026-01-01 10:05:00\n"
    )
    for _ in range(2):
        res = client.post(
            "/process-mining/analyze",
            files={"file": ("ok.csv", io.BytesIO(pm_csv), "text/csv")},
        )
        assert res.status_code == 200

    res_limited = client.post(
        "/process-mining/analyze",
        files={"file": ("ok.csv", io.BytesIO(pm_csv), "text/csv")},
    )
    assert res_limited.status_code == 429
    assert "Retry-After" in res_limited.headers

    # Reset rate limiter and test PROCESS_MINING_MAX_UPLOAD_MB override
    from backend.rate_limit import reset_all_limiters
    reset_all_limiters()
    monkeypatch.setenv("PROCESS_MINING_MAX_UPLOAD_MB", "1")
    oversized = b"case_id,activity,timestamp\n" + (b"C1,Step,2026-01-01 10:00:00\n" * 45000)
    res_big = client.post(
        "/process-mining/analyze",
        files={"file": ("big.csv", io.BytesIO(oversized), "text/csv")},
    )
    assert res_big.status_code == 413
    assert "1 MiB" in res_big.json()["detail"]


def test_global_daily_gemini_cap_process_mining_fallback_and_reset(client, monkeypatch):
    """Process mining returns 'insights unavailable' without calling Gemini once GEMINI_DAILY_CAP is exhausted."""
    monkeypatch.setenv("GEMINI_KEY_IGNORED", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-unit-test-key")
    monkeypatch.setenv("GEMINI_DAILY_CAP", "1")

    call_count = {"n": 0}

    def fake_gemini(*args, **kwargs):
        call_count["n"] += 1
        return (
            '{"summary": "Total cases 1 and total events 2.", '
            '"recommendations": ['
            '{"action": "Investigate Start -> End (total 2 events).", "metric_basis": "total_events: 2"}, '
            '{"action": "Review Start -> End frequency.", "metric_basis": "Start -> End, frequency 1"}'
            ']}'
        )

    import process_mining.insights as pm_insights
    monkeypatch.setattr(pm_insights, "_call_gemini_for_insights", fake_gemini)

    pm_csv = (
        b"case_id,activity,timestamp\n"
        b"C1,Start,2026-01-01 10:00:00\n"
        b"C1,End,2026-01-01 10:05:00\n"
    )
    res1 = client.post(
        "/process-mining/analyze",
        files={"file": ("pm1.csv", io.BytesIO(pm_csv), "text/csv")},
    )
    assert res1.status_code == 200
    assert res1.json()["insights"]["status"] == "available"
    assert call_count["n"] == 1

    # Second call hits daily cap: Gemini must NOT be called and insights fall back cleanly
    res2 = client.post(
        "/process-mining/analyze",
        files={"file": ("pm2.csv", io.BytesIO(pm_csv), "text/csv")},
    )
    assert res2.status_code == 200
    assert res2.json()["insights"]["status"] == "unavailable"
    assert res2.json()["insights"]["message"] == "insights unavailable"
    assert call_count["n"] == 1

    # Verify DailyGeminiCap resets on a new UTC day
    day = ["2026-12-11"]
    cap = DailyGeminiCap(date_fn=lambda: day[0])
    assert cap.try_consume() is True
    assert cap.try_consume() is False
    day[0] = "2026-12-12"
    assert cap.try_consume() is True


def test_global_daily_gemini_cap_blocks_live_analyze(client, monkeypatch):
    """When DEMO_MODE=false and GEMINI_DAILY_CAP=1, live /api/analyze respects global cap gracefully."""
    monkeypatch.setenv("GEMINI_DAILY_CAP", "1")
    monkeypatch.setattr(
        backend_main,
        "generate_dataset_understanding",
        lambda df, profile: backend_main.generate_deterministic_fallback(profile),
    )
    orig_overview = backend_main.generate_dataset_overview
    monkeypatch.setattr(
        backend_main,
        "generate_dataset_overview",
        lambda df, profile, **kwargs: orig_overview(df, profile, use_gemini=False),
    )

    sample_res = client.post("/api/datasets/sample")
    assert sample_res.status_code == 200
    dataset_id = sample_res.json()["dataset_id"]

    # Both slots consumed? Only upload/sample consumed 2 if try_consume was called, so test cap=0->1 directly
    from backend.rate_limit import GEMINI_DAILY_LIMITER
    GEMINI_DAILY_LIMITER.reset()
    assert GEMINI_DAILY_LIMITER.try_consume() is True  # 1/1 used

    agent_called = {"flag": False}
    monkeypatch.setattr(
        backend_main.DataAnalystAgent,
        "generate_code",
        lambda *a, **kw: agent_called.__setitem__("flag", True),
    )
    res_capped = client.post(
        "/api/analyze",
        json={"dataset_id": dataset_id, "question": "Total revenue?"},
    )
    assert res_capped.status_code == 200
    assert res_capped.json()["quota_exhausted"] is True
    assert agent_called["flag"] is False


def test_metrics_summary_admin_token_and_demo_fail_closed(client, monkeypatch):
    """/api/metrics/summary requires METRICS_ADMIN_TOKEN when configured, and fails closed in DEMO_MODE without one."""
    # 1. DEMO_MODE without METRICS_ADMIN_TOKEN -> 403
    monkeypatch.setenv("DEMO_MODE", "true")
    assert client.get("/api/metrics/summary").status_code == 403

    # 2. METRICS_ADMIN_TOKEN set -> missing/wrong token rejected (403), Bearer & X-Admin-Token accepted (200)
    monkeypatch.setenv("METRICS_ADMIN_TOKEN", "secret-admin-token")
    assert client.get("/api/metrics/summary").status_code == 403
    assert client.get("/api/metrics/summary", headers={"Authorization": "Bearer wrong"}).status_code == 403

    res_bearer = client.get("/api/metrics/summary", headers={"Authorization": "Bearer secret-admin-token"})
    assert res_bearer.status_code == 200
    assert "total_uploads" in res_bearer.json()

    monkeypatch.setenv("DEMO_MODE", "false")
    res_header = client.get("/api/metrics/summary", headers={"X-Admin-Token": "secret-admin-token"})
    assert res_header.status_code == 200
