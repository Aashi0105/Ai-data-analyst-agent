"""
tests/test_metrics.py
---------------------
Tests for lightweight product metrics logging and GET /api/metrics/summary endpoint.
"""

import io
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

import backend.metrics as metrics_mod
from backend.metrics import log_event
from backend.main import app


def _read_jsonl_entries(path: Path):
    """Helper to parse valid JSON object lines from a JSONL metrics file."""
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line_str = line.strip()
        if not line_str:
            continue
        try:
            entries.append(json.loads(line_str))
        except json.JSONDecodeError:
            continue
    return entries


@pytest.fixture
def client():
    """Provides a TestClient for the FastAPI app."""
    return TestClient(app)


@pytest.fixture(autouse=True)
def cleanup_metrics():
    """Ensure any metrics_log.json created during a test is cleaned up before and after."""
    orig_path = metrics_mod.METRICS_FILE
    if metrics_mod.METRICS_FILE.exists():
        try:
            metrics_mod.METRICS_FILE.unlink()
        except OSError:
            pass
    yield
    metrics_mod.METRICS_FILE = orig_path
    if metrics_mod.METRICS_FILE.exists():
        try:
            metrics_mod.METRICS_FILE.unlink()
        except OSError:
            pass


def test_log_event_creates_file_with_correct_structure():
    """Call log_event and verify JSONL metrics file is created with valid JSON line and keys."""
    log_event("test_event", {"key": "value"})

    assert metrics_mod.METRICS_FILE.exists()
    data = _read_jsonl_entries(metrics_mod.METRICS_FILE)

    assert len(data) == 1
    entry = data[0]
    assert "timestamp" in entry
    assert entry.get("event") == "test_event"
    assert entry.get("key") == "value"


def test_log_event_appends_multiple_entries():
    """Call log_event twice with different events and verify entries are appended as JSONL lines."""
    log_event("event_one", {"data_a": 123})
    log_event("event_two", {"data_b": 456})

    assert metrics_mod.METRICS_FILE.exists()
    data = _read_jsonl_entries(metrics_mod.METRICS_FILE)

    assert len(data) == 2
    events = [entry.get("event") for entry in data]
    assert "event_one" in events
    assert "event_two" in events


def test_log_event_never_raises_on_bad_json():
    """Corrupt metrics file with invalid JSON and verify log_event appends valid JSONL without raising."""
    with open(metrics_mod.METRICS_FILE, "w", encoding="utf-8") as f:
        f.write("{invalid-json-content;;;}")

    # Must not raise
    log_event("recovered_event", {"status": "ok"})

    assert metrics_mod.METRICS_FILE.exists()
    data = _read_jsonl_entries(metrics_mod.METRICS_FILE)

    assert len(data) == 1
    assert data[0].get("event") == "recovered_event"


def test_log_event_never_raises_on_missing_dir():
    """Verify log_event fails silently and never raises even when METRICS_FILE is in a nonexistent directory."""
    orig_path = metrics_mod.METRICS_FILE
    try:
        metrics_mod.METRICS_FILE = Path("/nonexistent_directory_987654321/sub/metrics_log.json")
        # Must not raise
        log_event("test_missing_dir", {"payload": 1})
    finally:
        metrics_mod.METRICS_FILE = orig_path


def test_metrics_summary_endpoint_returns_zeros_when_no_file(client):
    """GET /api/metrics/summary returns HTTP 200 with all zeros when metrics_log.json does not exist."""
    if metrics_mod.METRICS_FILE.exists():
        metrics_mod.METRICS_FILE.unlink()

    response = client.get("/api/metrics/summary")
    assert response.status_code == 200
    data = response.json()

    assert data["total_uploads"] == 0
    assert data["sample_loads"] == 0
    assert data["total_questions"] == 0
    assert data["total_successes"] == 0
    assert data["total_failures"] == 0
    assert data["success_rate_percent"] == 0.0
    assert data["avg_time_to_result_seconds"] == 0.0
    assert data["quota_hit_count"] == 0
    assert data["examples_viewed_count"] == 0
    assert data["data_deletions"] == 0
    assert data["log_entries_total"] == 0


def test_metrics_summary_endpoint_counts_correctly(client):
    """GET /api/metrics/summary correctly aggregates a known set of logged events."""
    known_events = [
        {"timestamp": "2026-11-08T12:00:00Z", "event": "dataset_uploaded", "dataset_id": "d1", "row_count": 100, "column_count": 5, "is_sample": False},
        {"timestamp": "2026-11-08T12:01:00Z", "event": "dataset_uploaded", "dataset_id": "d2", "row_count": 200, "column_count": 6, "is_sample": False},
        {"timestamp": "2026-11-08T12:02:00Z", "event": "question_asked", "dataset_id": "d1", "question_length": 25, "session_id": "d1"},
        {"timestamp": "2026-11-08T12:02:02Z", "event": "analysis_success", "dataset_id": "d1", "time_to_result_seconds": 1.5, "had_chart": True, "session_id": "d1"},
        {"timestamp": "2026-11-08T12:03:00Z", "event": "question_asked", "dataset_id": "d1", "question_length": 30, "session_id": "d1"},
        {"timestamp": "2026-11-08T12:03:02Z", "event": "analysis_success", "dataset_id": "d1", "time_to_result_seconds": 2.5, "had_chart": False, "session_id": "d1"},
        {"timestamp": "2026-11-08T12:04:00Z", "event": "question_asked", "dataset_id": "d2", "question_length": 15, "session_id": "d2"},
        {"timestamp": "2026-11-08T12:04:01Z", "event": "analysis_failed", "dataset_id": "d2", "error_type": "ValueError", "session_id": "d2"},
    ]
    with open(metrics_mod.METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(known_events, f)

    response = client.get("/api/metrics/summary")
    assert response.status_code == 200
    data = response.json()

    assert data["total_uploads"] == 2
    assert data["sample_loads"] == 0
    assert data["total_questions"] == 3
    assert data["total_successes"] == 2
    assert data["total_failures"] == 1
    assert data["success_rate_percent"] == 66.7
    assert data["avg_time_to_result_seconds"] == 2.0
    assert data["quota_hit_count"] == 0
    assert data["examples_viewed_count"] == 0
    assert data["data_deletions"] == 0
    assert data["process_mining_analyses"] == 0
    assert data["log_entries_total"] == 8


def test_metrics_summary_reads_jsonl_and_skips_corrupt_lines(client):
    """GET /api/metrics/summary aggregates JSONL lines, counts process_mining_analyzed, and skips corrupt lines."""
    lines = [
        json.dumps({"timestamp": "2026-12-11T10:00:00Z", "event": "dataset_uploaded", "is_sample": True}),
        "{corrupt-line-ignored",
        json.dumps({"timestamp": "2026-12-11T10:01:00Z", "event": "process_mining_analyzed", "total_cases": 6}),
        json.dumps({"timestamp": "2026-12-11T10:02:00Z", "event": "process_mining_analyzed", "total_cases": 10}),
    ]
    metrics_mod.METRICS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    response = client.get("/api/metrics/summary")
    assert response.status_code == 200
    data = response.json()
    assert data["sample_loads"] == 1
    assert data["total_uploads"] == 0
    assert data["process_mining_analyses"] == 2
    assert data["log_entries_total"] == 3


def test_process_mining_endpoint_logs_metrics_event(client, monkeypatch):
    """POST /process-mining/analyze records a process_mining_analyzed event in JSONL metrics."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    from google import genai
    monkeypatch.setattr(
        genai,
        "Client",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Network call forbidden in tests")),
    )

    csv_bytes = (
        b"case_id,activity,timestamp\n"
        b"C1,Submit,2026-01-01 10:00:00\n"
        b"C1,Approve,2026-01-01 10:15:00\n"
    )
    res = client.post(
        "/process-mining/analyze",
        files={"file": ("pm_log.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert res.status_code == 200

    assert metrics_mod.METRICS_FILE.exists()
    entries = _read_jsonl_entries(metrics_mod.METRICS_FILE)
    pm_events = [e for e in entries if e.get("event") == "process_mining_analyzed"]
    assert len(pm_events) == 1
    assert pm_events[0]["total_cases"] == 1
    assert pm_events[0]["total_events"] == 2

    summary = client.get("/api/metrics/summary").json()
    assert summary["process_mining_analyses"] == 1

