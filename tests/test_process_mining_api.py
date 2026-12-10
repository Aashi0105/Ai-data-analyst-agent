"""
tests/test_process_mining_api.py
--------------------------------
Endpoint tests for POST /process-mining/analyze.
"""

import io
import json
from fastapi.testclient import TestClient
import pytest

import backend.main as backend_main
from backend.main import app, DATASET_STORE


@pytest.fixture(autouse=True)
def block_gemini_network(monkeypatch):
    """Ensure no GEMINI_API_KEY / GOOGLE_API_KEY or real Gemini client calls exist during tests."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    from google import genai

    def _forbid_client(*args, **kwargs):
        raise AssertionError("Real Gemini network calls are forbidden in tests.")

    monkeypatch.setattr(genai, "Client", _forbid_client)


@pytest.fixture
def client():
    """Provides a TestClient for the FastAPI app."""
    return TestClient(app)


VALID_CSV = (
    b"case_id,activity,timestamp\n"
    b"C1,Submit,2026-01-01 10:00:00\n"
    b"C1,Review,2026-01-01 10:05:00\n"
    b"C1,Approve,2026-01-01 10:35:00\n"
    b"C2,Submit,2026-01-02 09:00:00\n"
    b"C2,Review,2026-01-02 09:10:00\n"
    b"C2,Reject,2026-01-02 09:20:00\n"
    b"C2,Review,2026-01-02 09:25:00\n"
    b"C2,Approve,2026-01-02 10:05:00\n"
)


def test_process_mining_valid_default_csv(client):
    """Valid CSV with default columns returns 200 and exact metrics without touching DATASET_STORE."""
    initial_store_count = len(DATASET_STORE)
    response = client.post(
        "/process-mining/analyze",
        files={"file": ("events.csv", io.BytesIO(VALID_CSV), "text/csv")},
    )
    assert response.status_code == 200
    assert len(DATASET_STORE) == initial_store_count

    data = response.json()
    # Strict JSON check (no NaN / Infinity)
    json.dumps(data, allow_nan=False)

    assert set(data.keys()) == {
        "total_cases",
        "total_events",
        "top_variants",
        "case_duration_seconds",
        "transitions",
        "top_bottlenecks",
        "rework",
        "insights",
    }
    assert data["insights"]["available"] is False
    assert data["insights"]["status"] == "unavailable"
    assert data["insights"]["message"] == "insights unavailable"
    assert data["insights"]["recommendations"] == []
    assert data["total_cases"] == 2
    assert data["total_events"] == 8
    # C1 duration = 35m = 2100s; C2 duration = 65m = 3900s -> avg/median = 3000.0s
    assert data["case_duration_seconds"] == {"average": 3000.0, "median": 3000.0}
    assert len(data["top_variants"]) == 2
    # Verify "frequency" key is used in transitions and top_bottlenecks
    assert data["top_bottlenecks"][0] == {
        "source": "Review",
        "target": "Approve",
        "avg_waiting_seconds": 2100.0,
        "frequency": 2,
    }
    assert data["rework"] == [{"activity": "Review", "affected_cases": 1}]


def test_process_mining_custom_column_mapping(client):
    """Custom column names mapped via multipart form fields succeed and compute exact metrics."""
    custom_csv = (
        b"order_id,step,event_time\n"
        b"O1,Start,2026-01-01 08:00:00\n"
        b"O1,End,2026-01-01 08:10:00\n"
    )
    response = client.post(
        "/process-mining/analyze",
        files={"file": ("custom.csv", io.BytesIO(custom_csv), "text/csv")},
        data={"case_id": "order_id", "activity": "step", "timestamp": "event_time"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["total_cases"] == 1
    assert data["total_events"] == 2
    assert data["case_duration_seconds"] == {"average": 600.0, "median": 600.0}
    assert data["transitions"] == [
        {"source": "Start", "target": "End", "avg_waiting_seconds": 600.0, "frequency": 1}
    ]


def test_process_mining_blank_mapping_values_use_defaults(client):
    """Empty or whitespace-only multipart form mappings fall back to default column names."""
    response = client.post(
        "/process-mining/analyze",
        files={"file": ("events.csv", io.BytesIO(VALID_CSV), "text/csv")},
        data={"case_id": "", "activity": "   ", "timestamp": "\t"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["total_cases"] == 2
    assert data["total_events"] == 8


def test_process_mining_duplicate_mappings_return_400(client):
    """Mapping two roles to the same column returns HTTP 400."""
    # Case 1: two explicit form fields point to same column
    res1 = client.post(
        "/process-mining/analyze",
        files={"file": ("events.csv", io.BytesIO(VALID_CSV), "text/csv")},
        data={"case_id": "activity", "activity": "activity", "timestamp": "timestamp"},
    )
    assert res1.status_code == 400
    assert "distinct" in res1.json()["detail"].lower()

    # Case 2: one role mapped to another role's default name while the other is omitted
    res2 = client.post(
        "/process-mining/analyze",
        files={"file": ("events.csv", io.BytesIO(VALID_CSV), "text/csv")},
        data={"case_id": "activity"},
    )
    assert res2.status_code == 400
    assert "distinct" in res2.json()["detail"].lower()


def test_process_mining_query_params_ignored_for_mapping(client):
    """Query parameters are not accepted for column mapping; multipart form fields only."""
    custom_csv = (
        b"order_id,step,event_time\n"
        b"O1,Start,2026-01-01 08:00:00\n"
    )
    response = client.post(
        "/process-mining/analyze?case_id=order_id&activity=step&timestamp=event_time",
        files={"file": ("custom.csv", io.BytesIO(custom_csv), "text/csv")},
    )
    assert response.status_code == 400
    assert "Missing required column(s)" in response.json()["detail"]


def test_process_mining_single_event_cases_valid_json_no_nan(client):
    """Single-event cases return valid JSON with zero durations, empty transitions, and no NaN/Inf."""
    single_event_csv = (
        b"case_id,activity,timestamp\n"
        b"S1,Created,2026-04-01 09:00:00\n"
        b"S2,Created,2026-04-01 10:00:00\n"
    )
    response = client.post(
        "/process-mining/analyze",
        files={"file": ("single.csv", io.BytesIO(single_event_csv), "text/csv")},
    )
    assert response.status_code == 200
    # Strict JSON validation forbids NaN / Infinity
    parsed = json.loads(response.text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert parsed["total_cases"] == 2
    assert parsed["total_events"] == 2
    assert parsed["case_duration_seconds"] == {"average": 0.0, "median": 0.0}
    assert parsed["transitions"] == []
    assert parsed["top_bottlenecks"] == []
    assert parsed["rework"] == []


def test_process_mining_missing_columns_returns_400(client):
    """Missing required or mapped columns return HTTP 400."""
    missing_ts = b"case_id,activity\nC1,Submit\n"
    res1 = client.post(
        "/process-mining/analyze",
        files={"file": ("missing.csv", io.BytesIO(missing_ts), "text/csv")},
    )
    assert res1.status_code == 400
    assert "timestamp" in res1.json()["detail"]

    res2 = client.post(
        "/process-mining/analyze",
        files={"file": ("events.csv", io.BytesIO(VALID_CSV), "text/csv")},
        data={"case_id": "nonexistent_col"},
    )
    assert res2.status_code == 400
    assert "nonexistent_col" in res2.json()["detail"]


def test_process_mining_bad_timestamps_returns_400(client):
    """Unparseable timestamp values return HTTP 400 with clear detail."""
    bad_ts_csv = (
        b"case_id,activity,timestamp\n"
        b"C1,Submit,2026-01-01 10:00:00\n"
        b"C1,Review,not-a-timestamp\n"
    )
    response = client.post(
        "/process-mining/analyze",
        files={"file": ("bad_ts.csv", io.BytesIO(bad_ts_csv), "text/csv")},
    )
    assert response.status_code == 400
    assert "unparseable" in response.json()["detail"].lower()


def test_process_mining_empty_file_returns_400(client):
    """0-byte CSV and header-only CSV return HTTP 400."""
    res_empty = client.post(
        "/process-mining/analyze",
        files={"file": ("empty.csv", io.BytesIO(b""), "text/csv")},
    )
    assert res_empty.status_code == 400

    header_only = b"case_id,activity,timestamp\n"
    res_header = client.post(
        "/process-mining/analyze",
        files={"file": ("header_only.csv", io.BytesIO(header_only), "text/csv")},
    )
    assert res_header.status_code == 400


def test_process_mining_oversized_file_returns_413(client, monkeypatch):
    """Oversized CSV is rejected with HTTP 413 using monkeypatched size limit."""
    monkeypatch.setattr(backend_main, "MAX_UPLOAD_SIZE_BYTES", 20)
    monkeypatch.setattr(backend_main, "MAX_UPLOAD_SIZE_MB", 25)

    res_stream = client.post(
        "/process-mining/analyze",
        files={"file": ("large.csv", io.BytesIO(VALID_CSV), "text/csv")},
    )
    assert res_stream.status_code == 413
    assert "exceeds" in res_stream.json()["detail"].lower()

    res_header = client.post(
        "/process-mining/analyze",
        files={"file": ("large_hdr.csv", io.BytesIO(b"case_id,activity,timestamp\n"), "text/csv")},
        headers={"content-length": str(100 * 1024 * 1024)},
    )
    assert res_header.status_code == 413
    assert "exceeds" in res_header.json()["detail"].lower()


def test_process_mining_non_csv_extension_returns_400(client):
    """Uploading a non-CSV filename is rejected with HTTP 400."""
    response = client.post(
        "/process-mining/analyze",
        files={"file": ("events.txt", io.BytesIO(VALID_CSV), "text/plain")},
    )
    assert response.status_code == 400
    assert "Only CSV files" in response.json()["detail"]


def test_process_mining_literal_na_case_id_and_extra_column_succeeds(client):
    """Literal 'NA' in case_id and unmapped extra columns is preserved as text and analyzed."""
    csv_bytes = (
        b"case_id,activity,timestamp,notes\n"
        b"NA,Submit,2026-01-01 10:00:00,NA\n"
        b"NA,Approve,2026-01-01 10:15:00,N/A\n"
        b"C1,Submit,2026-01-02 09:00:00,null\n"
        b"C1,Approve,2026-01-02 09:30:00,none\n"
    )
    response = client.post(
        "/process-mining/analyze",
        files={"file": ("na_case.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["total_cases"] == 2
    assert body["total_events"] == 4


def test_process_mining_literal_na_in_timestamp_returns_400(client):
    """Literal 'NA' in timestamp column is preserved as text and rejected as unparseable (400)."""
    csv_bytes = (
        b"case_id,activity,timestamp\n"
        b"C1,Submit,2026-01-01 10:00:00\n"
        b"C1,Approve,NA\n"
    )
    response = client.post(
        "/process-mining/analyze",
        files={"file": ("na_ts.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "timestamp" in detail
    assert "unparseable" in detail


def test_process_mining_empty_cells_return_400(client):
    """Empty cells in case_id, activity, or timestamp still return clear 400 errors."""
    empty_case_csv = (
        b"case_id,activity,timestamp\n"
        b",Submit,2026-01-01 10:00:00\n"
    )
    res_case = client.post(
        "/process-mining/analyze",
        files={"file": ("empty_case.csv", io.BytesIO(empty_case_csv), "text/csv")},
    )
    assert res_case.status_code == 400
    assert "case_id" in res_case.json()["detail"]
    assert "empty" in res_case.json()["detail"]

    empty_act_csv = (
        b"case_id,activity,timestamp\n"
        b"C1,   ,2026-01-01 10:00:00\n"
    )
    res_act = client.post(
        "/process-mining/analyze",
        files={"file": ("empty_act.csv", io.BytesIO(empty_act_csv), "text/csv")},
    )
    assert res_act.status_code == 400
    assert "activity" in res_act.json()["detail"]
    assert "empty" in res_act.json()["detail"]

    empty_ts_csv = (
        b"case_id,activity,timestamp\n"
        b"C1,Submit,\n"
    )
    res_ts = client.post(
        "/process-mining/analyze",
        files={"file": ("empty_ts.csv", io.BytesIO(empty_ts_csv), "text/csv")},
    )
    assert res_ts.status_code == 400
    assert "timestamp" in res_ts.json()["detail"]
    assert "missing" in res_ts.json()["detail"]


def test_process_mining_empty_and_header_only_preserve_400_messages(client):
    """Empty CSV and header-only CSV return the exact same 400 detail messages as before."""
    res_empty = client.post(
        "/process-mining/analyze",
        files={"file": ("empty.csv", io.BytesIO(b""), "text/csv")},
    )
    assert res_empty.status_code == 400
    assert res_empty.json()["detail"] == "The uploaded CSV file contains no data."

    header_only = b"case_id,activity,timestamp\n"
    res_header = client.post(
        "/process-mining/analyze",
        files={"file": ("header_only.csv", io.BytesIO(header_only), "text/csv")},
    )
    assert res_header.status_code == 400
    assert res_header.json()["detail"] == "The uploaded CSV file is empty and contains no data rows."
