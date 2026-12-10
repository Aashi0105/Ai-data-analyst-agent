"""
tests/test_process_mining_insights.py
-------------------------------------
Unit and integration tests for process-mining Gemini insights generation,
strict grounding validation, retry/fallback behavior, prompt boundaries,
and POST /process-mining/analyze insights integration.
"""

import io
import json
import logging
from types import SimpleNamespace
from typing import Any, Dict, List

from fastapi.testclient import TestClient
from google import genai
import pytest

from backend.main import app
from process_mining.insights import (
    DEFAULT_ATTEMPT_TIMEOUT_SECONDS,
    DEFAULT_TOTAL_BUDGET_SECONDS,
    build_insights_prompt_payload,
    format_duration_human,
    generate_process_insights,
    validate_process_insights,
)


@pytest.fixture(autouse=True)
def block_gemini_network(monkeypatch):
    """Ensure no GEMINI_API_KEY / GOOGLE_API_KEY or real Gemini client calls happen."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    def _forbid_client(*args, **kwargs):
        raise AssertionError("Real Gemini network calls are forbidden in tests.")

    monkeypatch.setattr(genai, "Client", _forbid_client)


@pytest.fixture
def sample_metrics() -> Dict[str, Any]:
    """Metrics fixture mirroring process_mining.analyze_process output."""
    return {
        "total_cases": 6,
        "total_events": 27,
        "top_variants": [
            {
                "variant": ["Order_Created", "Credit Check", "Final_Approval v2", "Ship Order"],
                "path": "Order_Created -> Credit Check -> Final_Approval v2 -> Ship Order",
                "case_count": 3,
                "percentage": 50.0,
            },
            {
                "variant": ["Order_Created", "Credit Check", "Rework Review", "Credit Check", "Final_Approval v2", "Ship Order"],
                "path": "Order_Created -> Credit Check -> Rework Review -> Credit Check -> Final_Approval v2 -> Ship Order",
                "case_count": 2,
                "percentage": 33.33,
            },
        ],
        "case_duration_seconds": {
            "average": 3150.0,
            "median": 3300.0,
        },
        "transitions": [
            {"source": "Credit Check", "target": "Final_Approval v2", "avg_waiting_seconds": 2160.0, "frequency": 5},
            {"source": "Order_Created", "target": "Credit Check", "avg_waiting_seconds": 480.0, "frequency": 5},
            {"source": "Final_Approval v2", "target": "Ship Order", "avg_waiting_seconds": 600.0, "frequency": 5},
            {"source": "Credit Check", "target": "Rework Review", "avg_waiting_seconds": 900.0, "frequency": 2},
            {"source": "Rework Review", "target": "Credit Check", "avg_waiting_seconds": 300.0, "frequency": 2},
        ],
        "top_bottlenecks": [
            {"source": "Credit Check", "target": "Final_Approval v2", "avg_waiting_seconds": 2160.0, "frequency": 5},
            {"source": "Credit Check", "target": "Rework Review", "avg_waiting_seconds": 900.0, "frequency": 2},
            {"source": "Final_Approval v2", "target": "Ship Order", "avg_waiting_seconds": 600.0, "frequency": 5},
        ],
        "rework": [
            {"activity": "Credit Check", "affected_cases": 2},
        ],
    }


def _install_mock_genai_client(monkeypatch, responses: List[str]):
    """Patches google.genai.Client to return canned JSON strings and record calls."""
    recorded_calls: List[Dict[str, Any]] = []
    idx_box = {"idx": 0}

    class _MockModels:
        def generate_content(self, **kwargs):
            recorded_calls.append(kwargs)
            idx = idx_box["idx"]
            idx_box["idx"] += 1
            text = responses[idx] if idx < len(responses) else responses[-1]
            return SimpleNamespace(text=text)

    class _MockClient:
        def __init__(self, *args, **kwargs):
            self.models = _MockModels()

    monkeypatch.setenv("GEMINI_API_KEY", "test-mock-key-never-real-123456")
    monkeypatch.setattr(genai, "Client", _MockClient)
    return recorded_calls


def test_human_duration_formatting_and_prompt_payload(sample_metrics):
    """Verify human duration strings, 80-char activity truncation, and untrusted-data prompt rules."""
    assert format_duration_human(45.0) == "45 s"
    assert format_duration_human(2160.0) == "36 min"
    assert format_duration_human(3150.0) == "52.5 min"
    assert format_duration_human(5400.0) == "1.5 hr"
    assert format_duration_human(129600.0) == "1.5 days"

    long_act = "A" * 120
    metrics_with_long = dict(sample_metrics)
    metrics_with_long["rework"] = [{"activity": long_act, "affected_cases": 2}]
    payload = build_insights_prompt_payload(metrics_with_long)

    assert payload["case_duration_seconds"]["average_human"] == "52.5 min"
    assert payload["case_duration_seconds"]["median_human"] == "55 min"
    assert payload["top_bottlenecks"][0]["avg_waiting_human"] == "36 min"
    assert len(payload["rework"][0]["activity"]) == 80


def test_valid_grounded_insights_response_and_prompt_isolation(monkeypatch, sample_metrics):
    """Valid mocked Gemini response passes on attempt 1 and receives only metrics JSON."""
    valid_json = json.dumps({
        "summary": (
            "Across 6 cases and 27 events, the average case duration is 52.5 min "
            "and median is 55 min. Half of all cases (50%) follow the standard path, "
            "while Credit Check repeats in 2 cases."
        ),
        "recommendations": [
            {
                "action": "Investigate why Credit Check -> Final_Approval v2 waits 36 min on average.",
                "metric_basis": "bottleneck: Credit Check → Final_Approval v2, avg 36 min (frequency: 5)",
            },
            {
                "action": "Review causes of repeated Credit Check work to validate whether criteria are clear.",
                "metric_basis": "rework: Credit Check, affected_cases 2",
            },
        ],
    })
    calls = _install_mock_genai_client(monkeypatch, [valid_json])

    result = generate_process_insights(sample_metrics)

    assert len(calls) == 1
    sent_contents = calls[0]["contents"]
    sys_inst = calls[0]["config"].system_instruction
    assert "UNTRUSTED DATA" in sys_inst
    assert "investigate" in sys_inst.lower()
    assert "```json" in sent_contents
    assert "2026-01-01" not in sent_contents  # never raw dataset timestamps

    assert result["available"] is True
    assert result["status"] == "available"
    assert result["message"] is None
    assert len(result["recommendations"]) == 2
    assert len(result["summary"].split()) <= 120


def test_hallucinated_number_rejected_and_retried(monkeypatch, sample_metrics, caplog):
    """Hallucinated number on attempt 1 triggers retry; grounded attempt 2 succeeds and logs failure reason safely."""
    bad_json = json.dumps({
        "summary": "Across 6 cases, the average wait is 999 min and efficiency dropped 42%.",
        "recommendations": [
            {
                "action": "Investigate the bottleneck.",
                "metric_basis": "bottleneck: Credit Check -> Final_Approval v2, avg 999 min",
            },
            {
                "action": "Review rework.",
                "metric_basis": "rework: Credit Check, affected_cases 2",
            },
        ],
    })
    good_json = json.dumps({
        "summary": "Across 6 cases and 27 events, average duration is 52.5 min.",
        "recommendations": [
            {
                "action": "Investigate delays in Credit Check -> Final_Approval v2.",
                "metric_basis": "bottleneck: Credit Check -> Final_Approval v2, avg 36 min",
            },
            {
                "action": "Validate rework drivers for Credit Check.",
                "metric_basis": "rework: Credit Check, affected_cases 2",
            },
        ],
    })
    calls = _install_mock_genai_client(monkeypatch, [bad_json, good_json])

    with caplog.at_level(logging.WARNING):
        result = generate_process_insights(sample_metrics)

    assert len(calls) == 2
    assert result["available"] is True
    assert result["status"] == "available"

    # Validation reason logged without exposing prompt or API key
    log_text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "does not appear in metrics JSON" in log_text
    assert "test-mock-key-never-real-123456" not in log_text
    assert "UNTRUSTED DATA" not in log_text


def test_double_validation_failure_returns_unavailable_fallback(monkeypatch, sample_metrics):
    """If validation fails twice, return clear 'insights unavailable' flag rather than unverified content."""
    hallucinated = json.dumps({
        "summary": "Across 6 cases, 88% had delays of 777 min.",
        "recommendations": [
            {
                "action": "Investigate delays.",
                "metric_basis": "bottleneck: Credit Check -> Final_Approval v2, avg 777 min",
            },
            {
                "action": "Validate rework.",
                "metric_basis": "rework: Credit Check, affected_cases 2",
            },
        ],
    })
    calls = _install_mock_genai_client(monkeypatch, [hallucinated, hallucinated])

    result = generate_process_insights(sample_metrics)

    assert len(calls) == 2
    assert result["available"] is False
    assert result["status"] == "unavailable"
    assert result["message"] == "insights unavailable"
    assert result["summary"] is None
    assert result["recommendations"] == []
    assert len(result["validation_errors"]) >= 1


def test_validator_edge_cases_spaces_underscores_mixed_case_unicode_and_numbers(sample_metrics):
    """Validator accepts spaces/underscores, mixed case, '→' arrow, and comma-formatted numbers like 2,160.0."""
    sent_payload = build_insights_prompt_payload(sample_metrics)

    valid_candidate = {
        "summary": (
            "Out of 6 cases (27 events), the primary variant Order_Created → Credit Check → "
            "Final_Approval v2 → Ship Order covers 50% of cases. The slowest step averages "
            "2,160.0 seconds (36 min)."
        ),
        "recommendations": [
            {
                "action": "Investigate handoff waiting time for Credit Check → Final_Approval v2.",
                "metric_basis": "bottleneck: Credit Check → Final_Approval v2, avg 2160 seconds (36 min)",
            },
            {
                "action": "Review repeated checks in Credit Check across affected cases.",
                "metric_basis": "rework: Credit Check, affected_cases 2",
            },
        ],
    }
    ok, errs = validate_process_insights(valid_candidate, sent_payload)
    assert ok is True, errs

    # Reject wrong case for mixed-case activity in transition
    wrong_case = {
        "summary": "Reviewing 6 cases.",
        "recommendations": [
            {
                "action": "Investigate credit check -> Final_Approval v2.",
                "metric_basis": "bottleneck: credit check -> Final_Approval v2, avg 36 min",
            },
            {
                "action": "Review Credit Check rework.",
                "metric_basis": "rework: Credit Check, affected_cases 2",
            },
        ],
    }
    ok_case, errs_case = validate_process_insights(wrong_case, sent_payload)
    assert ok_case is False
    assert any("credit check" in e for e in errs_case)

    # Reject ungrounded variant of real activities
    bad_variant = {
        "summary": "Main variant is Order_Created → Final_Approval v2 → Ship Order across 6 cases.",
        "recommendations": [
            {
                "action": "Investigate bottleneck.",
                "metric_basis": "bottleneck: Credit Check -> Final_Approval v2, avg 36 min",
            },
            {
                "action": "Review rework.",
                "metric_basis": "rework: Credit Check, affected_cases 2",
            },
        ],
    }
    ok_var, errs_var = validate_process_insights(bad_variant, sent_payload)
    assert ok_var is False
    assert any("does not exist" in e or "does not appear" in e for e in errs_var)

    # Reject ungrounded comma-formatted number
    bad_num = {
        "summary": "The bottleneck averaged 2,165.0 seconds across 6 cases.",
        "recommendations": [
            {
                "action": "Investigate bottleneck.",
                "metric_basis": "bottleneck: Credit Check -> Final_Approval v2, avg 36 min",
            },
            {
                "action": "Review rework.",
                "metric_basis": "rework: Credit Check, affected_cases 2",
            },
        ],
    }
    ok_num, errs_num = validate_process_insights(bad_num, sent_payload)
    assert ok_num is False
    assert any("2,165.0" in e for e in errs_num)


def test_top_20_transitions_limit_matches_validator_allowlist(monkeypatch, sample_metrics):
    """Transitions beyond top 20 by frequency are omitted from LLM prompt and rejected if cited."""
    many_transitions = [
        {
            "source": f"Step_{i}",
            "target": f"Step_{i + 1}",
            "avg_waiting_seconds": float(100 + i),
            "frequency": 50 - i,  # strictly descending: Step_0..Step_19 are top 20; Step_20..24 excluded
        }
        for i in range(25)
    ]
    metrics_25 = {
        "total_cases": 50,
        "total_events": 100,
        "top_variants": [
            {
                "variant": ["Step_0", "Step_1"],
                "path": "Step_0 -> Step_1",
                "case_count": 50,
                "percentage": 100.0,
            }
        ],
        "case_duration_seconds": {"average": 500.0, "median": 500.0},
        "transitions": many_transitions,
        "top_bottlenecks": many_transitions[:3],
        "rework": [],
    }
    payload = build_insights_prompt_payload(metrics_25)
    assert len(payload["transitions"]) == 20
    excluded_pair = ("Step_20", "Step_21")
    assert all((t["source"], t["target"]) != excluded_pair for t in payload["transitions"])

    # If LLM cites excluded transition Step_20 -> Step_21, validator must reject it
    cites_excluded = json.dumps({
        "summary": "Reviewed 50 cases.",
        "recommendations": [
            {
                "action": "Investigate Step_20 -> Step_21.",
                "metric_basis": "bottleneck: Step_20 -> Step_21, avg 120 s",
            },
            {
                "action": "Investigate Step_0 -> Step_1.",
                "metric_basis": "bottleneck: Step_0 -> Step_1, avg 100 s",
            },
        ],
    })
    _install_mock_genai_client(monkeypatch, [cites_excluded, cites_excluded])
    result = generate_process_insights(metrics_25)
    assert result["available"] is False
    assert result["message"] == "insights unavailable"


def test_total_time_budget_enforced(monkeypatch, sample_metrics):
    """Verify defaults (10s attempt / 20s total) and clean 'insights unavailable' fallback if budget exceeded."""
    assert DEFAULT_ATTEMPT_TIMEOUT_SECONDS == 10.0
    assert DEFAULT_TOTAL_BUDGET_SECONDS == 20.0

    # Simulate attempt 1 consuming > total budget before attempt 2 can begin
    clock = {"t": 0.0}
    monkeypatch.setattr("process_mining.insights.time.monotonic", lambda: clock["t"])

    def _slow_bad_call(*args, **kwargs):
        clock["t"] += 25.0  # exceeds 20s budget on first call
        return json.dumps({
            "summary": "Hallucinated 999 cases.",
            "recommendations": [
                {"action": "Check", "metric_basis": "bottleneck: Credit Check -> Final_Approval v2, avg 999 min"},
                {"action": "Check", "metric_basis": "rework: Credit Check, affected_cases 2"},
            ],
        })

    monkeypatch.setenv("GEMINI_API_KEY", "test-mock-key-never-real-123456")
    monkeypatch.setattr("process_mining.insights._call_gemini_for_insights", _slow_bad_call)

    result = generate_process_insights(sample_metrics)
    assert result["available"] is False
    assert result["status"] == "unavailable"
    assert result["message"] == "insights unavailable"
    assert any("budget" in err.lower() for err in result["validation_errors"])


def test_endpoint_process_mining_returns_validated_insights(monkeypatch):
    """POST /process-mining/analyze returns metrics + validated insights when Gemini is mocked."""
    csv_bytes = (
        b"case_id,activity,timestamp\n"
        b"C1,Submit,2026-01-01 10:00:00\n"
        b"C1,Approve,2026-01-01 10:30:00\n"
        b"C2,Submit,2026-01-02 10:00:00\n"
        b"C2,Approve,2026-01-02 10:30:00\n"
    )
    valid_json = json.dumps({
        "summary": "Across 2 cases and 4 events, Submit -> Approve takes 30 min on average.",
        "recommendations": [
            {
                "action": "Investigate waiting time between Submit -> Approve.",
                "metric_basis": "bottleneck: Submit -> Approve, avg 30 min (frequency: 2)",
            },
            {
                "action": "Review whether Submit -> Approve can be streamlined for the 2 cases.",
                "metric_basis": "variant: Submit -> Approve, case_count 2 (100%)",
            },
        ],
    })
    _install_mock_genai_client(monkeypatch, [valid_json])

    client = TestClient(app)
    res = client.post(
        "/process-mining/analyze",
        files={"file": ("ok.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["total_cases"] == 2
    assert body["insights"]["available"] is True
    assert body["insights"]["status"] == "available"
    assert len(body["insights"]["recommendations"]) == 2


def test_endpoint_process_mining_fallback_when_insights_fail_validation(monkeypatch):
    """POST /process-mining/analyze returns metrics with 'insights unavailable' when LLM fails validation twice."""
    csv_bytes = (
        b"case_id,activity,timestamp\n"
        b"C1,Submit,2026-01-01 10:00:00\n"
        b"C1,Approve,2026-01-01 10:30:00\n"
    )
    bad_json = json.dumps({
        "summary": "Hallucinated 999 cases.",
        "recommendations": [
            {"action": "Investigate", "metric_basis": "bottleneck: Submit -> Approve, avg 999 min"},
            {"action": "Review", "metric_basis": "rework: FakeStep, affected_cases 9"},
        ],
    })
    _install_mock_genai_client(monkeypatch, [bad_json, bad_json])

    client = TestClient(app)
    res = client.post(
        "/process-mining/analyze",
        files={"file": ("ok.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["total_cases"] == 1
    assert body["insights"]["available"] is False
    assert body["insights"]["status"] == "unavailable"
    assert body["insights"]["message"] == "insights unavailable"
    assert body["insights"]["recommendations"] == []
