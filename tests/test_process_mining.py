"""
tests/test_process_mining.py
----------------------------
Unit tests for the self-contained process_mining module using PM4Py.
All expected metrics in the 6-case sample log are derived by hand from raw timestamps.
"""

import json
import pandas as pd
import pytest

from process_mining import ProcessMiningValidationError, analyze_process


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
def six_case_event_log() -> pd.DataFrame:
    """
    Hand-made 6-case event log (27 total events):

    Case C1 (Variant 1: Submit -> Review -> Approve -> Ship):
      2026-01-01 10:00:00  Submit
      2026-01-01 10:05:00  Review   (+300s from Submit)
      2026-01-01 10:25:00  Approve  (+1200s from Review)
      2026-01-01 10:35:00  Ship     (+600s from Approve)
      Duration = 10:35:00 - 10:00:00 = 35m = 2100s

    Case C2 (Variant 1: Submit -> Review -> Approve -> Ship):
      2026-01-02 09:00:00  Submit
      2026-01-02 09:05:00  Review   (+300s from Submit)
      2026-01-02 09:35:00  Approve  (+1800s from Review)
      2026-01-02 09:45:00  Ship     (+600s from Approve)
      Duration = 09:45:00 - 09:00:00 = 45m = 2700s

    Case C3 (Variant 1: Submit -> Review -> Approve -> Ship):
      2026-01-03 08:00:00  Submit
      2026-01-03 08:15:00  Review   (+900s from Submit)
      2026-01-03 09:15:00  Approve  (+3600s from Review)
      2026-01-03 09:25:00  Ship     (+600s from Approve)
      Duration = 09:25:00 - 08:00:00 = 85m = 5100s

    Case C4 (Variant 2: Submit -> Review -> Reject -> Review -> Approve -> Ship):
      2026-01-04 12:00:00  Submit
      2026-01-04 12:05:00  Review   (+300s from Submit)
      2026-01-04 12:20:00  Reject   (+900s from Review)
      2026-01-04 12:25:00  Review   (+300s from Reject)  [Rework: Review]
      2026-01-04 12:55:00  Approve  (+1800s from Review)
      2026-01-04 13:05:00  Ship     (+600s from Approve)
      Duration = 13:05:00 - 12:00:00 = 65m = 3900s

    Case C5 (Variant 2: Submit -> Review -> Reject -> Review -> Approve -> Ship):
      2026-01-05 14:00:00  Submit
      2026-01-05 14:10:00  Review   (+600s from Submit)
      2026-01-05 14:25:00  Reject   (+900s from Review)
      2026-01-05 14:30:00  Review   (+300s from Reject)  [Rework: Review]
      2026-01-05 15:10:00  Approve  (+2400s from Review)
      2026-01-05 15:20:00  Ship     (+600s from Approve)
      Duration = 15:20:00 - 14:00:00 = 80m = 4800s

    Case C6 (Variant 3: Submit -> FastCheck -> Reject, with tied start timestamp):
      2026-01-06 16:00:00  Submit
      2026-01-06 16:00:00  FastCheck (+0s from Submit; tied timestamp, order preserved)
      2026-01-06 16:05:00  Reject    (+300s from FastCheck)
      Duration = 16:05:00 - 16:00:00 = 5m = 300s
    """
    rows = [
        # C1 (4 events)
        {"case_id": "C1", "activity": "Submit", "timestamp": "2026-01-01 10:00:00"},
        {"case_id": "C1", "activity": "Review", "timestamp": "2026-01-01 10:05:00"},
        {"case_id": "C1", "activity": "Approve", "timestamp": "2026-01-01 10:25:00"},
        {"case_id": "C1", "activity": "Ship", "timestamp": "2026-01-01 10:35:00"},
        # C2 (4 events)
        {"case_id": "C2", "activity": "Submit", "timestamp": "2026-01-02 09:00:00"},
        {"case_id": "C2", "activity": "Review", "timestamp": "2026-01-02 09:05:00"},
        {"case_id": "C2", "activity": "Approve", "timestamp": "2026-01-02 09:35:00"},
        {"case_id": "C2", "activity": "Ship", "timestamp": "2026-01-02 09:45:00"},
        # C3 (4 events)
        {"case_id": "C3", "activity": "Submit", "timestamp": "2026-01-03 08:00:00"},
        {"case_id": "C3", "activity": "Review", "timestamp": "2026-01-03 08:15:00"},
        {"case_id": "C3", "activity": "Approve", "timestamp": "2026-01-03 09:15:00"},
        {"case_id": "C3", "activity": "Ship", "timestamp": "2026-01-03 09:25:00"},
        # C4 (6 events)
        {"case_id": "C4", "activity": "Submit", "timestamp": "2026-01-04 12:00:00"},
        {"case_id": "C4", "activity": "Review", "timestamp": "2026-01-04 12:05:00"},
        {"case_id": "C4", "activity": "Reject", "timestamp": "2026-01-04 12:20:00"},
        {"case_id": "C4", "activity": "Review", "timestamp": "2026-01-04 12:25:00"},
        {"case_id": "C4", "activity": "Approve", "timestamp": "2026-01-04 12:55:00"},
        {"case_id": "C4", "activity": "Ship", "timestamp": "2026-01-04 13:05:00"},
        # C5 (6 events)
        {"case_id": "C5", "activity": "Submit", "timestamp": "2026-01-05 14:00:00"},
        {"case_id": "C5", "activity": "Review", "timestamp": "2026-01-05 14:10:00"},
        {"case_id": "C5", "activity": "Reject", "timestamp": "2026-01-05 14:25:00"},
        {"case_id": "C5", "activity": "Review", "timestamp": "2026-01-05 14:30:00"},
        {"case_id": "C5", "activity": "Approve", "timestamp": "2026-01-05 15:10:00"},
        {"case_id": "C5", "activity": "Ship", "timestamp": "2026-01-05 15:20:00"},
        # C6 (3 events, tied timestamp at 16:00:00)
        {"case_id": "C6", "activity": "Submit", "timestamp": "2026-01-06 16:00:00"},
        {"case_id": "C6", "activity": "FastCheck", "timestamp": "2026-01-06 16:00:00"},
        {"case_id": "C6", "activity": "Reject", "timestamp": "2026-01-06 16:05:00"},
    ]
    return pd.DataFrame(rows)


def test_analyze_six_case_event_log_exact_metrics(six_case_event_log):
    """
    Hand-derived verification against the 6-case event log:

    1. Counts:
       - total_cases  = 6 (C1..C6)
       - total_events = 4 + 4 + 4 + 6 + 6 + 3 = 27

    2. Variants (out of 6 cases):
       - Submit -> Review -> Approve -> Ship:                    3 cases = 3/6 * 100 = 50.0%
       - Submit -> Review -> Reject -> Review -> Approve -> Ship: 2 cases = 2/6 * 100 = 33.33%
       - Submit -> FastCheck -> Reject:                          1 case  = 1/6 * 100 = 16.67%

    3. Case Durations (seconds):
       - Sorted durations: [300 (C6), 2100 (C1), 2700 (C2), 3900 (C4), 4800 (C5), 5100 (C3)]
       - Sum = 300 + 2100 + 2700 + 3900 + 4800 + 5100 = 18900
       - Average = 18900 / 6 = 3150.0
       - Median  = (2700 + 3900) / 2 = 3300.0

    4. Consecutive Transitions & Average Waiting Times (seconds):
       - Review -> Approve:   [1200 (C1), 1800 (C2), 3600 (C3), 1800 (C4), 2400 (C5)]
                              freq=5, sum=10800, avg = 10800 / 5 = 2160.0   (#1 bottleneck)
       - Review -> Reject:    [900 (C4), 900 (C5)]
                              freq=2, sum=1800,  avg = 1800 / 2  = 900.0    (#2 bottleneck)
       - Approve -> Ship:     [600 (C1), 600 (C2), 600 (C3), 600 (C4), 600 (C5)]
                              freq=5, sum=3000,  avg = 3000 / 5  = 600.0    (#3 bottleneck)
       - Submit -> Review:    [300 (C1), 300 (C2), 900 (C3), 300 (C4), 600 (C5)]
                              freq=5, sum=2400,  avg = 2400 / 5  = 480.0
       - FastCheck -> Reject: [300 (C6)]
                              freq=1, sum=300,   avg = 300.0
       - Reject -> Review:    [300 (C4), 300 (C5)]
                              freq=2, sum=600,   avg = 600 / 2   = 300.0
       - Submit -> FastCheck: [0 (C6)]
                              freq=1, sum=0,     avg = 0.0

    5. Rework:
       - Review repeats twice inside C4 and twice inside C5 -> affected_cases = 2
    """
    original_copy = six_case_event_log.copy(deep=True)
    result = analyze_process(six_case_event_log)

    # Caller's DataFrame must not be mutated
    pd.testing.assert_frame_equal(six_case_event_log, original_copy)

    # Output must be strictly JSON-serialisable
    serialized = json.dumps(result)
    assert isinstance(serialized, str)

    # 1. Case & Event counts
    assert result["total_cases"] == 6
    assert result["total_events"] == 27

    # 2. Variants
    assert result["top_variants"] == [
        {
            "variant": ["Submit", "Review", "Approve", "Ship"],
            "path": "Submit -> Review -> Approve -> Ship",
            "case_count": 3,
            "percentage": 50.0,
        },
        {
            "variant": ["Submit", "Review", "Reject", "Review", "Approve", "Ship"],
            "path": "Submit -> Review -> Reject -> Review -> Approve -> Ship",
            "case_count": 2,
            "percentage": 33.33,
        },
        {
            "variant": ["Submit", "FastCheck", "Reject"],
            "path": "Submit -> FastCheck -> Reject",
            "case_count": 1,
            "percentage": 16.67,
        },
    ]

    # 3. Case durations
    assert result["case_duration_seconds"] == {
        "average": 3150.0,
        "median": 3300.0,
    }

    # 4. All transitions & top 3 bottlenecks
    expected_transitions = [
        {"source": "Review", "target": "Approve", "avg_waiting_seconds": 2160.0, "frequency": 5},
        {"source": "Review", "target": "Reject", "avg_waiting_seconds": 900.0, "frequency": 2},
        {"source": "Approve", "target": "Ship", "avg_waiting_seconds": 600.0, "frequency": 5},
        {"source": "Submit", "target": "Review", "avg_waiting_seconds": 480.0, "frequency": 5},
        {"source": "FastCheck", "target": "Reject", "avg_waiting_seconds": 300.0, "frequency": 1},
        {"source": "Reject", "target": "Review", "avg_waiting_seconds": 300.0, "frequency": 2},
        {"source": "Submit", "target": "FastCheck", "avg_waiting_seconds": 0.0, "frequency": 1},
    ]
    assert result["transitions"] == expected_transitions
    assert result["top_bottlenecks"] == expected_transitions[:3]

    # 5. Rework
    assert result["rework"] == [
        {"activity": "Review", "affected_cases": 2},
    ]


def test_top_five_variants_cap():
    """When more than 5 distinct variants exist, only top 5 are returned."""
    # Create 7 cases: V1 appears 3 times; V2..V7 appear 1 time each (8 cases? 9 cases total)
    # Specifically: V1 (3 cases), V2 (2 cases), V3..V6 (1 case each) -> 6 variants, 9 cases
    rows = []
    # 3 cases for Start -> A
    for i in range(1, 4):
        rows.append({"case_id": f"A{i}", "activity": "Start", "timestamp": "2026-01-01 10:00:00"})
        rows.append({"case_id": f"A{i}", "activity": "StepA", "timestamp": "2026-01-01 10:10:00"})
    # 2 cases for Start -> B
    for i in range(1, 3):
        rows.append({"case_id": f"B{i}", "activity": "Start", "timestamp": "2026-01-01 10:00:00"})
        rows.append({"case_id": f"B{i}", "activity": "StepB", "timestamp": "2026-01-01 10:10:00"})
    # 4 singleton variants: StepC, StepD, StepE, StepF -> total 9 cases, 6 variants
    for label in ("StepC", "StepD", "StepE", "StepF"):
        rows.append({"case_id": label, "activity": "Start", "timestamp": "2026-01-01 10:00:00"})
        rows.append({"case_id": label, "activity": label, "timestamp": "2026-01-01 10:10:00"})

    result = analyze_process(pd.DataFrame(rows))
    assert result["total_cases"] == 9
    assert len(result["top_variants"]) == 5
    assert result["top_variants"][0]["variant"] == ["Start", "StepA"]
    assert result["top_variants"][0]["case_count"] == 3
    assert result["top_variants"][0]["percentage"] == 33.33
    assert result["top_variants"][1]["variant"] == ["Start", "StepB"]
    assert result["top_variants"][1]["case_count"] == 2
    assert result["top_variants"][1]["percentage"] == 22.22


def test_stable_sort_preserves_tied_timestamp_row_order():
    """Events with identical (case_id, timestamp) must retain their original row order."""
    # Interleave 3 tied-timestamp events for Case X across non-adjacent rows
    # Expected order after stable sort: First -> Second -> Third
    df = pd.DataFrame([
        {"case_id": "X", "activity": "First", "timestamp": "2026-02-01 08:00:00"},
        {"case_id": "Y", "activity": "Other", "timestamp": "2026-02-01 08:00:00"},
        {"case_id": "X", "activity": "Second", "timestamp": "2026-02-01 08:00:00"},
        {"case_id": "X", "activity": "Third", "timestamp": "2026-02-01 08:00:00"},
    ])
    result = analyze_process(df)
    paths = [v["variant"] for v in result["top_variants"]]
    assert ["First", "Second", "Third"] in paths


def test_single_event_case_handled_cleanly():
    """Single-event log has 0.0 durations, empty transitions/bottlenecks, and empty rework."""
    df = pd.DataFrame([
        {"case_id": "ONLY1", "activity": "Created", "timestamp": "2026-03-01 12:00:00"},
    ])
    result = analyze_process(df)
    assert result["total_cases"] == 1
    assert result["total_events"] == 1
    assert result["case_duration_seconds"] == {"average": 0.0, "median": 0.0}
    assert result["transitions"] == []
    assert result["top_bottlenecks"] == []
    assert result["rework"] == []
    assert result["top_variants"] == [
        {"variant": ["Created"], "path": "Created", "case_count": 1, "percentage": 100.0}
    ]


def test_validation_missing_required_columns():
    """Missing any of case_id, activity, timestamp raises clear validation error."""
    df = pd.DataFrame([{"case_id": "C1", "activity": "Start"}])
    with pytest.raises(ProcessMiningValidationError, match="timestamp"):
        analyze_process(df)

    df_no_case = pd.DataFrame([{"activity": "Start", "timestamp": "2026-01-01 10:00:00"}])
    with pytest.raises(ProcessMiningValidationError, match="case_id"):
        analyze_process(df_no_case)


def test_validation_unparseable_timestamps():
    """Unparseable timestamp strings raise a clear validation error."""
    df = pd.DataFrame([
        {"case_id": "C1", "activity": "Start", "timestamp": "2026-01-01 10:00:00"},
        {"case_id": "C1", "activity": "End", "timestamp": "not-a-date"},
    ])
    with pytest.raises(ProcessMiningValidationError, match="unparseable"):
        analyze_process(df)


def test_validation_empty_dataframe_or_no_cases():
    """Empty DataFrame raises ProcessMiningValidationError requiring at least one case."""
    empty_df = pd.DataFrame(columns=["case_id", "activity", "timestamp"])
    with pytest.raises(ProcessMiningValidationError, match="at least one case"):
        analyze_process(empty_df)


def test_validation_null_or_empty_case_id_and_activity():
    """Missing/empty case_id or activity values raise clear validation errors."""
    df_null_case = pd.DataFrame([
        {"case_id": None, "activity": "Start", "timestamp": "2026-01-01 10:00:00"},
    ])
    with pytest.raises(ProcessMiningValidationError, match="case_id"):
        analyze_process(df_null_case)

    df_empty_act = pd.DataFrame([
        {"case_id": "C1", "activity": "   ", "timestamp": "2026-01-01 10:00:00"},
    ])
    with pytest.raises(ProcessMiningValidationError, match="activity"):
        analyze_process(df_empty_act)


def test_validation_non_dataframe_rejected():
    """Non-DataFrame input raises ProcessMiningValidationError."""
    with pytest.raises(ProcessMiningValidationError, match="DataFrame"):
        analyze_process([{"case_id": "1", "activity": "A", "timestamp": "2026-01-01"}])  # type: ignore[arg-type]
