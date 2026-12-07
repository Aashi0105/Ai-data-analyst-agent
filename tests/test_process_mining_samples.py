"""
tests/test_process_mining_samples.py
------------------------------------
Verifies process_mining.analyze_process directly against the committed
SYNTHETIC sample file samples/synthetic_order_process.csv with hand-derived assertions.
"""

from pathlib import Path
import pandas as pd
import pytest

from process_mining import analyze_process


@pytest.fixture(autouse=True)
def block_gemini_network(monkeypatch):
    """Ensure no GEMINI_API_KEY / GOOGLE_API_KEY or real Gemini client calls happen."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    from google import genai

    def _forbid_client(*args, **kwargs):
        raise AssertionError("Real Gemini network calls are forbidden in tests.")

    monkeypatch.setattr(genai, "Client", _forbid_client)


def test_synthetic_order_process_csv_exact_hand_derived_metrics():
    """
    Hand-derived expected values from samples/synthetic_order_process.csv:

    Cases (6) and Events (27):
      C1: Submit(10:00) -> Review(10:05, +300s) -> Approve(10:25, +1200s) -> Ship(10:35, +600s)
          Events = 4, Duration = 35m = 2100.0s
      C2: Submit(09:00) -> Review(09:05, +300s) -> Approve(09:35, +1800s) -> Ship(09:45, +600s)
          Events = 4, Duration = 45m = 2700.0s
      C3: Submit(08:00) -> Review(08:15, +900s) -> Approve(09:15, +3600s) -> Ship(09:25, +600s)
          Events = 4, Duration = 85m = 5100.0s
      C4: Submit(12:00) -> Review(12:05, +300s) -> Reject(12:20, +900s) -> Review(12:25, +300s)
          -> Approve(12:55, +1800s) -> Ship(13:05, +600s)
          Events = 6, Duration = 65m = 3900.0s, Rework = Review
      C5: Submit(14:00) -> Review(14:10, +600s) -> Reject(14:25, +900s) -> Review(14:30, +300s)
          -> Approve(15:10, +2400s) -> Ship(15:20, +600s)
          Events = 6, Duration = 80m = 4800.0s, Rework = Review
      C6: Submit(16:00) -> FastCheck(16:00, +0s) -> Reject(16:05, +300s)
          Events = 3, Duration = 5m = 300.0s

    Totals:
      total_cases = 6
      total_events = 4 + 4 + 4 + 6 + 6 + 3 = 27

    Variants:
      1) Submit -> Review -> Approve -> Ship:                     3 cases (3/6 * 100 = 50.0%)
      2) Submit -> Review -> Reject -> Review -> Approve -> Ship: 2 cases (2/6 * 100 = 33.33%)
      3) Submit -> FastCheck -> Reject:                           1 case  (1/6 * 100 = 16.67%)

    Case Duration (seconds):
      Sorted = [300.0, 2100.0, 2700.0, 3900.0, 4800.0, 5100.0]
      Average = (300 + 2100 + 2700 + 3900 + 4800 + 5100) / 6 = 18900 / 6 = 3150.0
      Median  = (2700 + 3900) / 2 = 3300.0

    Transitions & Top 3 Bottlenecks:
      Review -> Approve:   (1200+1800+3600+1800+2400)/5 = 10800/5 = 2160.0s (freq 5)  [#1]
      Review -> Reject:    (900+900)/2                  = 1800/2  = 900.0s  (freq 2)  [#2]
      Approve -> Ship:     (600+600+600+600+600)/5      = 3000/5  = 600.0s  (freq 5)  [#3]
      Submit -> Review:    (300+300+900+300+600)/5      = 2400/5  = 480.0s  (freq 5)
      FastCheck -> Reject: 300/1                        = 300.0s  (freq 1)
      Reject -> Review:    (300+300)/2                  = 600/2   = 300.0s  (freq 2)
      Submit -> FastCheck: 0/1                          = 0.0s    (freq 1)

    Rework:
      Review repeats inside C4 and C5 -> affected_cases = 2
    """
    sample_path = Path(__file__).resolve().parent.parent / "samples" / "synthetic_order_process.csv"
    df = pd.read_csv(sample_path)

    result = analyze_process(df)

    assert result["total_cases"] == 6
    assert result["total_events"] == 27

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

    assert result["case_duration_seconds"] == {
        "average": 3150.0,
        "median": 3300.0,
    }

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

    assert result["rework"] == [
        {"activity": "Review", "affected_cases": 2},
    ]
