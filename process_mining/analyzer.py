"""
process_mining/analyzer.py
--------------------------
Deterministic process-mining analyzer built on PM4Py's current public API.
Computes case/event counts, top variants, case durations, transition waiting times,
top bottlenecks, and within-case rework metrics strictly in code.
"""

import math
import statistics
from typing import Any, Dict, List

import pandas as pd
import pm4py

REQUIRED_COLUMNS = ("case_id", "activity", "timestamp")


class ProcessMiningValidationError(ValueError):
    """Raised when event-log input fails validation for process mining."""


def _validate_and_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Validates required schema, timestamps, and non-emptiness; returns a stably sorted copy."""
    if not isinstance(df, pd.DataFrame):
        raise ProcessMiningValidationError(
            f"Expected a pandas DataFrame, got {type(df).__name__}."
        )

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ProcessMiningValidationError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Required columns are: {', '.join(REQUIRED_COLUMNS)}."
        )

    if df.empty:
        raise ProcessMiningValidationError(
            "Event log DataFrame is empty; at least one case is required."
        )

    work_df = df[list(REQUIRED_COLUMNS)].copy()

    if work_df["case_id"].isna().any():
        bad_count = int(work_df["case_id"].isna().sum())
        raise ProcessMiningValidationError(
            f"Column 'case_id' contains {bad_count} missing value(s); all events must belong to a case."
        )

    work_df["case_id"] = work_df["case_id"].astype(str)
    if (work_df["case_id"].str.strip() == "").any():
        raise ProcessMiningValidationError(
            "Column 'case_id' contains empty or whitespace-only values."
        )

    if work_df["activity"].isna().any():
        bad_count = int(work_df["activity"].isna().sum())
        raise ProcessMiningValidationError(
            f"Column 'activity' contains {bad_count} missing value(s); all events must name an activity."
        )

    work_df["activity"] = work_df["activity"].astype(str)
    if (work_df["activity"].str.strip() == "").any():
        raise ProcessMiningValidationError(
            "Column 'activity' contains empty or whitespace-only values."
        )

    missing_ts_mask = (
        work_df["timestamp"].isna()
        | (work_df["timestamp"].astype(str).str.strip() == "")
    )
    if missing_ts_mask.any():
        bad_count = int(missing_ts_mask.sum())
        raise ProcessMiningValidationError(
            f"Column 'timestamp' contains {bad_count} missing value(s)."
        )

    raw_timestamps = work_df["timestamp"]
    parsed_timestamps = pd.to_datetime(raw_timestamps, errors="coerce", utc=True)
    if parsed_timestamps.isna().any():
        bad_mask = parsed_timestamps.isna()
        bad_count = int(bad_mask.sum())
        bad_samples = [str(v) for v in raw_timestamps[bad_mask].head(3).tolist()]
        raise ProcessMiningValidationError(
            f"Column 'timestamp' contains {bad_count} unparseable value(s) "
            f"(e.g., {', '.join(repr(s) for s in bad_samples)})."
        )

    work_df["timestamp"] = parsed_timestamps

    if work_df["case_id"].nunique() < 1:
        raise ProcessMiningValidationError(
            "Event log must contain at least one case."
        )

    # Stable sort preserves original row order for tied (case_id, timestamp) pairs
    work_df = work_df.sort_values(
        by=["case_id", "timestamp"],
        kind="mergesort",
    ).reset_index(drop=True)

    return work_df


def _to_clean_float(value: Any, decimals: int = 2) -> float:
    """Converts numeric value to finite JSON-serialisable Python float."""
    if value is None:
        return 0.0
    num = float(value)
    if math.isnan(num) or math.isinf(num):
        return 0.0
    return round(num, decimals)


def analyze_process(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Runs deterministic process-mining analysis on an event log DataFrame.

    Args:
        df: pandas DataFrame containing columns 'case_id', 'activity', 'timestamp'.

    Returns:
        JSON-serialisable dictionary containing case/event counts, top 5 variants,
        average/median case duration (seconds), consecutive activity transitions and
        top 3 bottlenecks by average waiting time, and within-case rework counts.

    Raises:
        ProcessMiningValidationError: When input validation fails.
    """
    prepared_df = _validate_and_prepare(df)

    formatted_df = pm4py.format_dataframe(
        prepared_df,
        case_id="case_id",
        activity_key="activity",
        timestamp_key="timestamp",
    )

    total_cases = int(formatted_df["case:concept:name"].nunique())
    total_events = int(len(formatted_df))

    if total_cases < 1 or total_events < 1:
        raise ProcessMiningValidationError(
            "Event log must contain at least one valid case and event."
        )

    # 1. Top 5 process variants with case count and percentage
    variants_map = pm4py.get_variants(formatted_df)
    sorted_variants = sorted(
        variants_map.items(),
        key=lambda item: (-int(item[1]), item[0]),
    )
    top_variants: List[Dict[str, Any]] = []
    for variant_tuple, count in sorted_variants[:5]:
        variant_list = [str(act) for act in variant_tuple]
        case_count = int(count)
        top_variants.append({
            "variant": variant_list,
            "path": " -> ".join(variant_list),
            "case_count": case_count,
            "percentage": round((case_count / total_cases) * 100.0, 2),
        })

    # 2. Average and median case duration (in seconds)
    case_durations = [float(d) for d in pm4py.get_all_case_durations(formatted_df)]
    avg_duration = _to_clean_float(statistics.mean(case_durations)) if case_durations else 0.0
    median_duration = _to_clean_float(statistics.median(case_durations)) if case_durations else 0.0

    # 3. Consecutive transition average waiting times and top 3 bottlenecks
    dfg_freq, _, _ = pm4py.discover_dfg(formatted_df)
    perf_dfg, _, _ = pm4py.discover_performance_dfg(formatted_df)

    transitions: List[Dict[str, Any]] = []
    for edge, perf_stats in perf_dfg.items():
        source, target = edge
        if isinstance(perf_stats, dict):
            raw_mean = perf_stats.get("mean", 0.0)
        else:
            raw_mean = perf_stats
        transitions.append({
            "source": str(source),
            "target": str(target),
            "avg_waiting_seconds": _to_clean_float(raw_mean),
            "frequency": int(dfg_freq.get(edge, 0)),
        })

    transitions.sort(
        key=lambda item: (-item["avg_waiting_seconds"], item["source"], item["target"])
    )
    top_bottlenecks = [dict(t) for t in transitions[:3]]

    # 4. Rework: activities repeating within the same case and affected case counts
    rework_map = pm4py.get_rework_cases_per_activity(formatted_df)
    rework: List[Dict[str, Any]] = [
        {"activity": str(activity), "affected_cases": int(affected)}
        for activity, affected in sorted(
            rework_map.items(),
            key=lambda item: (-int(item[1]), str(item[0])),
        )
        if int(affected) > 0
    ]

    return {
        "total_cases": total_cases,
        "total_events": total_events,
        "top_variants": top_variants,
        "case_duration_seconds": {
            "average": avg_duration,
            "median": median_duration,
        },
        "transitions": transitions,
        "top_bottlenecks": top_bottlenecks,
        "rework": rework,
    }
