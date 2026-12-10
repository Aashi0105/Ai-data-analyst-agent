"""
samples/generate_synthetic_large_log.py
---------------------------------------
Deterministic generator for samples/synthetic_event_log_large.csv.
Produces 200 synthetic order-fulfillment cases with 4 variants,
a deliberate bottleneck transition (Approve -> Fulfill), and within-case rework
(Quality Check repeated in rework cases) using a fixed random seed.
"""

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

SEED = 42
NUM_CASES = 200
OUTPUT_PATH = Path(__file__).resolve().parent / "synthetic_event_log_large.csv"


def generate_log() -> None:
    rng = random.Random(SEED)
    base_start = datetime(2026, 2, 1, 8, 0, 0)

    # Four synthetic process variants with realistic frequencies
    variants = [
        ("standard", ["Receive Order", "Validate Payment", "Approve", "Fulfill", "Deliver"], 110),
        ("rework_qc", ["Receive Order", "Validate Payment", "Quality Check", "Approve", "Quality Check", "Fulfill", "Deliver"], 45),
        ("expedited", ["Receive Order", "Approve", "Fulfill", "Deliver"], 30),
        ("cancelled", ["Receive Order", "Validate Payment", "Cancel Order"], 15),
    ]

    case_plan = []
    for name, steps, count in variants:
        case_plan.extend([(name, steps)] * count)
    rng.shuffle(case_plan)

    rows = []
    for idx, (_, steps) in enumerate(case_plan, start=1):
        case_id = f"ORD-{idx:04d}"
        current_ts = base_start + timedelta(hours=idx * 2, minutes=rng.randint(0, 45))

        for step_idx, activity in enumerate(steps):
            if step_idx > 0:
                prev_activity = steps[step_idx - 1]
                if prev_activity == "Approve" and activity == "Fulfill":
                    # Deliberate bottleneck: 18 to 36 hours wait
                    delta = timedelta(minutes=rng.randint(18 * 60, 36 * 60))
                elif prev_activity == "Quality Check":
                    delta = timedelta(minutes=rng.randint(25, 90))
                else:
                    delta = timedelta(minutes=rng.randint(5, 40))
                current_ts = current_ts + delta

            rows.append({
                "case_id": case_id,
                "activity": activity,
                "timestamp": current_ts.strftime("%Y-%m-%d %H:%M:%S"),
            })

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "activity", "timestamp"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    generate_log()
