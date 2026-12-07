/**
 * Synthetic 6-case event log for demonstrating Event Log Analysis without uploading a local file.
 * Mirrors the deterministic 6-case order-approval test log (27 events, 3 variants,
 * Review rework in 2 cases, and a Review -> Approve bottleneck averaging 36 min).
 */
export const SYNTHETIC_SAMPLE_FILENAME = "synthetic_order_process.csv";

export const SYNTHETIC_SAMPLE_EVENT_LOG_CSV = [
  "case_id,activity,timestamp",
  "C1,Submit,2026-01-01 10:00:00",
  "C1,Review,2026-01-01 10:05:00",
  "C1,Approve,2026-01-01 10:25:00",
  "C1,Ship,2026-01-01 10:35:00",
  "C2,Submit,2026-01-02 09:00:00",
  "C2,Review,2026-01-02 09:05:00",
  "C2,Approve,2026-01-02 09:35:00",
  "C2,Ship,2026-01-02 09:45:00",
  "C3,Submit,2026-01-03 08:00:00",
  "C3,Review,2026-01-03 08:15:00",
  "C3,Approve,2026-01-03 09:15:00",
  "C3,Ship,2026-01-03 09:25:00",
  "C4,Submit,2026-01-04 12:00:00",
  "C4,Review,2026-01-04 12:05:00",
  "C4,Reject,2026-01-04 12:20:00",
  "C4,Review,2026-01-04 12:25:00",
  "C4,Approve,2026-01-04 12:55:00",
  "C4,Ship,2026-01-04 13:05:00",
  "C5,Submit,2026-01-05 14:00:00",
  "C5,Review,2026-01-05 14:10:00",
  "C5,Reject,2026-01-05 14:25:00",
  "C5,Review,2026-01-05 14:30:00",
  "C5,Approve,2026-01-05 15:10:00",
  "C5,Ship,2026-01-05 15:20:00",
  "C6,Submit,2026-01-06 16:00:00",
  "C6,FastCheck,2026-01-06 16:00:00",
  "C6,Reject,2026-01-06 16:05:00",
].join("\n");
