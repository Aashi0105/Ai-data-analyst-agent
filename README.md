# AI Data Analyst Agent

[![CI](https://github.com/Aashi0105/Ai-data-analyst-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Aashi0105/Ai-data-analyst-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> An AI-powered analytics tool that lets HR managers, ops teams, and anyone who works with spreadsheets ask plain-English questions about their data — no Python required.

---

## Preview

![Landing page](docs/screenshots/landing_before.png)
*Landing page*

![Live result — 131ms to first chart](docs/screenshots/landing_after.png)
*Live result — 131ms to first chart*

---

## What problem does it solve?

Maya is an operations lead who makes daily decisions with spreadsheets, but she is blocked whenever a question requires complex filtering, multi-column groupings, or pivot tables. Today, she either spends hours wrestling with nested spreadsheet formulas or waits days for an engineer or data analyst to write a Python script. With AI Data Analyst Agent, Maya can upload her CSV and ask questions in plain English to get answers, charts, and business interpretations in seconds. Critically, this solves the fundamental trust problem of generative AI in data analytics: instead of presenting "black-box" numbers that could be hallucinations, every answer shows the exact, validated Python/Pandas code that computed it, allowing Maya or her technical teammates to audit the underlying calculations with 100% confidence.

---

## How it works

1. Upload a CSV or use the sample e-commerce dataset for instant one-click demonstration.
2. The agent profiles your data and identifies what questions make sense to ask based on detected columns, types, and distributions.
3. Ask a question in plain English through the natural-language query workspace.
4. The agent generates Pandas code, validates it against a strict AST safety ruleset, and executes it in an isolated sandbox.
5. Results come back with an interactive chart, a plain-English explanation, and the transparent Python code that produced the answer.

---

## Key Features

| Feature | What it does | Why it matters | Status |
| :--- | :--- | :--- | :--- |
| **Natural language analysis** | Converts questions to executable Pandas code via Gemini 2.5 Flash with schema-grounded prompting | No Python needed | ✅ Live |
| **Three-layer safety pipeline** | AST whitelist validation + Windows Job Objects + Linux Docker sandbox | Generated code cannot access files, network, or system resources | ✅ Live |
| **Automatic insight discovery** | Surfaces segment analysis, trends, outliers, and correlations on upload using deterministic Pandas — never LLM-invented numbers | Finds patterns users didn't know to ask about | ✅ Live |
| **Structured explanations** | Returns Finding, Evidence, Interpretation, Limitations, Next Steps per result | Users understand why the answer matters, not just what it is | ✅ Live |
| **Graceful quota handling** | Pre-calculated examples load instantly when AI quota is exhausted; per-session rate limiting prevents one user from using the daily allocation | Tool remains useful even without live AI | ✅ Live |
| **Bounded dataset lifecycle** | TTL expiration, LRU eviction, memory accounting, active-analysis reference counting | Data is never stored permanently | ✅ Live |

---

## Product Metrics

### Success definition
> *"Success is a new visitor reaching a correct, trusted answer within 2 minutes of arrival."*

### Measured results

| Metric | Target | Measured |
| :--- | :--- | :--- |
| **Time to first chart (sample dataset)** | < 10s | 131ms |
| **Test suite coverage** | > 400 tests | 454 passing |
| **Analysis safety** | Zero unsafe code executions | Verified — AST + sandbox blocks all test vectors |
| **Quota resilience** | Tool usable when quota exhausted | ✅ Saved examples load in < 200ms |

### What I'd measure next (if deployed)
- **Upload-to-insight conversion rate:** % of uploaded datasets that lead to at least one successful analysis session.
- **Engagement depth:** Average questions asked per session.
- **Retention signal:** % of users who return within 7 days.

---

## Architecture

```
User Question
     ↓
Schema-Grounded Prompt (column names, dtypes, 3 masked sample rows)
     ↓
Gemini 2.5 Flash → Pandas Code
     ↓
AST Validator (whitelist: no imports, loops, eval, exec, file I/O)
     ↓
Sandbox Execution (Windows Job Objects / Linux Docker)
     ↓
Deterministic Explanation Engine
(Finding → Evidence → Interpretation → Limitations → Next Steps)
     ↓
Result + Chart + Code Audit
```

### Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend** | Next.js, React, TypeScript, Recharts |
| **Backend API** | Python, FastAPI |
| **AI** | Google Gemini 2.5 Flash |
| **Data** | Pandas, NumPy |
| **Security** | AST validation, Windows Job Objects, Linux Docker |
| **Testing** | pytest (454 tests), GitHub Actions CI |

---

## Privacy

> *"Your data is processed securely: only column names, data types, and 3 sample rows are sent to Google Gemini for analysis. Data is held in memory for up to 1 hour, then automatically deleted. Do not upload files containing sensitive personal information."*

Technical details:
- **What is sent to Gemini:** column names, data types, and 3 sample rows (PII-masked before transmission).
- **Storage:** in-memory only, 1-hour TTL, maximum 15 concurrent datasets.
- **Disk:** no dataset files are written to disk permanently.
- **Free tier note:** Google's Gemini free tier terms permit Google to use submitted content to improve its models. Do not submit confidential or sensitive data.

---

## Setup

### Prerequisites
- **Python 3.10+** (Python 3.12 recommended)
- **Node.js 18+** & **npm**
- **Git**

### 1. Clone the Repository
```bash
git clone https://github.com/Aashi0105/Ai-data-analyst-agent.git
cd Ai-data-analyst-agent
```

### 2. Backend Setup
Create a virtual environment and install dependencies:
- **On Windows (PowerShell):**
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```
- **On macOS / Linux:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  pip install -r requirements.txt
  ```

Configure environment variables:
```bash
cp .env.example .env
```
Edit `.env` and add your Google Gemini API key:
```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
```
*(Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/)).*

Launch the FastAPI backend:
```bash
uvicorn backend.main:app --port 8000
```
- API endpoint: `http://localhost:8000`
- Swagger UI docs: `http://localhost:8000/docs`

### 3. Frontend Setup
In a second terminal window:
```bash
cd frontend
npm install
```

Configure frontend environment variables:
```bash
cp .env.example .env.local
```
*(Defaults to `NEXT_PUBLIC_API_URL=http://localhost:8000`).*

Start the development server:
```bash
npm run dev
```
Open your browser and navigate to `http://localhost:3000`.

---

## Known Limitations

| Limitation | Detail |
| :--- | :--- |
| **Shared quota** | Free Gemini tier: ~20 requests/day shared across all users. Per-session limit of 5 analyses. |
| **Single worker** | In-memory store is not suitable for concurrent production deployment across multiple workers. |
| **No authentication** | Anyone with the URL can upload data. Not suitable for sensitive or confidential datasets. |
| **In-memory only** | Data is lost on server restart. No persistent storage. |
| **CSV only** | Does not support Excel, SQL databases, JSON, or other formats in the current version. |

---

## What I'd Build Next

1. **SQL database connection** — Most business data lives in databases, not CSV files. Connecting directly to PostgreSQL or MySQL would remove the export step entirely.

2. **Saved analysis history** — Users currently lose their previous questions when they close the browser. Session persistence would let them build on previous analyses and share findings with colleagues.

3. **Multi-user authentication** — The current tool is demo-grade. Adding login would enable teams to share datasets securely and track individual usage, making the tool suitable for real organizational deployment.

---

## Running Tests

Run the test suite locally:
```bash
pytest tests/ -k "not test_docker_real_container" -v
```

*Verified result:* **454 passed, 0 failed, 3 deselected**.

Tests cover AST validation, sandbox execution, API endpoints, dataset lifecycle, automatic insights, analytical explanations, product metrics logging, and process mining (PM4Py computation, endpoint validation, grounded insights validation, and synthetic sample verification).

---

## Event Log Analysis (Process Mining)

In addition to ad-hoc Data Exploration, the application includes an **Event Log Analysis** mode powered deterministically by `pm4py` (`2.7.23.16`). Users upload a CSV event log, confirm or edit the `case_id` / `activity` / `timestamp` column mapping, and inspect workflow variants, duration statistics, bottlenecks, rework, and grounded AI recommendations.

### Required CSV Format
Every row represents one event with at least three columns (exact names or mapped via the UI / multipart form fields):
- `case_id` — unique identifier grouping events belonging to the same process instance
- `activity` — step or action name executed
- `timestamp` — parseable date/time string (stably sorted by `(case_id, timestamp)` preserving input row order on ties)

### Endpoint: `POST /process-mining/analyze`
Accepts a `.csv` file upload (up to 25 MiB) plus optional multipart form fields (`case_id`, `activity`, `timestamp`; blank values default to `"case_id"`, `"activity"`, `"timestamp"`). Returns HTTP `400` on invalid CSVs, duplicate mappings, missing columns, or unparseable timestamps, and HTTP `413` for oversized uploads.

```bash
curl -X POST "http://localhost:8000/process-mining/analyze" \
  -F "file=@samples/synthetic_order_process.csv" \
  -F "case_id=case_id" \
  -F "activity=activity" \
  -F "timestamp=timestamp"
```

### Computed Metrics (100% Deterministic via PM4Py)
- `total_cases` and `total_events`
- `top_variants` — top 5 activity sequences with `case_count` and `percentage` of total cases
- `case_duration_seconds` — `average` and `median` case durations in seconds
- `transitions` & `top_bottlenecks` — average waiting time (`avg_waiting_seconds`) and `frequency` for every consecutive activity pair, plus the top 3 bottleneck transitions
- `rework` — activities that repeat within the same case alongside `affected_cases`

### Grounded AI Insights, Output Validator & Fallback
- **Metrics-only LLM prompt:** Raw CSV rows and timestamps are never sent to Gemini. Only the computed metrics JSON (totals, top 5 variants, top 20 transitions by frequency, top 3 bottlenecks, rework counts, and code-computed human-readable durations) is transmitted, with activity names truncated to 80 characters and explicitly framed as untrusted data.
- **Output validator & retry:** `generate_process_insights` parses Gemini's JSON response, and `validate_process_insights` enforces the schema (`summary` of at most 120 words and 2-3 investigatory recommendations, each citing a `metric_basis`) while checking every cited number, arrow transition (`->` or `→`), arrow-chain variant, quoted identifier, and `rework:`/`activity:` reference in `metric_basis` against the sent JSON payload. Plain-prose activity names without these markers are not individually checked. If validation fails, it logs the validation reason (never prompt content or API keys) and retries once within a 10s per-attempt timeout and 20s total insights budget.
- **Fail-safe fallback:** If validation fails twice, the time budget is exceeded, or no `GEMINI_API_KEY` is configured, the endpoint still returns all computed metrics with `insights.status = "unavailable"` (`"insights unavailable"`).

### Sample Event Logs (SYNTHETIC)
Two **SYNTHETIC** sample logs are included under `samples/` for testing and demonstration:
- `samples/synthetic_order_process.csv` — **SYNTHETIC** 6-case, 27-event order-approval log (3 variants, `Review` rework in 2 cases, and a `Review -> Approve` bottleneck), matching the frontend's built-in `"Load synthetic sample log"` button (`frontend/lib/sampleEventLog.ts`).
- `samples/synthetic_event_log_large.csv` — **SYNTHETIC** 200-case, 1,030-event log (4 variants, `Quality Check` rework, and an `Approve -> Fulfill` bottleneck), deterministically generated by `samples/generate_synthetic_large_log.py` with fixed random seed `42`.

### Known limitations
- `top_bottlenecks` are ranked by mean waiting time, so a rare transition with a single occurrence can rank first; check the `frequency` field.
- `rework` counts any repeated activity within a case and cannot tell expected repetition from errors.
- When several events in a case share an identical timestamp, their order follows the input row order.

---

## Public demo mode

To deploy a public demo safely without a host Docker daemon or unrestricted LLM usage, configure `DEMO_MODE=true` alongside rate limits and a global daily Gemini cap.

### Behavior in demo mode
- **Data Exploration (`DEMO_MODE=true`):** Custom CSV uploads (`POST /api/datasets/upload`) and live code generation/execution (`POST /api/analyze`) return HTTP `403`. Loading the built-in sample dataset (`POST /api/datasets/sample`) and viewing pre-calculated examples (`GET /api/examples`) remain enabled without outbound Gemini calls.
- **Event Log Analysis (`POST /process-mining/analyze`):** Remains enabled (stateless PM4Py analysis) with an IP rate limit, upload size cap, and fallback to `"insights unavailable"` if `GEMINI_DAILY_CAP` is reached.
- **Health & Frontend:** `GET /api/health` includes `"demo_mode": true` and omits `datasets_in_memory` in demo mode. The frontend disables custom uploads and live question submission while keeping saved examples and Event Log Analysis interactive.

### Environment variables

| Variable | Default | Description |
| --- | --- | --- |
| `DEMO_MODE` | unset (off) | Strictly enabled only by `"true"`, `"1"`, or `"yes"` (case-insensitive). |
| `NEXT_PUBLIC_DEMO_MODE` | unset (off) | Optional build/runtime frontend flag (`"true"`, `"1"`, `"yes"`) before `/api/health` responds. |
| `GEMINI_DAILY_CAP` | `0` (unlimited) | Global UTC daily cap on outbound Gemini calls across Data Exploration and Process Mining (e.g., set `100` for a public demo). |
| `RATE_LIMIT_UPLOAD_PER_HOUR` | `10` | Per-IP hourly limit for `POST /api/datasets/upload` when `DEMO_MODE` is off (`0` disables). |
| `RATE_LIMIT_SAMPLE_PER_HOUR` | `30` | Per-IP hourly limit for `POST /api/datasets/sample` (`0` disables). |
| `RATE_LIMIT_ANALYZE_PER_HOUR` | `30` | Per-IP hourly limit for `POST /api/analyze` when `DEMO_MODE` is off (`0` disables). |
| `RATE_LIMIT_PROCESS_MINING_PER_HOUR` | `15` | Per-IP hourly limit for `POST /process-mining/analyze` (`0` disables). |
| `PROCESS_MINING_MAX_UPLOAD_MB` | `25` | Max CSV upload size (in MiB, minimum `1`) for `POST /process-mining/analyze`. |
| `METRICS_ADMIN_TOKEN` | unset | Required via `Authorization: Bearer <token>` or `X-Admin-Token` header on `GET /api/metrics/summary`. Fails closed (`403`) in `DEMO_MODE` if unset. |
| `METRICS_LOG_FILE` | `metrics_log.jsonl` | Path to append-only JSON Lines telemetry file (`GET /api/metrics/summary` also reads legacy JSON-array logs). |
| `METRICS_LOG_STDOUT` | `"true"` | Emits structured JSON metrics events to stdout (`"true"`, `"1"`, or `"yes"`). |
| `TRUST_PROXY_HEADERS` | `"false"` | Set `"true"` behind a reverse proxy to derive client IP from `X-Forwarded-For`. |
| `TRUST_PROXY_HOPS` | `1` | Number of trusted hops from the **right** of `X-Forwarded-For` (e.g., `1` reads the rightmost proxy-appended IP, ignoring client-spoofed leftmost entries). |

### Single-worker caveat
The IP rate limiter (1-hour sliding window, bounded to `10,000` tracked `(endpoint, ip)` entries) and the `GEMINI_DAILY_CAP` counter live in Python process memory. Deploy with a single worker (`uvicorn backend.main:app --workers 1`); multi-worker or multi-instance deployments maintain separate per-process counters unless backed by a shared store such as Redis.

---

## License

This project is licensed under the terms of the [MIT License](LICENSE).
