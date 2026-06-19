# Model Regression Detection System (MRDS)

> A production-grade CI/CD pipeline for continuous LLM quality assurance.  
> Detects prompt regressions, scores output quality across three dimensions, and alerts the team — before bad prompts reach production.

[![Unit Tests](https://img.shields.io/badge/tests-71%20passing-brightgreen)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)]()
[![Ollama](https://img.shields.io/badge/LLM-Ollama%20%28local%29-orange)]()
[![License](https://img.shields.io/badge/license-MIT-lightgrey)]()

---

## Table of Contents

- [What It Is](#what-it-is)
- [Why It Is](#why-it-is)
- [How It Is](#how-it-is)
- [When It Is](#when-it-is)
- [Getting Started](#getting-started)
- [Maintenance & Runbooks](#maintenance--runbooks)

---

## What It Is

MRDS is a **CI/CD-style regression detection pipeline** for LLM-powered features. It continuously evaluates a versioned prompt against a hand-curated golden dataset, scores the results across three quality dimensions, diffs against historical baselines, and fires Slack alerts before regressions reach production.

The system is built entirely on **local, open-source infrastructure** — no OpenAI API, no cloud eval platform, no per-token billing. Every eval run costs zero dollars and works offline.

### Core capabilities

| Capability | Detail |
|---|---|
| **Prompt versioning** | Prompts stored as immutable YAML files in `/prompts/vN/`. Changing a prompt = creating a new version, never editing in place. |
| **Golden dataset** | 60 hand-labelled test cases across 4 categories and 3 difficulty tiers, including edge cases: typos, sarcasm, multilingual, ambiguous multi-intent. |
| **Multi-dimensional scoring** | Three independent signals per sample: exact category match, LLM-as-judge (1–5), BGE embedding cosine similarity (0–1). |
| **Regression diffing** | Per-sample comparison against the previous run. Identifies exactly which samples flipped from pass → fail and by how much. |
| **Drift detection** | 7-run moving average. Flags gradual degradation that single-run deltas miss. |
| **HTML reports** | Self-contained single-file reports with a Chart.js trend line, regression tables, and full per-sample breakdowns. |
| **Slack alerting** | Block Kit messages with pass/warn/fail colour coding, top regression details, and a direct link to the HTML report. |
| **CI/CD integration** | GitHub Actions workflow + pre-push git hook. Exit codes 0/1/2 map to pass/warn/critical for native CI integration. |
| **Docker-native** | Multi-stage image with host Ollama networking. Runs anywhere a Docker daemon runs. |

---

## Why It Is

### The problem with shipping prompts blindly

A prompt is not a static config file. It is a specification that compiles differently depending on the model version, temperature, quantisation level, and even GPU kernel non-determinism. Teams that treat prompt changes like comment edits — merge and ship — discover regressions in production through customer complaints, not test suites.

Concretely, the failure modes we have observed and designed against:

- **Silent category drift**: A prompt edit intended to improve billing classification accidentally degrades account classification by 12%. Neither change is immediately obvious in a code review.
- **Gradual model degradation**: Ollama model updates (e.g. `llama3` → `llama3.1`) shift output distributions. A single run delta may look fine (-1%); accumulated over seven runs it becomes a -9% drift that constitutes a real regression.
- **Formatting fragility**: Local models under 13B parameters frequently violate JSON output contracts after prompt edits. The system catches this as a `parse_retries` spike before it breaks downstream consumers.

### Why this local stack, specifically

We evaluated hosted eval platforms (LangSmith, Weights & Biases Prompts, Braintrust) and rejected them for this use case. The reasoning is documented here so future engineers do not re-litigate it.

| Decision | Rejected alternative | Reason |
|---|---|---|
| **Ollama** for inference | OpenAI API | Zero cost per eval run. Full offline capability. Reproducible model versions via `ollama pull model:tag`. |
| **SQLite** for history | PostgreSQL, DynamoDB | No infrastructure to manage. The eval database is a single file, version-controlled alongside the code, and queryable with standard SQL tools. WAL mode handles concurrent read/write between the runner and reporter without a connection pool. |
| **sentence-transformers** (`all-MiniLM-L6-v2`) for embeddings | OpenAI `text-embedding-3-small` | ~80 MB one-time download, then zero latency overhead and zero cost. Cosine similarity scores are comparable for short-sentence semantic evaluation. |
| **LLM-as-judge via Ollama** | GPT-4 as judge | The same local model can judge its own summaries. This introduces self-evaluation bias (acknowledged), but the embedding similarity signal acts as an independent check. For teams with a GPT-4 budget, swapping `judge_model` in `ScoringConfig` is a one-line change. |
| **Jinja2 + Chart.js** for reports | Streamlit, Grafana | A self-contained `.html` file is portable, archivable, attachable to Slack, and renderable without a running server. The CDN dependency for Chart.js degrades gracefully (chart missing, data intact). |
| **GitHub Actions** for CI | Jenkins, CircleCI | Native to any GitHub repository. The self-hosted runner path (for GPU access) is documented. No additional infrastructure for standard usage. |

---

## How It Is

### System architecture

```
  TRIGGER
  ───────
  git push (prompts/** changed)
  ─── OR ───
  workflow_dispatch (manual / cron)
  ─── OR ───
  pre-push hook (local dev)
         │
         ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  GitHub Actions Runner  (or local shell)                        │
  │                                                                 │
  │  ┌──────────────────────────────────────────────────────────┐  │
  │  │  Docker Container  (model-regression-detection:latest)   │  │
  │  │                                                          │  │
  │  │  1. Load PromptConfig                                    │  │
  │  │     prompts/vN/email_classifier.yaml                     │  │
  │  │            │                                             │  │
  │  │            ▼                                             │  │
  │  │  2. DatasetLoader                                        │  │
  │  │     data/golden_dataset/email_classifier_v1.json         │  │
  │  │     60 samples (filterable by difficulty / tag)          │  │
  │  │            │                                             │  │
  │  │            ▼                                             │  │
  │  │  3. EvalRunner  (asyncio + Semaphore)                    │  │
  │  │     ├── asyncio.gather() → N concurrent slots            │  │
  │  │     └── EmailClassifier.classify() per sample            │  │
  │  │                    │                                     │  │
  │  │         host.docker.internal:11434                       │  │
  │  └──────────────┼───────────────────────────────────────────┘  │
  └─────────────────┼───────────────────────────────────────────────┘
                    │  HTTP (Ollama API)
                    ▼
  ┌─────────────────────────────────────┐
  │  Ollama  (host machine)             │
  │  model: llama3 / mistral / phi3     │
  │  ├── Classifier inference           │
  │  └── LLM-as-judge inference         │
  └─────────────────────────────────────┘
                    │
                    ▼  ClassificationOutput × 60
  ┌─────────────────────────────────────────────────────────────┐
  │  ScoringEngine                                              │
  │                                                             │
  │  ┌──────────────────┐  ┌──────────────────────────────┐   │
  │  │ Category Match   │  │  LLM Judge (async Ollama)    │   │
  │  │ binary 0 or 1    │  │  system prompt → score 1–5   │   │
  │  └──────────────────┘  └──────────────────────────────┘   │
  │                         ┌──────────────────────────────┐   │
  │                         │  BGE Embedding Similarity    │   │
  │                         │  all-MiniLM-L6-v2 (local)   │   │
  │                         │  cosine sim predicted vs ref │   │
  │                         └──────────────────────────────┘   │
  │                 ↑ runs in ThreadPoolExecutor (non-blocking) │
  └─────────────────────┬───────────────────────────────────────┘
                        │  SampleScore × 60
                        ▼
  ┌─────────────────────────────────────────────────────────────┐
  │  SQLiteStorage  (WAL mode)                                  │
  │  data/runs/eval_history.db                                  │
  │  ├── runs table        (one row per run, aggregates)        │
  │  └── sample_scores     (one row per sample per run)         │
  └─────────────────────┬───────────────────────────────────────┘
                        │
                        ▼
  ┌─────────────────────────────────────────────────────────────┐
  │  RunComparator                                              │
  │  ├── Per-sample diff (baseline ↔ current)                  │
  │  ├── Pass rate delta → PASS / WARN / CRITICAL              │
  │  └── 7-run moving average → drift flag                     │
  └────────────┬────────────────────────┬────────────────────────┘
               │                        │
               ▼                        ▼
  ┌────────────────────┐   ┌──────────────────────────────┐
  │  HTML Report       │   │  Slack Alert (Block Kit)     │
  │  reports/*.html    │   │  status + top regressions    │
  │  Chart.js trend    │   │  + link to HTML report       │
  └────────────────────┘   └──────────────────────────────┘
               │
               ▼
  exit 0 (PASS) | exit 1 (WARN) | exit 2 (CRITICAL)
  ↑ consumed by GitHub Actions / git hook / CI system
```

### Multi-dimensional scoring matrix

Each of the 60 samples is scored independently across three signals. The composite summary score is the unweighted average of available signals, normalised to 0–1.

| Signal | Type | Range | Implementation | When it can be `None` |
|---|---|---|---|---|
| **Category Match** | Binary | 0 or 1 | `predicted_category == expected_category` (StrEnum equality) | Never — always computed |
| **LLM-as-Judge** | Ordinal → continuous | 1–5 (stored as float) | Ollama chat call with a structured judge system prompt. Response parsed with regex `\b([1-5])\b` — handles prose wrapping. | `--no-judge` flag or judge model timeout |
| **BGE Embedding Similarity** | Continuous | 0–1 | `sentence-transformers` `all-MiniLM-L6-v2`. Cosine similarity between `predicted_summary` and `expected_summary` embeddings. Runs in `ThreadPoolExecutor` to avoid blocking the asyncio loop. | `--no-embeddings` flag or import error |
| **Composite Score** | Continuous | 0–1 | `mean([normalised_judge, embedding_sim])` for available signals. LLM judge normalised as `(score - 1) / 4`. | All upstream signals are `None` |

#### Regression classification rules

A sample is flagged as a **regression** if either:
1. `baseline_category_match=True` AND `current_category_match=False` (classification flipped), OR
2. `composite_score_delta < -0.15` while not improving on category match.

An **improvement** is the symmetric opposite. Samples that change summary score by less than ±0.15 without a category flip are considered stable and not surfaced in the report.

#### Pass rate thresholds

| Delta vs. baseline | Status | CI exit code |
|---|---|---|
| `> -3%` | PASS | 0 |
| `-3%` to `-8%` | WARN | 1 |
| `< -8%` | CRITICAL | 2 |
| Drift detected (7-run avg) | Upgrades PASS → WARN | — |

Thresholds are configurable via environment variables or `--warn-delta` / `--critical-delta` CLI flags.

### Pydantic schema hierarchy

```
PromptConfig          (prompts/vN/*.yaml → validated on load)
ClassificationInput   (golden sample converted to classifier input)
ClassificationOutput  (Ollama response, parsed + validated)
SampleScore           (ClassificationOutput + all scoring dimensions)
RunResult             (60× SampleScore + computed aggregates)
ComparisonResult      (RunResult diff + regression items + drift)
```

All schemas use Pydantic v2 with `@computed_field` for derived metrics. `RunResult.category_pass_rate`, `avg_llm_judge_score`, and `avg_embedding_similarity` are computed properties — they cannot drift out of sync with `sample_scores`.

### Tech stack

| Component | Technology | Version | Role |
|---|---|---|---|
| Language | Python | 3.11+ | Async-first, strict type hints, Pydantic v2 |
| LLM inference | Ollama | latest | Local model serving (llama3 / mistral / phi3) |
| Embedding model | sentence-transformers `all-MiniLM-L6-v2` | 3.x | Semantic similarity scoring — ~80 MB, runs on CPU |
| Schema validation | Pydantic v2 | 2.7+ | All I/O contracts, `@computed_field` for derived metrics |
| Async framework | asyncio + `ollama` SDK | stdlib | Semaphore-controlled concurrent inference |
| Persistence | SQLite (stdlib `sqlite3`) | WAL mode | Run history, trend data, per-sample scores |
| Templating | Jinja2 | 3.x | HTML report generation |
| Visualisation | Chart.js | 4.x (CDN) | Trend line in self-contained HTML reports |
| Alerting | Slack Incoming Webhooks | Block Kit | Coloured status messages with regression details |
| HTTP client | httpx | 0.27+ | Slack webhook POSTs with tenacity retry |
| Retry logic | tenacity | 8.x | LLM parse retries + Slack HTTP retries |
| Progress display | rich | 13.x | Live progress bar during eval runs |
| CI/CD | GitHub Actions | — | Unit test gate + regression check workflow |
| Containerisation | Docker (multi-stage) | — | Reproducible runtime, host Ollama networking |

---

## When It Is

### Trigger matrix

| Trigger | Scope | Scoring signals | Expected duration |
|---|---|---|---|
| `git push` to `main` modifying `prompts/**` | Full 60-sample dataset | All three | ~8 min (GPU) / ~40 min (CPU) |
| `workflow_dispatch` (manual) | Configurable via inputs | Configurable | Variable |
| Pre-push git hook (local dev) | 20 samples (fast path) | Category match only | ~45 seconds |
| `MRDS_FULL_EVAL=1 git push` | Full 60-sample dataset | All three | Same as CI |

### GitHub Actions path filter

The regression workflow only fires when the diff contains files matching `prompts/**`. A Python refactor, test addition, or documentation change does not trigger it. This is intentional — prompt files are the artifact under evaluation.

```yaml
on:
  push:
    branches: [main, master]
    paths:
      - "prompts/**"
      - "src/classifier/**"
      - "src/schemas/**"
```

> **Note:** `src/classifier/**` is included because changes to the classifier function (e.g. modifying the JSON retry nudge) affect output even when the prompt YAML is unchanged. Schema changes are included because they can alter how Ollama responses are parsed and validated.

### Drift detection cadence

Drift is computed on every run using the last 7 completed runs for the same `prompt_name`. It does not require a scheduled cron — each run that enters the system extends the moving window automatically.

For teams that want time-based drift checks (e.g. weekly, independent of deploys), add a `schedule` trigger to `regression_check.yml`:

```yaml
on:
  schedule:
    - cron: "0 9 * * 1"   # Every Monday at 09:00 UTC
```

---

## Getting Started

### Prerequisites

| Dependency | Install | Notes |
|---|---|---|
| Python 3.11+ | [python.org](https://python.org) | Tested on 3.11.9 |
| Ollama | [ollama.com](https://ollama.com) | Must be running on the host machine |
| Docker (optional) | [docs.docker.com](https://docs.docker.com/get-docker/) | Required only for containerised runs |
| Git | any | Required for the pre-push hook |

### Step 1 — Clone and install

```bash
git clone <your-repo-url>
cd model-regression-detection

python -m venv .venv
source .venv/bin/activate        # Mac / Linux
# .venv\Scripts\activate         # Windows PowerShell

pip install -e ".[eval,reporting,dev]"
```

The `eval` extra installs `sentence-transformers` and `numpy`. The `reporting` extra installs `Jinja2` and `httpx`. Omit `eval` if you plan to run with `--no-embeddings` only.

### Step 2 — Pull models

```bash
# Start Ollama (keep this terminal open)
ollama serve

# In a second terminal — pull the classifier model
ollama pull llama3

# The same model is used as the LLM judge by default.
# For a faster alternative with lower quality:
# ollama pull phi3
# ollama pull llama3.2:3b
```

> **Note:** `llama3` (~4.7 GB) gives the best JSON formatting compliance on the structured output task. `phi3` (~2.3 GB) is faster but requires `temperature: 0.0` and occasionally needs 2–3 parse retries. Either is acceptable — set `OLLAMA_MODEL` to match what you pulled.

### Step 3 — Configure environment

```bash
cp .env.example .env
```

Minimum viable `.env`:

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3
OLLAMA_JUDGE_MODEL=llama3
```

Full configuration reference:

```env
# ── Ollama ────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL=http://localhost:11434     # Host Ollama endpoint
OLLAMA_MODEL=llama3                        # Model used for classification
OLLAMA_JUDGE_MODEL=llama3                  # Model used as LLM-as-judge
OLLAMA_TIMEOUT_SECONDS=120                 # Per-request timeout

# ── Eval thresholds ───────────────────────────────────────────────────────
EVAL_WARN_DELTA=0.03                       # Pass rate drop > 3% → WARN
EVAL_CRITICAL_DELTA=0.08                   # Pass rate drop > 8% → CRITICAL
EVAL_MOVING_AVG_WINDOW=7                   # Runs used for drift detection

# ── Alerting ──────────────────────────────────────────────────────────────
SLACK_WEBHOOK_URL=                         # Leave blank to disable Slack
```

### Step 4 — Verify connectivity

```bash
python scripts/smoke_test.py
```

This classifies 5 representative emails (one per category plus one edge case) and prints a rich terminal table. A 5/5 result confirms Ollama is reachable, the model is loaded, and JSON parsing is working. A 3/5 or 4/5 result at this stage is acceptable — edge cases are legitimately harder.

### Step 5 — Run your first eval

```bash
# Fast (20 samples, category match only — ~45 seconds on any hardware)
python scripts/run_eval.py --limit 20 --no-judge --no-embeddings

# Full eval (60 samples, all scoring signals)
python scripts/run_eval.py
```

On first run, the comparator finds no baseline and returns PASS unconditionally. Run it a second time (or modify `prompts/v1/email_classifier.yaml` first) to see the regression diff.

### Running with Docker

The Docker image reaches the host Ollama instance via `host.docker.internal`. This works natively on Mac and Windows. Linux requires an additional step (see below).

```bash
# Build and run (Mac / Windows)
docker compose -f docker/docker-compose.yml up --build

# Override model at runtime
OLLAMA_MODEL=mistral docker compose -f docker/docker-compose.yml up

# Pass Slack webhook
SLACK_WEBHOOK_URL=https://hooks.slack.com/... docker compose -f docker/docker-compose.yml up

# Capped run (10 samples, useful for CI smoke test)
docker compose -f docker/docker-compose.yml run eval \
  --prompt prompts/v1/email_classifier.yaml \
  --limit 10 --no-judge --no-embeddings
```

HTML reports are written to `./reports/` on the host via volume mount. Run history persists in `./data/runs/eval_history.db`.

#### Linux host networking

On Linux, `host.docker.internal` does not resolve automatically. Use one of:

**Option A — Host network mode** (simplest):
```yaml
# docker/docker-compose.yml
services:
  eval:
    network_mode: host
    environment:
      OLLAMA_BASE_URL: http://localhost:11434
```

**Option B — Explicit bridge IP**:
```bash
OLLAMA_BASE_URL=http://172.17.0.1:11434 docker compose -f docker/docker-compose.yml up
```

### Installing the pre-push git hook

```bash
python scripts/install_hooks.py
```

The hook fires only when the push diff includes files under `prompts/`. It runs a fast 20-sample eval with no scoring signals (~45 seconds). Full eval can be forced with `MRDS_FULL_EVAL=1`.

| Env var | Default | Effect |
|---|---|---|
| `MRDS_FULL_EVAL` | `0` | `1` → run full 60-sample eval before push |
| `MRDS_BLOCK_ON_WARN` | `0` | `1` → block the push on WARN, not just CRITICAL |

```bash
# Bypass the hook for a known-safe push
git push --no-verify

# Uninstall
python scripts/install_hooks.py --uninstall
```

---

## Maintenance & Runbooks

### Expanding the golden dataset

The golden dataset lives at `data/golden_dataset/email_classifier_v1.json`. It is the single most important artefact in this system — a weak dataset produces meaningless eval scores.

**Procedure for adding samples:**

1. Identify a failure mode from production logs, user reports, or manual testing.
2. Write a test case that encodes the failure:
   ```json
   {
     "id": "t-hard-006",
     "dataset_version": "1.0.0",
     "email_text": "<the problematic email>",
     "expected_category": "technical",
     "expected_summary": "One sentence describing the core issue.",
     "expected_difficulty": "hard",
     "tags": ["edge_case", "your_tag_here"],
     "notes": "Why this case is hard. What failure it encodes."
   }
   ```
3. Run the integrity tests to verify the dataset is still valid:
   ```bash
   pytest tests/test_dataset.py -v
   ```
4. Run the eval. If the new sample fails immediately, that is expected — it encodes a known regression.

**ID stability contract:** Never change an existing sample's `id` or `email_text` after the sample has appeared in a run recorded in SQLite. The comparator tracks per-sample regression history by `id` — changing it severs the historical record and creates a phantom improvement.

**When to bump `dataset_version`:** Only when samples are removed or `expected_category` labels change. Adding new samples does not require a version bump. If you bump the version, update the field in the JSON header and re-run a full baseline eval to establish the new ground truth.

> **Note:** Aim for ≥15 samples per category and ≥5 samples tagged `edge_case`. The system's ability to catch subtle regressions is proportional to the diversity of the dataset, not its size.

### Tuning statistical significance thresholds

The default thresholds (`WARN: 3%`, `CRITICAL: 8%`) are calibrated for a 60-sample dataset at ~90% baseline pass rate. At this scale, a 3% drop equals ~2 samples flipping — a meaningful signal. At 200+ samples, tighten these thresholds (1.5% / 4%) because the law of large numbers makes small deltas more statistically reliable.

**To adjust thresholds permanently**, update `.env`:
```env
EVAL_WARN_DELTA=0.02
EVAL_CRITICAL_DELTA=0.05
```

**To adjust for a single run** (e.g. testing a risky prompt change in isolation):
```bash
python scripts/run_eval.py --warn-delta 0.01 --critical-delta 0.03
```

**Threshold calibration process:**
1. Run the eval 5× without changing any prompts.
2. Note the natural variance in `category_pass_rate` across runs (due to model non-determinism at `temperature=0`).
3. Set `EVAL_WARN_DELTA` to 2× the observed natural variance. This prevents false alarms from kernel-level non-determinism while catching real regressions.

### Interpreting a Slack regression alert

When a WARN or CRITICAL alert fires in Slack:

```
🔴  CRITICAL — email_classifier v2.0.0
Model: llama3 · Dataset: v1.0.0 · Run: a3f9b12c · 2026-06-19 14:32 UTC

Pass Rate      Regressions    Improvements    Avg Latency
73.3% (▼ -20%)     8               1           1,840 ms

Regressions
• b-med-003 (billing/medium) — was billing, now general
• t-med-003 (technical/medium) — was technical, now general
• a-med-002 (account/medium) — was account, now billing
...and 5 more

[📄 View Full Report]
```

**Step 1 — Check the regression pattern.**  
If regressions cluster on a single category (e.g. all `billing` samples flipping to `general`), the prompt edit likely altered the category boundary definition. Re-read the `system_prompt` diff carefully.

If regressions are spread across all categories, the model is struggling with the output format. Check `avg_parse_retries` in the HTML report — a spike (>0.5) indicates JSON formatting degraded, which often means the system prompt got too long or the model was updated.

**Step 2 — Check difficulty distribution of regressions.**  
All `easy` regressions = the prompt fundamentally broke something core.  
All `hard` regressions = acceptable for an experimental prompt — document and ship with a known limitation note.  
Mixed = investigate each case individually.

**Step 3 — Check latency.**  
Avg latency spike (>2× baseline) with high `parse_retries` indicates the model is struggling structurally. Try switching to a different model tag (`ollama pull llama3:8b-instruct-q8_0`).

**Step 4 — Resolution paths.**

| Situation | Action |
|---|---|
| Intentional prompt change with known tradeoffs | Bump to a new prompt version, document the tradeoff in the YAML `description` field |
| Unintentional regression | Revert the prompt change, investigate the delta, create a targeted hard test case |
| Model update caused the regression | Pin the previous model tag in `.env` (`OLLAMA_MODEL=llama3:8b`) until the new model is evaluated |
| False positive (natural variance) | Run the eval 2 more times. If it stabilises to PASS, lower your threshold confidence or add `temperature: 0.0` to the prompt config |

### Running a manual baseline reset

After a major intentional change (new model, major prompt rewrite, dataset expansion), you may want to declare the current run as the new baseline rather than diff against a stale one.

The simplest approach: the system automatically treats the most recent completed run as the baseline. To "reset" the baseline, simply run the eval twice in succession. The second run diffs against the first, establishing a clean delta from the new normal.

To query the current baseline run directly:
```bash
sqlite3 data/runs/eval_history.db \
  "SELECT run_id, prompt_version, category_pass_rate, started_at
   FROM runs
   WHERE completed_at IS NOT NULL
   ORDER BY started_at DESC
   LIMIT 5;"
```

---

## Project Structure

```
.
├── .github/
│   └── workflows/
│       ├── ci.yml                    # Unit tests — runs on every push
│       └── regression_check.yml      # LLM regression — runs on prompt changes
├── docker/
│   ├── Dockerfile                    # Multi-stage Python 3.11-slim image
│   └── docker-compose.yml            # Host Ollama networking (Mac/Win/Linux)
├── prompts/
│   └── v1/
│       └── email_classifier.yaml     # Versioned prompt (immutable after use)
├── data/
│   ├── golden_dataset/
│   │   └── email_classifier_v1.json  # 60 hand-labelled test cases
│   └── runs/                         # SQLite eval history (gitignored)
├── reports/                          # Generated HTML reports (gitignored)
├── scripts/
│   ├── smoke_test.py                 # 5-sample connectivity check
│   ├── run_eval.py                   # Full pipeline entry point
│   ├── install_hooks.py              # Git hook installer
│   └── git_hooks/
│       └── pre-push                  # Pre-push regression gate
├── src/
│   ├── schemas/
│   │   ├── prompt_config.py          # PromptConfig, ClassificationInput/Output, RunStatus
│   │   ├── golden_dataset.py         # GoldenSample, GoldenDataset, DifficultyLevel
│   │   └── eval_result.py            # SampleScore, RunResult, ComparisonResult
│   ├── classifier/
│   │   └── email_classifier.py       # Async Ollama classifier + JSON retry nudge
│   ├── data/
│   │   └── dataset_loader.py         # Composable filters → ClassificationInput list
│   ├── eval/
│   │   ├── runner.py                 # asyncio runner, Semaphore, rich progress bar
│   │   ├── scoring.py                # LLM judge + BGE embeddings + composite score
│   │   ├── storage.py                # SQLite WAL persistence (runs + sample_scores)
│   │   └── comparator.py             # Regression diff, threshold logic, drift detection
│   └── reporting/
│       ├── html_report.py            # Jinja2 renderer + trend data builder
│       ├── slack_alerts.py           # Block Kit payload builder + httpx transport
│       └── templates/
│           └── report.html.j2        # Self-contained HTML with Chart.js
├── tests/
│   ├── test_schemas.py               # 12 schema validation tests
│   ├── test_dataset.py               # 18 dataset integrity + loader tests
│   ├── test_eval.py                  # 27 scoring, storage, comparator tests
│   └── test_reporting.py             # 14 HTML report + Slack payload tests
├── onboarding.md                     # Detailed setup and architecture reference
├── pyproject.toml                    # PEP 517 build, deps, ruff, mypy, pytest config
└── .env.example                      # Environment variable template
```

---

*Built as a production-grade portfolio project demonstrating LLM evaluation system design, async Python engineering, and CI/CD integration for AI-powered features.*
