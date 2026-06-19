# Model Regression Detection System — Onboarding Guide

A CI/CD-style pipeline that continuously tests an LLM-powered feature against a
golden dataset, scores quality across multiple dimensions, detects regressions,
and alerts the team via Slack.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Prerequisites](#2-prerequisites)
3. [Local Setup (5 minutes)](#3-local-setup)
4. [Running Your First Eval](#4-running-your-first-eval)
5. [Understanding the Output](#5-understanding-the-output)
6. [Running with Docker](#6-running-with-docker)
7. [CI/CD Integration (GitHub Actions)](#7-cicd-integration)
8. [Installing the Git Hook](#8-installing-the-git-hook)
9. [Configuring Slack Alerts](#9-configuring-slack-alerts)
10. [Adding a New Prompt Version](#10-adding-a-new-prompt-version)
11. [Extending the Golden Dataset](#11-extending-the-golden-dataset)
12. [Architecture Reference](#12-architecture-reference)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. System Overview

```
prompts/v1/email_classifier.yaml
        │
        ▼
┌──────────────────┐     async, semaphore-capped
│  EvalRunner      │────────────────────────────►  Ollama (local LLM)
│  (60 samples)    │◄────────────────────────────
└──────┬───────────┘
       │  ClassificationOutput × 60
       ▼
┌──────────────────┐
│  ScoringEngine   │  1. Category exact match (binary)
│                  │  2. LLM-as-judge summary quality (1–5)
│                  │  3. Embedding cosine similarity (0–1)
└──────┬───────────┘
       │  SampleScore × 60
       ▼
┌──────────────────┐
│  SQLiteStorage   │  Persists all run history
└──────┬───────────┘
       │
       ▼
┌──────────────────┐
│  RunComparator   │  Diffs against previous run
│                  │  7-run moving average drift detection
│                  │  PASS / WARN / CRITICAL status
└──────┬───────────┘
       ├──► HTMLReportGenerator  →  reports/*.html
       └──► SlackAlerter         →  Slack webhook
```

**Exit codes** (used by CI):

| Code | Status   | Meaning                                      |
|------|----------|----------------------------------------------|
| 0    | PASS     | No significant regression                    |
| 1    | WARN     | Pass rate dropped 3–8% from baseline         |
| 2    | CRITICAL | Pass rate dropped >8% OR drift detected      |

---

## 2. Prerequisites

| Tool           | Version  | Install                                         |
|----------------|----------|-------------------------------------------------|
| Python         | 3.11+    | https://python.org                              |
| Ollama         | latest   | https://ollama.com                              |
| Git            | any      | https://git-scm.com                             |
| Docker         | optional | https://docs.docker.com/get-docker/             |

---

## 3. Local Setup

### Step 1 — Clone and install

```bash
git clone <your-repo-url>
cd model-regression-detection

# Create a virtual environment (strongly recommended)
python -m venv .venv
source .venv/bin/activate        # Mac/Linux
# .venv\Scripts\activate         # Windows PowerShell

# Install all dependencies (including eval extras)
pip install -e ".[eval,reporting,dev]"
```

### Step 2 — Configure environment

```bash
cp .env.example .env
```

Edit `.env`:

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3          # or: mistral, phi3, llama3.2
OLLAMA_JUDGE_MODEL=llama3    # can be the same model

# Optional — leave blank to disable Slack
SLACK_WEBHOOK_URL=https://hooks.slack.com/services/YOUR/WEBHOOK/URL
```

### Step 3 — Start Ollama and pull the model

```bash
# Terminal 1: start the Ollama server
ollama serve

# Terminal 2: pull the model (one-time download)
ollama pull llama3
# Alternative smaller/faster models:
# ollama pull mistral        (~4 GB)
# ollama pull phi3           (~2 GB, fast but less capable)
# ollama pull llama3.2:3b   (~2 GB, good balance)
```

### Step 4 — Verify the setup

```bash
python scripts/smoke_test.py
```

Expected output (5 sample emails, rich table):

```
┌─────────────────────────────────────────────────────────────────────┐
│           Smoke Test — email_classifier v1.0.0                      │
├──────────┬──────────┬───────┬──────────────┬─────────┬─────────────┤
│ Expected │ Got      │ Match │ Latency (ms) │ Retries │ Summary     │
│ billing  │ billing  │  ✓   │ 1234         │ 0       │ ...         │
│ ...      │ ...      │  ... │ ...          │ ...     │ ...         │
└──────────┴──────────┴───────┴──────────────┴─────────┴─────────────┘
Result: 5/5 correct  (PASS)
```

---

## 4. Running Your First Eval

### Quick run (no scoring signals, fast)

```bash
python scripts/run_eval.py --limit 10 --no-judge --no-embeddings
```

This classifies 10 samples using Ollama but skips the LLM judge and embedding
steps — good for a 60-second sanity check.

### Full eval (all scoring signals)

```bash
python scripts/run_eval.py
```

On first run there is no baseline, so the comparator returns PASS with no delta.
Run it a second time after making a prompt change to see the regression diff.

### Key flags

```
--prompt PATH       Path to prompt YAML (default: prompts/v1/email_classifier.yaml)
--limit N           Only run N samples (useful for quick iteration)
--concurrency N     Parallel Ollama requests (default: 1; raise to 2-3 for faster hardware)
--no-judge          Skip LLM-as-judge scoring
--no-embeddings     Skip embedding similarity scoring
--warn-delta F      Override warn threshold (default: 0.03)
--critical-delta F  Override critical threshold (default: 0.08)
```

### Full eval with embeddings — first-run note

The first `run_eval.py` call with embeddings enabled will download
`all-MiniLM-L6-v2` (~80 MB) via sentence-transformers. Subsequent runs use
the cached model.

---

## 5. Understanding the Output

### Terminal scorecard

```
╭─────────── Eval Run — email_classifier v1.0.0 ────────────╮
│  PASS  pass_rate=93.3% (delta=+3.3%)  regressions=0  ...  │
╰────────────────────────────────────────────────────────────╯

Metric                Value
Pass Rate             93.3%
Pass rate delta       +3.3%
Avg LLM judge         4.12/5
Avg embedding sim     0.887
Avg latency (ms)      1423
7-run moving avg      91.2%
Drift detected        NO
```

### HTML report

Opens automatically at `reports/XXXXXXXX_v1.0.0_YYYYMMDD_HHMM.html`.

Sections:
- **Status banner** — PASS / WARN / CRITICAL with colour coding
- **Drift banner** — shown if 7-run moving average diverges from current
- **Scorecard** — all metrics as cards
- **Trend chart** — Chart.js line graph of pass rate history
- **Regressions** — table of samples that flipped from pass → fail
- **Improvements** — table of samples that flipped from fail → pass
- **Sample breakdown** — full per-sample table with all scores

### SQLite history

All run data is persisted at `data/runs/eval_history.db`. Query it directly:

```bash
sqlite3 data/runs/eval_history.db \
  "SELECT run_id, prompt_version, category_pass_rate, status FROM runs ORDER BY started_at DESC LIMIT 10;"
```

---

## 6. Running with Docker

Docker is useful for CI runners or when you want a reproducible environment.
Ollama must be running on the **host machine** — the container reaches it via
`host.docker.internal`.

```bash
# Build and run
docker compose -f docker/docker-compose.yml up --build

# Override model
OLLAMA_MODEL=mistral docker compose -f docker/docker-compose.yml up

# Run with a quick sample limit
docker compose -f docker/docker-compose.yml run eval \
  --prompt prompts/v1/email_classifier.yaml --limit 10 --no-judge
```

Reports are written to `./reports/` on the host (volume-mounted).

### Linux users

On Linux, `host.docker.internal` is not automatically available. Either:

**Option A** — use host networking (simplest):
```yaml
# docker-compose.yml
services:
  eval:
    network_mode: host
    environment:
      OLLAMA_BASE_URL: http://localhost:11434
```

**Option B** — add the host IP explicitly:
```bash
OLLAMA_BASE_URL=http://172.17.0.1:11434 docker compose up
```

---

## 7. CI/CD Integration (GitHub Actions)

### Workflows

| Workflow | File | Trigger |
|----------|------|---------|
| Unit Tests | `.github/workflows/ci.yml` | Every push and PR |
| Regression Check | `.github/workflows/regression_check.yml` | Push to main when `prompts/**` changes |

### Setting up the regression workflow

**Option A: GitHub-hosted runner (no GPU)**

The workflow installs Ollama automatically. Inference runs on CPU — expect
~30–60 seconds per sample. With `--limit 20` the full check takes ~10 minutes.

**Option B: Self-hosted runner (recommended for teams)**

1. Install a self-hosted runner on a machine with a GPU:
   ```
   Settings → Actions → Runners → New self-hosted runner
   ```

2. Install Ollama on the runner machine:
   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ollama pull llama3
   ```

3. Change `runs-on` in the workflow:
   ```yaml
   runs-on: self-hosted
   ```

### Required secrets

```
SLACK_WEBHOOK_URL   (optional) Slack incoming webhook URL
```

Add via: `Settings → Secrets and variables → Actions → New repository secret`

### Manual trigger

The workflow supports `workflow_dispatch` — trigger it from the GitHub UI under
`Actions → Model Regression Check → Run workflow`.

---

## 8. Installing the Git Hook

The pre-push hook automatically runs a fast eval (20 samples, no judge/embeddings)
before any push that touches `prompts/`.

```bash
python scripts/install_hooks.py
```

**Behaviour:**

| Exit | Action |
|------|--------|
| PASS | Push proceeds silently |
| WARN | Push proceeds with a warning printed |
| CRITICAL | Push is **blocked** |

**Environment overrides:**

```bash
# Run full eval before push (60 samples, all scoring)
MRDS_FULL_EVAL=1 git push

# Block the push even on WARN status
MRDS_BLOCK_ON_WARN=1 git push

# Bypass the hook entirely (use sparingly)
git push --no-verify
```

**Uninstall:**
```bash
python scripts/install_hooks.py --uninstall
```

---

## 9. Configuring Slack Alerts

1. Create an incoming webhook in Slack:
   ```
   https://api.slack.com/messaging/webhooks
   ```

2. Add the URL to `.env`:
   ```env
   SLACK_WEBHOOK_URL=https://hooks.slack.com/services/T.../B.../...
   ```

3. The next eval run will post a Block Kit message with:
   - Status emoji and colour sidebar (green/yellow/red)
   - Pass rate, delta, regression count
   - Top 5 regression details
   - Button linking to the HTML report

Alerts are non-fatal — if Slack is unreachable the pipeline continues and
logs a warning. Set `SLACK_WEBHOOK_URL=` (empty) to disable.

---

## 10. Adding a New Prompt Version

**Never edit a YAML that has already been used in an eval run.** Create a new version instead.

```bash
# Copy the previous version
cp prompts/v1/email_classifier.yaml prompts/v2/email_classifier.yaml
```

Edit `prompts/v2/email_classifier.yaml`:

```yaml
version: "2.0.0"         # bump this
description: "Added few-shot examples to reduce hallucination on edge cases"
# ... change system_prompt or user_template ...
```

Run the eval against the new version:

```bash
python scripts/run_eval.py --prompt prompts/v2/email_classifier.yaml
```

The comparator will automatically diff v2 against the most recent v2 run
(or fall back to v1 if no v2 baseline exists yet).

### Prompt engineering tips for local models

| Problem | Fix |
|---------|-----|
| Model wraps JSON in markdown fences | Already handled by `_parse_response` — but add `"Do not use markdown"` to system prompt |
| Category hallucination (returns "unknown") | Add `"If uncertain, choose the most likely category; never return anything not in the list."` |
| Summary >30 words | Add `"Maximum 20 words."` with a concrete example |
| Slow inference | Switch to `phi3` or `llama3.2:3b`; raise `--concurrency` to 2 |
| Non-determinism across runs | `temperature: 0.0` is already set; some GPU kernels are still non-deterministic — document the variance |

---

## 11. Extending the Golden Dataset

1. Add samples to `data/golden_dataset/email_classifier_v1.json`
2. Use a **new unique ID** (format: `{category_initial}-{difficulty_initial}-{NNN}`)
3. Bump the `dataset_version` field in the JSON header:
   ```json
   { "version": "1.1.0", ... }
   ```
4. Run the dataset integrity tests:
   ```bash
   pytest tests/test_dataset.py -v
   ```

**ID stability rule:** Never change an existing sample's `id` or `email_text`.
The comparator tracks per-sample regression history by ID — changing either
breaks the historical record.

**When to add hard cases:**

Add samples tagged `edge_case` when:
- You find a real email that the model gets wrong in production
- You're adding a new language or writing style
- You want to track a specific failure mode (sarcasm, typos, etc.)

---

## 12. Architecture Reference

### File structure

```
model-regression-detection/
├── .github/workflows/
│   ├── ci.yml                      Unit test gate
│   └── regression_check.yml        LLM regression workflow
├── docker/
│   ├── Dockerfile                  Multi-stage Python image
│   └── docker-compose.yml          Compose with host Ollama networking
├── prompts/
│   └── v1/email_classifier.yaml    Versioned prompt (immutable after use)
├── data/
│   ├── golden_dataset/             60 labelled test cases (JSON)
│   └── runs/                       SQLite eval history (gitignored)
├── reports/                        Generated HTML reports (gitignored)
├── scripts/
│   ├── smoke_test.py               Quick 5-sample connectivity check
│   ├── run_eval.py                 Full pipeline entry point
│   ├── install_hooks.py            Git hook installer
│   └── git_hooks/pre-push          Pre-push shell script
├── src/
│   ├── schemas/                    All Pydantic contracts
│   │   ├── prompt_config.py        PromptConfig, ClassificationInput/Output
│   │   ├── golden_dataset.py       GoldenSample, GoldenDataset
│   │   └── eval_result.py          SampleScore, RunResult, ComparisonResult
│   ├── classifier/
│   │   └── email_classifier.py     Async Ollama classifier + retry logic
│   ├── data/
│   │   └── dataset_loader.py       Loads + filters golden dataset
│   ├── eval/
│   │   ├── runner.py               Async runner (semaphore + rich progress)
│   │   ├── scoring.py              LLM judge + embedding similarity
│   │   ├── storage.py              SQLite persistence (WAL mode)
│   │   └── comparator.py           Regression diff + drift detection
│   └── reporting/
│       ├── html_report.py          Jinja2 HTML report generator
│       ├── slack_alerts.py         Block Kit Slack alerting
│       └── templates/report.html.j2
└── tests/                          71 unit tests, no Ollama required
```

### Key design decisions

**`StrEnum` for categories** — `EmailCategory.BILLING == "billing"` is `True` at runtime, so no `.value` needed in comparisons or JSON serialisation.

**Async with `asyncio.Semaphore`** — local Ollama serves one request at a time. The semaphore prevents request queuing that would inflate latency measurements. Default `concurrency=1` is correct for single-GPU setups.

**LLM-as-judge runs concurrently with embeddings** — both scoring signals are launched as `asyncio.create_task()` and awaited together. The embedding model runs in a `ThreadPoolExecutor` because sentence-transformers is synchronous CPU-bound code.

**SQLite WAL mode** — allows the HTML report generator to read the DB while the runner is still writing sample scores. Prevents `database is locked` errors.

**Non-fatal Slack alerting** — `SlackAlerter.send()` catches all exceptions and returns `bool`. A Slack outage must never fail the eval pipeline.

**Exit codes 0/1/2** — follows Unix convention and is directly consumable by GitHub Actions, shell scripts, and the git hook without parsing output.

---

## 13. Troubleshooting

### `ConnectionRefusedError` when running eval

Ollama is not running. In a separate terminal:
```bash
ollama serve
```

### `model not found` error

The model hasn't been pulled yet:
```bash
ollama pull llama3
```

### All samples return "ERROR" status

The classifier is timing out. Solutions:
- Start with `--limit 5` to confirm connectivity
- Increase timeout: set `OLLAMA_TIMEOUT_SECONDS=300` in `.env`
- Switch to a smaller model: `phi3` or `llama3.2:3b`

### LLM judge always returns `None`

The judge model is returning prose without a 1–5 digit. Solutions:
- The system prompt already handles this — try `llama3` instead of smaller models
- Disable the judge for now: `--no-judge`

### `sentence-transformers` not installed

```bash
pip install sentence-transformers
```
Or use `--no-embeddings` to skip this scoring signal.

### Docker: `host.docker.internal` not resolving (Linux)

Add `network_mode: host` to the eval service in `docker-compose.yml` and set
`OLLAMA_BASE_URL=http://localhost:11434`.

### HTML report opens but the chart is missing

The machine was offline when the report was opened — Chart.js failed to load
from CDN. Open the report with an internet connection, or host Chart.js locally
by downloading `chart.umd.min.js` and updating the `<script>` src in the template.
