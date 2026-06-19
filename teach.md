# MRDS — Plain English Study Guide

> This file exists to help you *understand* the codebase deeply, not just run it.
> Read it top-to-bottom once, then keep it open as a reference while you explore the code.

---

## 1. The Big Picture

### What does this system actually do?

Imagine you run a **school exam marking service**.

- You hire a **marker** (the AI model) to grade student papers.
- Before you trust the marker with real exams, you give them a **practice test** — a stack of papers that *you already know the correct answers to*. This is your **golden dataset**.
- After the marker grades all 60 practice papers, you tally up their score: "They got 57 out of 60 right — that's 95%."
- Next week you update the instructions you gave the marker (the **prompt**). You run the same practice test again. They now get 53 out of 60 — 88%. That's a **regression**. Something got worse.
- You raise a flag, send an alert to your team on Slack, and generate a report showing exactly which 4 papers they got wrong now that they used to get right.

That's the whole system. It's an **automated quality-control pipeline for an AI model**.

The "student papers" are customer support emails. The "correct answers" are categories: `billing`, `technical`, `account`, or `general`. The "marker" is `llama3.2:1b` running locally through Ollama.

---

## 2. File-by-File Breakdown

### Prompts — *The Instructions You Give the Marker*

---

#### `prompts/v1/email_classifier.yaml`

**What it is:** The first set of written instructions for the AI model.

**Its job:** When the code runs, this file is read into memory and tells the model: "You are a customer support triage assistant. Read the email. Return only a JSON object with a category and a one-sentence summary."

**The analogy:** This is like the **instruction sheet** you hand to a new employee on their first day. "Here's how we want you to categorise emails. Here are the four buckets. Always write your answer like this."

---

#### `prompts/v2/email_classifier.yaml`

**What it is:** Version 1.0.1 of the same instructions — a hardened revision.

**Its job:** Same as v1, but with extra rules added to stop the model from misbehaving (for example, it was writing `"technical|general"` instead of picking one). This version adds explicit "NEVER use | between categories", a worked example, and a pre-flight checklist.

**The analogy:** The **updated instruction sheet** you wrote after the employee made mistakes on their first week. You added a "common mistakes" section at the bottom.

---

### `data/` — *The Practice Test Papers*

---

#### `data/golden_dataset/email_classifier_v1.json`

**What it is:** 60 real-ish customer support emails with the correct answers already written in.

**Its job:** This is the exam the model gets graded on every single time you run an evaluation. Each email has an ID, the email text, the correct category (`billing`, etc.), a human-written summary of the issue, a difficulty level (easy/medium/hard), and tags like `typos`, `sarcasm`, or `multilingual`.

**The analogy:** The **answer key** for the practice exam. It never changes (unless you deliberately add new questions). Every run of the system is graded against this same answer key.

---

#### `data/runs/eval_history.db`

**What it is:** A SQLite database file — basically a spreadsheet stored on disk.

**Its job:** Every time the system finishes grading, it writes the results here. How many did the model get right this run? What was the latency? What did it predict for each email? This history is what powers regression detection — you need yesterday's score to know if today's score is worse.

**The analogy:** The **gradebook** in a teacher's filing cabinet. Every exam the marker has ever graded is recorded here, so you can compare results over time.

---

### `src/schemas/` — *The Contract Documents*

These files define the **shape** of all data in the system. Think of them as official forms — everyone must fill them out the same way, or the system rejects them.

---

#### `src/schemas/prompt_config.py`

**What it is:** Defines what a valid prompt YAML must look like, and what the classifier's inputs and outputs must look like.

**Its job:** When you load a prompt YAML, this file checks it: Does it have a version number in the right format? Does the template contain `{{ email_text }}`? It also defines `EmailCategory` (the four allowed categories) and `RunStatus` (pass / warn / critical / error).

**The analogy:** The **official form template**. If you submit a form without a date, or with an invalid field, it gets rejected at the front desk before it reaches anyone.

---

#### `src/schemas/golden_dataset.py`

**What it is:** Defines what a valid golden dataset JSON must look like.

**Its job:** Validates that every sample in the dataset has a stable ID, a real email, a valid category, a summary under a sentence, and a known difficulty level. Also provides filter methods: "give me only the hard samples" or "give me only billing emails."

**The analogy:** The **exam paper template**. Every question must have a question number, a question text, and a correct answer. If a question is missing its answer, it gets flagged before the exam is handed out.

---

#### `src/schemas/eval_result.py`

**What it is:** Defines the shape of all results — per-sample scores, per-run aggregates, and regression comparisons.

**Its job:** After the model answers each email, its answer gets wrapped in a `SampleScore` (was it right? how fast? what did the AI judge think?). All 60 of those get rolled up into a `RunResult` (overall pass rate, average latency, etc.). When you compare two runs, the difference is a `ComparisonResult` (what regressed, what improved, is the trend drifting?).

**The analogy:** The **marking rubric**. For each paper: "Category correct? (yes/no). Summary quality? (1-5). How long did it take?" Then a summary sheet for the whole exam batch.

---

### `src/classifier/` — *The Marker*

---

#### `src/classifier/email_classifier.py`

**What it is:** The code that actually talks to the AI model.

**Its job:** Takes one email, builds the right message (system prompt + user prompt with the email inserted), sends it to Ollama, waits for a response, and extracts the JSON answer. If the model replies with garbage (markdown fences, plain text, pipe-separated categories), it tries up to 3 times — each time sending a "nudge" message saying "that wasn't valid JSON, please try again in this exact format."

**The analogy:** The **examiner** who hands each paper to the marker, reads their answer back, and — if the marker wrote something illegible — politely says "sorry, can you write that more clearly?" up to three times before giving up.

Key trick to understand: the **nudge pattern**. Instead of sending the same question again (the model would just repeat the same mistake), the code appends a *new message* to the conversation: "Your last answer wasn't valid JSON. Here's what I need instead." This gives the model its own bad answer as context, which helps it self-correct.

---

### `src/data/` — *The Exam Coordinator*

---

#### `src/data/dataset_loader.py`

**What it is:** Loads the golden dataset and converts it into a format the classifier can use.

**Its job:** Reads the JSON file, validates it, and converts each sample into a `ClassificationInput` object (just the email text, with the correct answer hidden in a `metadata` bag — so the classifier can't "cheat" by seeing the expected answer). Also handles filters like `--limit 10` for quick smoke tests.

**The analogy:** The **exam coordinator** who hands out the papers. They hold the answer key separately, only give students the question sheet, and can hand out a subset of papers ("just the hard ones today").

---

### `src/eval/` — *The Marking Engine*

---

#### `src/eval/runner.py`

**What it is:** The orchestrator that runs the whole evaluation loop.

**Its job:** Loads the dataset, creates 60 async tasks (one per email), runs them through the classifier concurrently (but throttled to avoid overwhelming Ollama), collects the scores, saves everything to the database, and returns a `RunResult`. Shows a live progress bar while it works.

**The analogy:** The **marking department manager**. They distribute all 60 papers to the marker (the classifier), wait for them all to come back, collect the results, and hand the pile to the scoring team. They also keep a live scoreboard on the wall while marking is in progress.

---

#### `src/eval/scoring.py`

**What it is:** The multi-dimensional quality checker that scores each answer.

**Its job:** For each email, it runs up to three checks in parallel:
1. **Category match** — did the model pick the right bucket? (simple yes/no)
2. **LLM judge** — asks a *second* AI model to rate the quality of the summary on a 1–5 scale
3. **Embedding similarity** — converts both the model's summary and the human reference summary into math vectors, then measures how similar they are (0.0 = completely different, 1.0 = identical meaning)

These three signals get combined into a single `composite_summary_score` per sample.

**The analogy:** A **panel of judges** at a competition. Judge 1 says "right or wrong?" Judge 2 reads both summaries and gives a 1–5 quality rating. Judge 3 uses a semantic similarity meter to check if they mean the same thing even if worded differently. The final score averages their verdicts.

---

#### `src/eval/storage.py`

**What it is:** The filing system — reads and writes to the SQLite database.

**Its job:** Saves every run's results to `data/runs/eval_history.db` (two tables: one row per run, one row per sample). Also reads back previous runs so the comparator can do its job. The database runs in WAL mode so the dashboard can read from it while an eval is still writing.

**The analogy:** The **school's records office**. Every exam result ever recorded is filed here by date. When you need last week's results for comparison, you come here. The office never refuses a visitor because someone else is currently filing new papers (that's WAL mode).

---

#### `src/eval/comparator.py`

**What it is:** The regression detector — the heart of the whole system.

**Its job:** Takes the current run's results and the previous run's results, lines them up sample-by-sample, and spots anything that got worse (a *regression*) or better (an *improvement*). A regression is when a sample that was correctly categorised before is now wrong, OR when the summary quality score dropped by more than 15%. It also checks for *drift* — even if the latest run is only slightly worse than the previous one, if the 7-run moving average is trending down, it raises a warning.

**The analogy:** The **quality control auditor**. They sit down with two exam batches side by side — last week's and this week's — and circle every paper where the marker got it right before but wrong now. They also look at the long-term trend: "Even though this week's drop is small, we've been declining slowly for 7 weeks. That's a drift problem."

---

### `src/reporting/` — *The Report Writers*

---

#### `src/reporting/html_report.py`

**What it is:** Generates a standalone HTML file with charts and tables for each run.

**Its job:** After the eval finishes, this reads the results and renders a beautiful dark-themed HTML page with: a status banner (PASS/WARN/CRITICAL), a trend chart of pass rates over the last 7 runs, a full table of every sample and its scores, and highlighted regressions. The file is saved to the `reports/` folder.

**The analogy:** The **graphic designer** who turns the raw exam scores into a polished PDF report that management can read without needing to understand spreadsheets.

---

#### `src/reporting/slack_alerts.py`

**What it is:** Sends a Slack message when the eval finishes.

**Its job:** Builds a Slack Block Kit message (a structured, formatted notification) with the key stats: status, pass rate, how many regressions, and a link to the HTML report. Sends it to a webhook URL. If Slack is down or the webhook isn't configured, it fails silently so it never crashes the pipeline.

**The analogy:** The **secretary** who sends a summary email to the team after results are in. If the email server is down, they shrug and move on — it's not their job to block the whole marking process.

---

### `scripts/` — *The Entry Points*

---

#### `scripts/run_eval.py`

**What it is:** The main script you run to kick off a full evaluation.

**Its job:** Parses command-line arguments, calls the runner, then the comparator, then the HTML reporter, then the Slack alerter, then prints a rich scorecard table to the terminal, then exits with code 0 (pass), 1 (warn), or 2 (critical) — so CI systems can detect failures automatically.

**The analogy:** The **big red "START" button** on the whole machine. Press it and everything runs in sequence.

---

#### `scripts/smoke_test.py`

**What it is:** A quick 5-email sanity check.

**Its job:** Sends just 5 representative emails to the model and prints a table showing whether each was classified correctly. Runs in under a minute. Use this to confirm Ollama is working before running the full 60-sample eval.

**The analogy:** The **fire drill** — a quick rehearsal to make sure the basic plumbing works, before you rely on it for the real thing.

---

#### `scripts/install_hooks.py`

**What it is:** Installs a git pre-push hook that runs the eval automatically.

**Its job:** Copies a shell script into `.git/hooks/pre-push` so that every time you try to `git push` a change to the `prompts/` folder, the system automatically runs a fast 20-sample eval first. If quality drops critically, the push is blocked.

**The analogy:** The **security checkpoint at the exit door**. Before anything leaves the building, it gets inspected. If it fails inspection, it goes back for rework.

---

#### `dashboard.py`

**What it is:** A live browser-based dashboard for watching the system in real time.

**Its job:** Reads from the SQLite database and shows all your run history in a web UI with charts, tables, and filters. Auto-refreshes every 10 seconds so you can watch an eval update live while it's running.

**The analogy:** The **scoreboard on the wall of the exam centre** — updating in real time as papers come in, showing trends, status colours, and breakdowns by category.

---

## 3. How It All Connects — The Story of One `python scripts/run_eval.py`

Here's exactly what happens, step by step, when you hit Enter on that command:

---

**Step 1 — Load the instructions**

`run_eval.py` reads `prompts/v1/email_classifier.yaml`. The `PromptConfig.from_yaml()` method in `src/schemas/prompt_config.py` loads it and validates it. If the version isn't in `X.Y.Z` format, or the template is missing `{{ email_text }}`, it crashes here with a clear error. Otherwise, you have a `PromptConfig` object in memory.

---

**Step 2 — Set up the team**

`EvalRunner` is created. It quietly assembles its team:
- An `EmailClassifier` (the marker) — configured with your prompt
- A `ScoringEngine` (the judges) — loads the `all-MiniLM-L6-v2` embedding model into memory (~80 MB, takes a few seconds on first run)
- A `SQLiteStorage` (the records office) — opens or creates `data/runs/eval_history.db`
- An `asyncio.Semaphore` set to `concurrency=1` (one paper at a time to avoid overwhelming Ollama)

---

**Step 3 — Load the exam papers**

`DatasetLoader.from_json()` reads `data/golden_dataset/email_classifier_v1.json`. It validates every sample (IDs must be unique, summaries must be one sentence, categories must be valid). Then it converts all 60 samples into `ClassificationInput` objects — the email text goes in, the correct answer is hidden in the `metadata` bag.

---

**Step 4 — The marking begins**

The runner fires off 60 async tasks. They queue up behind the semaphore. One at a time, each task does this:

a. The `EmailClassifier` builds a message: system prompt + "Customer email: [the email text]. Respond with JSON only."

b. It sends the message to Ollama (`llama3.2:1b`) and waits.

c. The response comes back. The code tries to parse it as JSON. If the model wrapped it in markdown fences, those are stripped. If the model returned garbage, a nudge message is sent and it tries again (up to 3 times).

d. The parsed category and summary are handed to the `ScoringEngine`.

e. The scoring engine runs two async tasks in parallel:
   - Asks a second Ollama call (the LLM judge) to rate the summary quality 1–5
   - Converts both the predicted summary and the human reference summary to math vectors and computes cosine similarity

f. All results are packed into a `SampleScore` object.

The rich progress bar in the terminal advances by 1 for each completed sample.

---

**Step 5 — Tally the scores**

Once all 60 samples are done, the runner bundles everything into a `RunResult`. The `@computed_field` properties auto-calculate the pass rate (57/60 = 95%), average judge score, average embedding similarity, and average latency. The result is saved to SQLite.

---

**Step 6 — Compare against last time**

The `RunComparator` loads the previous run from SQLite. It walks through all 60 sample IDs and compares:
- Did sample `b-easy-001` go from correct → incorrect? That's a **regression**.
- Did sample `t-hard-003` go from incorrect → correct? That's an **improvement**.
- Did the pass rate drop by more than 3%? → **WARN**. More than 8%? → **CRITICAL**.
- Is the 7-run moving average trending down even if today's drop is small? → **drift warning**.

All of this is packaged into a `ComparisonResult`.

---

**Step 7 — Generate the HTML report**

`HTMLReportGenerator` loads up to 6 previous runs from SQLite to build the trend chart data. It renders the Jinja2 template (`src/reporting/templates/report.html.j2`) with all the data injected, and saves a standalone HTML file to `reports/`.

---

**Step 8 — Send the Slack alert**

`SlackAlerter` checks if `SLACK_WEBHOOK_URL` is set in `.env`. If yes, it builds a Block Kit JSON payload with the status, pass rate, regression count, and top 5 regressions listed by name. It POSTs to the webhook with up to 3 retries on failure. If Slack isn't configured, it silently skips.

---

**Step 9 — Print the scorecard and exit**

A rich table is printed to the terminal: overall metrics, then a regressions table (red), then an improvements table (green). Finally, the script calls `sys.exit(0)` for PASS, `sys.exit(1)` for WARN, or `sys.exit(2)` for CRITICAL. GitHub Actions reads this exit code and marks the CI job as passed or failed accordingly.

---

## Quick Reference Cheat Sheet

| File | One-word role | Talks to |
|---|---|---|
| `prompts/v*/email_classifier.yaml` | Instructions | Loaded by `PromptConfig` |
| `data/golden_dataset/email_classifier_v1.json` | Answer key | Loaded by `DatasetLoader` |
| `data/runs/eval_history.db` | Gradebook | Read/written by `SQLiteStorage` |
| `src/schemas/prompt_config.py` | Form checker | Used by everything |
| `src/schemas/golden_dataset.py` | Exam validator | Used by `DatasetLoader` |
| `src/schemas/eval_result.py` | Score sheets | Used by `Runner`, `Comparator`, `Storage` |
| `src/classifier/email_classifier.py` | The marker | Calls Ollama |
| `src/data/dataset_loader.py` | Exam coordinator | Reads golden dataset |
| `src/eval/runner.py` | Department manager | Coordinates everyone |
| `src/eval/scoring.py` | Panel of judges | Calls Ollama + embeddings |
| `src/eval/storage.py` | Records office | Reads/writes SQLite |
| `src/eval/comparator.py` | Quality auditor | Reads SQLite history |
| `src/reporting/html_report.py` | Graphic designer | Writes HTML to `reports/` |
| `src/reporting/slack_alerts.py` | Secretary | POSTs to Slack webhook |
| `scripts/run_eval.py` | The START button | Calls everything above |
| `scripts/smoke_test.py` | Fire drill | Calls classifier directly |
| `dashboard.py` | Live scoreboard | Reads SQLite |

---

*You've got this. The code is more readable than it first looks — every class does one thing, every file has a docstring explaining the why. Start with `scripts/run_eval.py` and follow the function calls.*
