"""
SQLite persistence layer for eval run history.

Schema (two tables):
  runs         — one row per eval run (aggregates + metadata)
  sample_scores — one row per (run_id, sample_id)

Design notes:
- Using stdlib sqlite3 directly to keep the dependency footprint minimal.
  SQLAlchemy is overkill for a write-once, read-for-comparison workload.
- All RunResult and SampleScore objects are stored as JSON blobs alongside
  the indexed columns that the comparator queries. This keeps the schema
  stable while allowing arbitrary fields to evolve.
- WAL mode is enabled so concurrent reads don't block the eval writer.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path

from src.schemas.eval_result import RunResult, SampleScore

logger = logging.getLogger(__name__)

_DDL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id              TEXT PRIMARY KEY,
    prompt_name         TEXT NOT NULL,
    prompt_version      TEXT NOT NULL,
    model               TEXT NOT NULL,
    dataset_version     TEXT NOT NULL,
    started_at          TEXT NOT NULL,
    completed_at        TEXT,
    total_samples       INTEGER NOT NULL DEFAULT 0,
    error_samples       INTEGER NOT NULL DEFAULT 0,
    category_pass_rate  REAL,
    avg_llm_judge_score REAL,
    avg_embedding_sim   REAL,
    avg_latency_ms      REAL,
    status              TEXT NOT NULL DEFAULT 'pass',
    payload             TEXT NOT NULL   -- full RunResult JSON (without sample_scores)
);

CREATE TABLE IF NOT EXISTS sample_scores (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT NOT NULL REFERENCES runs(run_id),
    sample_id           TEXT NOT NULL,
    expected_category   TEXT NOT NULL,
    predicted_category  TEXT NOT NULL,
    category_match      INTEGER NOT NULL,
    llm_judge_score     REAL,
    embedding_similarity REAL,
    composite_score     REAL,
    latency_ms          REAL NOT NULL,
    parse_retries       INTEGER NOT NULL DEFAULT 0,
    error               TEXT,
    payload             TEXT NOT NULL,  -- full SampleScore JSON
    UNIQUE(run_id, sample_id)
);

CREATE INDEX IF NOT EXISTS idx_runs_prompt_version ON runs(prompt_version);
CREATE INDEX IF NOT EXISTS idx_runs_started_at     ON runs(started_at);
CREATE INDEX IF NOT EXISTS idx_samples_run_id      ON sample_scores(run_id);
"""


class SQLiteStorage:
    """
    Handles all read/write operations to the SQLite eval database.

    One database file lives at `{data_dir}/runs/eval_history.db`.
    """

    def __init__(self, data_dir: str | Path = "data") -> None:
        db_path = Path(data_dir) / "runs" / "eval_history.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_DDL)
        self._conn.commit()

        logger.info("SQLiteStorage ready | db=%s", db_path)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def save_run(self, result: RunResult) -> None:
        """Persist a completed RunResult (header + all sample scores)."""
        # Strip sample_scores from the top-level payload to avoid duplication
        payload = result.model_dump(exclude={"sample_scores"}, mode="json")

        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO runs
                    (run_id, prompt_name, prompt_version, model, dataset_version,
                     started_at, completed_at, total_samples, error_samples,
                     category_pass_rate, avg_llm_judge_score, avg_embedding_sim,
                     avg_latency_ms, status, payload)
                VALUES
                    (:run_id, :prompt_name, :prompt_version, :model, :dataset_version,
                     :started_at, :completed_at, :total_samples, :error_samples,
                     :pass_rate, :judge, :embed, :latency, :status, :payload)
                """,
                {
                    "run_id": result.run_id,
                    "prompt_name": result.prompt_name,
                    "prompt_version": result.prompt_version,
                    "model": result.model,
                    "dataset_version": result.dataset_version,
                    "started_at": result.started_at.isoformat(),
                    "completed_at": (
                        result.completed_at.isoformat()
                        if result.completed_at
                        else None
                    ),
                    "total_samples": result.total_samples,
                    "error_samples": result.error_samples,
                    "pass_rate": result.category_pass_rate,
                    "judge": result.avg_llm_judge_score,
                    "embed": result.avg_embedding_similarity,
                    "latency": result.avg_latency_ms,
                    "status": result.status.value,
                    "payload": json.dumps(payload),
                },
            )

            self._conn.executemany(
                """
                INSERT OR REPLACE INTO sample_scores
                    (run_id, sample_id, expected_category, predicted_category,
                     category_match, llm_judge_score, embedding_similarity,
                     composite_score, latency_ms, parse_retries, error, payload)
                VALUES
                    (:run_id, :sample_id, :expected, :predicted,
                     :match, :judge, :embed,
                     :composite, :latency, :retries, :error, :payload)
                """,
                [
                    {
                        "run_id": score.run_id,
                        "sample_id": score.sample_id,
                        "expected": score.expected_category.value,
                        "predicted": score.predicted_category.value,
                        "match": int(score.category_match),
                        "judge": score.llm_judge_score,
                        "embed": score.embedding_similarity,
                        "composite": score.composite_summary_score,
                        "latency": score.latency_ms,
                        "retries": score.parse_retries,
                        "error": score.error,
                        "payload": score.model_dump_json(),
                    }
                    for score in result.sample_scores
                ],
            )

        logger.info("Saved run %s (%d samples)", result.run_id, len(result.sample_scores))

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def load_run(self, run_id: str) -> RunResult | None:
        """Load a full RunResult by run_id, including all sample scores."""
        row = self._conn.execute(
            "SELECT payload FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            return None

        run_data = json.loads(row["payload"])
        score_rows = self._conn.execute(
            "SELECT payload FROM sample_scores WHERE run_id = ? ORDER BY id",
            (run_id,),
        ).fetchall()
        run_data["sample_scores"] = [json.loads(r["payload"]) for r in score_rows]
        return RunResult.model_validate(run_data)

    def load_previous_run(
        self,
        prompt_name: str,
        prompt_version: str | None = None,
        exclude_run_id: str | None = None,
    ) -> RunResult | None:
        """
        Load the most recent completed run for a given prompt_name.

        If prompt_version is given, restricts to that version (useful for
        comparing two runs of the same prompt version).
        If exclude_run_id is given, skips that run (so the current run doesn't
        compare against itself).
        """
        query = """
            SELECT run_id FROM runs
            WHERE prompt_name = ?
              AND completed_at IS NOT NULL
              AND status != 'error'
              {version_filter}
              {exclude_filter}
            ORDER BY started_at DESC
            LIMIT 1
        """
        params: list[object] = [prompt_name]
        version_filter = ""
        exclude_filter = ""

        if prompt_version is not None:
            version_filter = "AND prompt_version = ?"
            params.append(prompt_version)
        if exclude_run_id is not None:
            exclude_filter = "AND run_id != ?"
            params.append(exclude_run_id)

        row = self._conn.execute(
            query.format(version_filter=version_filter, exclude_filter=exclude_filter),
            params,
        ).fetchone()

        if row is None:
            return None
        return self.load_run(row["run_id"])

    def load_recent_pass_rates(
        self, prompt_name: str, limit: int = 7, exclude_run_id: str | None = None
    ) -> list[float]:
        """
        Return the last `limit` pass rates for a prompt, oldest first.

        Used for moving-average drift detection.
        """
        params: list[object] = [prompt_name]
        exclude_clause = ""
        if exclude_run_id:
            exclude_clause = "AND run_id != ?"
            params.append(exclude_run_id)
        params.append(limit)

        rows = self._conn.execute(
            f"""
            SELECT category_pass_rate FROM runs
            WHERE prompt_name = ?
              AND completed_at IS NOT NULL
              AND category_pass_rate IS NOT NULL
              {exclude_clause}
            ORDER BY started_at DESC
            LIMIT ?
            """,
            params,
        ).fetchall()

        # Reverse so oldest is first (chronological order for the moving avg)
        return [r["category_pass_rate"] for r in reversed(rows)]

    def list_runs(self, prompt_name: str | None = None, limit: int = 20) -> list[dict]:
        """Return a summary list of recent runs for display."""
        where = "WHERE prompt_name = ?" if prompt_name else ""
        params = [prompt_name] if prompt_name else []
        params.append(limit)

        rows = self._conn.execute(
            f"""
            SELECT run_id, prompt_name, prompt_version, model, started_at,
                   total_samples, error_samples, category_pass_rate, status
            FROM runs {where}
            ORDER BY started_at DESC LIMIT ?
            """,
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self._conn.close()
