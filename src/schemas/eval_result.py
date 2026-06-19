"""
Pydantic schemas for eval run results and regression comparison.

Hierarchy:
  SampleScore        — score for one sample in one run
  RunResult          — aggregate of all SampleScores for a run
  RegressionItem     — one sample that regressed or improved between runs
  ComparisonResult   — full diff between a baseline run and the current run
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, computed_field

from src.schemas.prompt_config import EmailCategory, RunStatus


# ---------------------------------------------------------------------------
# Per-sample scoring
# ---------------------------------------------------------------------------


class SampleScore(BaseModel):
    """All scoring dimensions for a single classified sample."""

    sample_id: str
    run_id: str

    # Ground truth (copied from ClassificationInput.metadata for self-contained records)
    expected_category: EmailCategory
    expected_summary: str
    expected_difficulty: str
    tags: list[str] = Field(default_factory=list)

    # Prediction
    predicted_category: EmailCategory
    predicted_summary: str

    # Scoring dimensions
    category_match: bool
    llm_judge_score: float | None = Field(
        None,
        description="LLM-as-judge quality score for the summary, 1–5. None if judge disabled.",
    )
    embedding_similarity: float | None = Field(
        None,
        description="Cosine similarity between predicted and expected summary embeddings, 0–1.",
    )

    @computed_field  # type: ignore[misc]
    @property
    def composite_summary_score(self) -> float | None:
        """
        Weighted average of available scoring signals, normalised to 0–1.

        If only one signal is available it is used alone.
        If neither is available returns None.
        """
        scores: list[float] = []
        if self.llm_judge_score is not None:
            scores.append((self.llm_judge_score - 1) / 4)  # 1-5 → 0-1
        if self.embedding_similarity is not None:
            scores.append(self.embedding_similarity)
        if not scores:
            return None
        return sum(scores) / len(scores)

    # Performance observability
    latency_ms: float
    prompt_char_count: int
    response_char_count: int
    parse_retries: int = 0

    # Error tracking — None means success
    error: str | None = None

    @computed_field  # type: ignore[misc]
    @property
    def is_error(self) -> bool:
        return self.error is not None


# ---------------------------------------------------------------------------
# Run-level aggregates
# ---------------------------------------------------------------------------


class RunResult(BaseModel):
    """Complete result for one evaluation run over the full dataset."""

    run_id: str
    prompt_name: str
    prompt_version: str
    model: str
    dataset_version: str

    started_at: datetime
    completed_at: datetime | None = None

    sample_scores: list[SampleScore] = Field(default_factory=list)

    # Computed aggregates (populated by runner after all samples complete)
    total_samples: int = 0
    error_samples: int = 0

    @computed_field  # type: ignore[misc]
    @property
    def successful_samples(self) -> int:
        return self.total_samples - self.error_samples

    @computed_field  # type: ignore[misc]
    @property
    def category_pass_rate(self) -> float:
        """Fraction of successful samples where category matched, 0–1."""
        success = [s for s in self.sample_scores if not s.is_error]
        if not success:
            return 0.0
        return sum(1 for s in success if s.category_match) / len(success)

    @computed_field  # type: ignore[misc]
    @property
    def avg_llm_judge_score(self) -> float | None:
        scores = [
            s.llm_judge_score
            for s in self.sample_scores
            if s.llm_judge_score is not None
        ]
        return sum(scores) / len(scores) if scores else None

    @computed_field  # type: ignore[misc]
    @property
    def avg_embedding_similarity(self) -> float | None:
        sims = [
            s.embedding_similarity
            for s in self.sample_scores
            if s.embedding_similarity is not None
        ]
        return sum(sims) / len(sims) if sims else None

    @computed_field  # type: ignore[misc]
    @property
    def avg_latency_ms(self) -> float:
        times = [s.latency_ms for s in self.sample_scores if not s.is_error]
        return sum(times) / len(times) if times else 0.0

    @computed_field  # type: ignore[misc]
    @property
    def avg_parse_retries(self) -> float:
        retries = [s.parse_retries for s in self.sample_scores if not s.is_error]
        return sum(retries) / len(retries) if retries else 0.0

    status: RunStatus = RunStatus.PASS

    def scorecard(self) -> dict[str, object]:
        """Summary dict for logging and reporting."""
        return {
            "run_id": self.run_id,
            "prompt_version": self.prompt_version,
            "model": self.model,
            "total": self.total_samples,
            "errors": self.error_samples,
            "pass_rate": f"{self.category_pass_rate:.1%}",
            "avg_judge": (
                f"{self.avg_llm_judge_score:.2f}/5"
                if self.avg_llm_judge_score is not None
                else "N/A"
            ),
            "avg_embedding_sim": (
                f"{self.avg_embedding_similarity:.3f}"
                if self.avg_embedding_similarity is not None
                else "N/A"
            ),
            "avg_latency_ms": f"{self.avg_latency_ms:.0f}",
            "status": self.status.value,
        }


# ---------------------------------------------------------------------------
# Regression comparison
# ---------------------------------------------------------------------------


class RegressionItem(BaseModel):
    """One sample that changed classification outcome between two runs."""

    sample_id: str
    expected_category: EmailCategory
    difficulty: str
    tags: list[str]

    # Category match delta
    baseline_category_match: bool
    current_category_match: bool
    baseline_predicted: EmailCategory
    current_predicted: EmailCategory

    # Summary score delta
    baseline_composite_score: float | None
    current_composite_score: float | None

    change_type: Literal["regression", "improvement"]

    @computed_field  # type: ignore[misc]
    @property
    def score_delta(self) -> float | None:
        if self.current_composite_score is None or self.baseline_composite_score is None:
            return None
        return self.current_composite_score - self.baseline_composite_score


class ComparisonResult(BaseModel):
    """Full regression/improvement diff between a baseline run and the current run."""

    baseline_run_id: str
    current_run_id: str
    baseline_prompt_version: str
    current_prompt_version: str

    # Pass rate
    baseline_pass_rate: float
    current_pass_rate: float

    @computed_field  # type: ignore[misc]
    @property
    def pass_rate_delta(self) -> float:
        return self.current_pass_rate - self.baseline_pass_rate

    # Summary score deltas
    baseline_avg_composite: float | None
    current_avg_composite: float | None

    @computed_field  # type: ignore[misc]
    @property
    def composite_score_delta(self) -> float | None:
        if self.current_avg_composite is None or self.baseline_avg_composite is None:
            return None
        return self.current_avg_composite - self.baseline_avg_composite

    # Per-sample changes
    regressions: list[RegressionItem] = Field(default_factory=list)
    improvements: list[RegressionItem] = Field(default_factory=list)

    # Drift detection
    moving_avg_pass_rate: float | None = None
    drift_detected: bool = False

    # Final verdict
    status: RunStatus = RunStatus.PASS

    def summary_line(self) -> str:
        sign = "+" if self.pass_rate_delta >= 0 else ""
        return (
            f"[{self.status.value.upper()}] "
            f"pass_rate={self.current_pass_rate:.1%} "
            f"(delta={sign}{self.pass_rate_delta:.1%}) | "
            f"regressions={len(self.regressions)} | "
            f"improvements={len(self.improvements)}"
            + (" | DRIFT DETECTED" if self.drift_detected else "")
        )
