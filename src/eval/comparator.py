"""
Regression comparator: diffs two RunResult objects and produces a ComparisonResult.

Regression logic:
  A sample is a REGRESSION if it was correctly classified in the baseline run
  but is now misclassified (or the composite summary score dropped by > threshold).
  An IMPROVEMENT is the reverse.

Thresholds (from environment / config):
  EVAL_WARN_DELTA     (default 0.03) — pass rate dropped >3%  → WARN
  EVAL_CRITICAL_DELTA (default 0.08) — pass rate dropped >8%  → CRITICAL

Drift detection:
  Computes a moving average over the last N runs (default 7).
  If the current run is below the moving average by > warn_delta, drift is flagged
  even if the run-over-run delta alone looks small.
"""

from __future__ import annotations

import logging

from src.eval.storage import SQLiteStorage
from src.schemas.eval_result import (
    ComparisonResult,
    RegressionItem,
    RunResult,
)
from src.schemas.prompt_config import RunStatus

logger = logging.getLogger(__name__)


class ComparatorConfig:
    """Thresholds for regression classification."""

    def __init__(
        self,
        warn_delta: float = 0.03,
        critical_delta: float = 0.08,
        moving_avg_window: int = 7,
        summary_score_drop_threshold: float = 0.15,
    ) -> None:
        self.warn_delta = warn_delta
        self.critical_delta = critical_delta
        self.moving_avg_window = moving_avg_window
        # If composite summary score drops by more than this, flag as regression
        # even if category match is the same
        self.summary_score_drop_threshold = summary_score_drop_threshold


class RunComparator:
    """
    Compares a current RunResult against a baseline and produces a ComparisonResult.

    Usage:
        comparator = RunComparator(storage, config)
        comparison = comparator.compare(current_run, baseline_run)
    """

    def __init__(
        self,
        storage: SQLiteStorage,
        config: ComparatorConfig | None = None,
    ) -> None:
        self._storage = storage
        self._config = config or ComparatorConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compare(
        self,
        current: RunResult,
        baseline: RunResult | None,
    ) -> ComparisonResult:
        """
        Diff current against baseline.

        If baseline is None (first run ever), returns a PASS comparison with
        empty regression/improvement lists — there's nothing to diff against.
        """
        if baseline is None:
            logger.info("No baseline run found — this is the first run. Skipping diff.")
            return ComparisonResult(
                baseline_run_id="none",
                current_run_id=current.run_id,
                baseline_prompt_version="none",
                current_prompt_version=current.prompt_version,
                baseline_pass_rate=current.category_pass_rate,
                current_pass_rate=current.category_pass_rate,
                baseline_avg_composite=current.avg_embedding_similarity,
                current_avg_composite=current.avg_embedding_similarity,
                status=RunStatus.PASS,
            )

        regressions, improvements = self._diff_samples(current, baseline)

        # Pass rate status
        delta = current.category_pass_rate - baseline.category_pass_rate
        status = self._classify_status(delta)

        # Moving average drift detection
        moving_avg, drift_detected = self._check_drift(current)

        # Upgrade status if drift is detected
        if drift_detected and status == RunStatus.PASS:
            status = RunStatus.WARN

        comparison = ComparisonResult(
            baseline_run_id=baseline.run_id,
            current_run_id=current.run_id,
            baseline_prompt_version=baseline.prompt_version,
            current_prompt_version=current.prompt_version,
            baseline_pass_rate=baseline.category_pass_rate,
            current_pass_rate=current.category_pass_rate,
            baseline_avg_composite=baseline.avg_embedding_similarity,
            current_avg_composite=current.avg_embedding_similarity,
            regressions=regressions,
            improvements=improvements,
            moving_avg_pass_rate=moving_avg,
            drift_detected=drift_detected,
            status=status,
        )

        logger.info(comparison.summary_line())
        return comparison

    def auto_compare(self, current: RunResult) -> ComparisonResult:
        """
        Convenience method: look up the previous run from storage automatically
        and compare against it.
        """
        baseline = self._storage.load_previous_run(
            prompt_name=current.prompt_name,
            exclude_run_id=current.run_id,
        )
        return self.compare(current, baseline)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _diff_samples(
        self, current: RunResult, baseline: RunResult
    ) -> tuple[list[RegressionItem], list[RegressionItem]]:
        """
        Pair up samples by ID across two runs and identify regressions / improvements.

        Samples present in one run but not the other are skipped (dataset versioning
        could cause this when new samples are added).
        """
        baseline_by_id = {s.sample_id: s for s in baseline.sample_scores}
        current_by_id = {s.sample_id: s for s in current.sample_scores}

        regressions: list[RegressionItem] = []
        improvements: list[RegressionItem] = []

        common_ids = set(baseline_by_id) & set(current_by_id)
        logger.debug("Comparing %d common sample IDs", len(common_ids))

        for sample_id in sorted(common_ids):
            b = baseline_by_id[sample_id]
            c = current_by_id[sample_id]

            category_regressed = b.category_match and not c.category_match
            category_improved = not b.category_match and c.category_match

            # Summary score regression (only if both have composite scores)
            summary_regressed = False
            summary_improved = False
            if b.composite_summary_score is not None and c.composite_summary_score is not None:
                score_delta = c.composite_summary_score - b.composite_summary_score
                summary_regressed = score_delta < -self._config.summary_score_drop_threshold
                summary_improved = score_delta > self._config.summary_score_drop_threshold

            if category_regressed or (summary_regressed and not category_improved):
                regressions.append(
                    RegressionItem(
                        sample_id=sample_id,
                        expected_category=c.expected_category,
                        difficulty=c.expected_difficulty,
                        tags=c.tags,
                        baseline_category_match=b.category_match,
                        current_category_match=c.category_match,
                        baseline_predicted=b.predicted_category,
                        current_predicted=c.predicted_category,
                        baseline_composite_score=b.composite_summary_score,
                        current_composite_score=c.composite_summary_score,
                        change_type="regression",
                    )
                )
            elif category_improved or (summary_improved and not category_regressed):
                improvements.append(
                    RegressionItem(
                        sample_id=sample_id,
                        expected_category=c.expected_category,
                        difficulty=c.expected_difficulty,
                        tags=c.tags,
                        baseline_category_match=b.category_match,
                        current_category_match=c.category_match,
                        baseline_predicted=b.predicted_category,
                        current_predicted=c.predicted_category,
                        baseline_composite_score=b.composite_summary_score,
                        current_composite_score=c.composite_summary_score,
                        change_type="improvement",
                    )
                )

        return regressions, improvements

    def _classify_status(self, pass_rate_delta: float) -> RunStatus:
        """Map a pass rate delta to a RunStatus."""
        if pass_rate_delta <= -self._config.critical_delta:
            return RunStatus.CRITICAL
        if pass_rate_delta <= -self._config.warn_delta:
            return RunStatus.WARN
        return RunStatus.PASS

    def _check_drift(
        self, current: RunResult
    ) -> tuple[float | None, bool]:
        """
        Compute moving average of recent pass rates and flag drift.

        Returns (moving_avg, drift_detected).
        """
        history = self._storage.load_recent_pass_rates(
            prompt_name=current.prompt_name,
            limit=self._config.moving_avg_window,
            exclude_run_id=current.run_id,
        )
        if len(history) < 3:
            # Not enough history for meaningful drift detection
            return None, False

        moving_avg = sum(history) / len(history)
        drift = (moving_avg - current.category_pass_rate) > self._config.warn_delta

        if drift:
            logger.warning(
                "Drift detected | moving_avg=%.1f%% | current=%.1f%% | delta=%.1f%%",
                moving_avg * 100,
                current.category_pass_rate * 100,
                (moving_avg - current.category_pass_rate) * 100,
            )

        return moving_avg, drift
