"""
Unit tests for Phase 3: scoring engine (pure logic), storage, and comparator.
No Ollama calls — all external dependencies are mocked or exercised with stubs.
"""

from __future__ import annotations

import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.eval.comparator import ComparatorConfig, RunComparator
from src.eval.scoring import ScoringEngine
from src.eval.storage import SQLiteStorage
from src.schemas.eval_result import RunResult, SampleScore
from src.schemas.prompt_config import EmailCategory, RunStatus


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_sample_score(
    sample_id: str,
    run_id: str,
    category_match: bool,
    llm_judge: float | None = 4.0,
    embedding_sim: float | None = 0.85,
    error: str | None = None,
) -> SampleScore:
    return SampleScore(
        sample_id=sample_id,
        run_id=run_id,
        expected_category=EmailCategory.BILLING,
        expected_summary="Customer was double charged and requests a refund.",
        expected_difficulty="easy",
        tags=["refund"],
        predicted_category=EmailCategory.BILLING if category_match else EmailCategory.GENERAL,
        predicted_summary="Customer reports a duplicate billing charge.",
        category_match=category_match,
        llm_judge_score=llm_judge,
        embedding_similarity=embedding_sim,
        latency_ms=500.0,
        prompt_char_count=200,
        response_char_count=80,
        parse_retries=0,
        error=error,
    )


def _make_run(
    run_id: str | None = None,
    prompt_version: str = "1.0.0",
    pass_rate_override: float | None = None,
    n_pass: int = 8,
    n_fail: int = 2,
) -> RunResult:
    rid = run_id or str(uuid.uuid4())
    scores = [
        _make_sample_score(f"s-{i:03d}", rid, category_match=True)
        for i in range(n_pass)
    ] + [
        _make_sample_score(f"s-{i+n_pass:03d}", rid, category_match=False)
        for i in range(n_fail)
    ]
    run = RunResult(
        run_id=rid,
        prompt_name="email_classifier",
        prompt_version=prompt_version,
        model="llama3",
        dataset_version="1.0.0",
        started_at=datetime.now(tz=timezone.utc),
        completed_at=datetime.now(tz=timezone.utc),
        total_samples=n_pass + n_fail,
        error_samples=0,
        sample_scores=scores,
    )
    return run


@pytest.fixture()
def tmp_storage(tmp_path: Path) -> SQLiteStorage:
    return SQLiteStorage(data_dir=tmp_path)


# ---------------------------------------------------------------------------
# SampleScore computed fields
# ---------------------------------------------------------------------------


def test_composite_score_both_signals():
    score = _make_sample_score("s-001", "run-1", True, llm_judge=5.0, embedding_sim=1.0)
    assert score.composite_summary_score == pytest.approx(1.0)


def test_composite_score_judge_only():
    score = _make_sample_score("s-001", "run-1", True, llm_judge=3.0, embedding_sim=None)
    # (3-1)/4 = 0.5
    assert score.composite_summary_score == pytest.approx(0.5)


def test_composite_score_embedding_only():
    score = _make_sample_score("s-001", "run-1", True, llm_judge=None, embedding_sim=0.7)
    assert score.composite_summary_score == pytest.approx(0.7)


def test_composite_score_none_when_no_signals():
    score = _make_sample_score("s-001", "run-1", True, llm_judge=None, embedding_sim=None)
    assert score.composite_summary_score is None


def test_is_error_true():
    score = _make_sample_score("s-err", "run-1", False, error="timeout")
    assert score.is_error is True


def test_is_error_false():
    score = _make_sample_score("s-ok", "run-1", True)
    assert score.is_error is False


# ---------------------------------------------------------------------------
# RunResult computed fields
# ---------------------------------------------------------------------------


def test_run_category_pass_rate():
    run = _make_run(n_pass=8, n_fail=2)
    assert run.category_pass_rate == pytest.approx(0.8)


def test_run_pass_rate_zero_on_all_errors():
    rid = str(uuid.uuid4())
    scores = [
        _make_sample_score(f"s-{i}", rid, False, error="crashed")
        for i in range(5)
    ]
    run = RunResult(
        run_id=rid,
        prompt_name="email_classifier",
        prompt_version="1.0.0",
        model="llama3",
        dataset_version="1.0.0",
        started_at=datetime.now(tz=timezone.utc),
        total_samples=5,
        error_samples=5,
        sample_scores=scores,
    )
    # All samples are errors, so successful_samples = 0 → pass_rate = 0
    assert run.category_pass_rate == pytest.approx(0.0)


def test_run_avg_llm_judge():
    run = _make_run(n_pass=4, n_fail=0)
    assert run.avg_llm_judge_score == pytest.approx(4.0)


def test_scorecard_keys():
    run = _make_run()
    sc = run.scorecard()
    assert "pass_rate" in sc
    assert "avg_judge" in sc
    assert "status" in sc


# ---------------------------------------------------------------------------
# Scoring engine — pure logic (no Ollama)
# ---------------------------------------------------------------------------


def test_parse_judge_score_plain_digit():
    assert ScoringEngine._parse_judge_score("4") == 4.0


def test_parse_judge_score_in_prose():
    assert ScoringEngine._parse_judge_score("I would rate this a 3 out of 5.") == 3.0


def test_parse_judge_score_with_code_fence():
    assert ScoringEngine._parse_judge_score("```\n5\n```") == 5.0


def test_parse_judge_score_returns_none_on_garbage():
    assert ScoringEngine._parse_judge_score("Great response!") is None


def test_parse_judge_score_picks_first_digit():
    # Should return 2, not 5
    assert ScoringEngine._parse_judge_score("Score: 2 (not 5)") == 2.0


# ---------------------------------------------------------------------------
# SQLiteStorage
# ---------------------------------------------------------------------------


def test_storage_save_and_load_run(tmp_storage: SQLiteStorage):
    run = _make_run()
    tmp_storage.save_run(run)
    loaded = tmp_storage.load_run(run.run_id)
    assert loaded is not None
    assert loaded.run_id == run.run_id
    assert len(loaded.sample_scores) == len(run.sample_scores)


def test_storage_load_nonexistent_run(tmp_storage: SQLiteStorage):
    assert tmp_storage.load_run("nonexistent-id") is None


def test_storage_load_previous_run(tmp_storage: SQLiteStorage):
    run1 = _make_run()
    run2 = _make_run()
    tmp_storage.save_run(run1)
    tmp_storage.save_run(run2)

    previous = tmp_storage.load_previous_run(
        prompt_name="email_classifier",
        exclude_run_id=run2.run_id,
    )
    assert previous is not None
    assert previous.run_id == run1.run_id


def test_storage_load_recent_pass_rates(tmp_storage: SQLiteStorage):
    for _ in range(5):
        tmp_storage.save_run(_make_run(n_pass=8, n_fail=2))
    rates = tmp_storage.load_recent_pass_rates("email_classifier", limit=7)
    assert len(rates) == 5
    assert all(r == pytest.approx(0.8) for r in rates)


def test_storage_list_runs(tmp_storage: SQLiteStorage):
    tmp_storage.save_run(_make_run())
    tmp_storage.save_run(_make_run())
    runs = tmp_storage.list_runs()
    assert len(runs) == 2


# ---------------------------------------------------------------------------
# RunComparator
# ---------------------------------------------------------------------------


def test_comparator_pass_on_no_regression(tmp_storage: SQLiteStorage):
    baseline = _make_run(n_pass=8, n_fail=2)  # 80% pass
    current = _make_run(n_pass=8, n_fail=2)   # 80% pass
    tmp_storage.save_run(baseline)
    tmp_storage.save_run(current)

    comparator = RunComparator(tmp_storage)
    result = comparator.compare(current, baseline)
    assert result.status == RunStatus.PASS
    assert result.pass_rate_delta == pytest.approx(0.0)


def test_comparator_warn_on_small_regression(tmp_storage: SQLiteStorage):
    baseline = _make_run(n_pass=10, n_fail=0)  # 100%
    current = _make_run(n_pass=9, n_fail=1)    # 90% — delta = -10%, > warn threshold
    tmp_storage.save_run(baseline)
    tmp_storage.save_run(current)

    comparator = RunComparator(tmp_storage, ComparatorConfig(warn_delta=0.03, critical_delta=0.08))
    result = comparator.compare(current, baseline)
    assert result.status in (RunStatus.WARN, RunStatus.CRITICAL)


def test_comparator_critical_on_large_regression(tmp_storage: SQLiteStorage):
    baseline = _make_run(n_pass=10, n_fail=0)   # 100%
    current = _make_run(n_pass=5, n_fail=5)     # 50% — delta = -50%
    tmp_storage.save_run(baseline)
    tmp_storage.save_run(current)

    comparator = RunComparator(tmp_storage, ComparatorConfig(critical_delta=0.08))
    result = comparator.compare(current, baseline)
    assert result.status == RunStatus.CRITICAL


def test_comparator_detects_regressions(tmp_storage: SQLiteStorage):
    rid_b = str(uuid.uuid4())
    rid_c = str(uuid.uuid4())

    # baseline: s-000 passes, s-001 passes
    b_scores = [
        _make_sample_score("s-000", rid_b, category_match=True),
        _make_sample_score("s-001", rid_b, category_match=True),
    ]
    # current: s-000 now fails
    c_scores = [
        _make_sample_score("s-000", rid_c, category_match=False),
        _make_sample_score("s-001", rid_c, category_match=True),
    ]

    def _run_with_scores(rid, scores):
        r = RunResult(
            run_id=rid,
            prompt_name="email_classifier",
            prompt_version="1.0.0",
            model="llama3",
            dataset_version="1.0.0",
            started_at=datetime.now(tz=timezone.utc),
            completed_at=datetime.now(tz=timezone.utc),
            total_samples=2,
            error_samples=0,
            sample_scores=scores,
        )
        return r

    baseline = _run_with_scores(rid_b, b_scores)
    current = _run_with_scores(rid_c, c_scores)
    tmp_storage.save_run(baseline)
    tmp_storage.save_run(current)

    comparator = RunComparator(tmp_storage)
    result = comparator.compare(current, baseline)
    assert len(result.regressions) == 1
    assert result.regressions[0].sample_id == "s-000"


def test_comparator_first_run_returns_pass(tmp_storage: SQLiteStorage):
    current = _make_run()
    comparator = RunComparator(tmp_storage)
    result = comparator.compare(current, baseline=None)
    assert result.status == RunStatus.PASS
    assert len(result.regressions) == 0


def test_comparator_auto_compare_no_previous(tmp_storage: SQLiteStorage):
    current = _make_run()
    tmp_storage.save_run(current)
    comparator = RunComparator(tmp_storage)
    result = comparator.auto_compare(current)
    assert result.status == RunStatus.PASS


def test_comparison_summary_line():
    from src.schemas.eval_result import ComparisonResult
    cr = ComparisonResult(
        baseline_run_id="a",
        current_run_id="b",
        baseline_prompt_version="1.0.0",
        current_prompt_version="1.0.0",
        baseline_pass_rate=0.9,
        current_pass_rate=0.85,
        baseline_avg_composite=None,
        current_avg_composite=None,
        status=RunStatus.WARN,
    )
    line = cr.summary_line()
    assert "WARN" in line
    assert "85.0%" in line
