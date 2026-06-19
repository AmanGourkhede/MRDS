"""
Unit tests for Phase 4: HTML report generator and Slack alerter.
No Ollama, no network calls — Slack HTTP transport is mocked.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.eval.storage import SQLiteStorage
from src.reporting.html_report import HTMLReportGenerator
from src.reporting.slack_alerts import SlackAlerter
from src.schemas.eval_result import ComparisonResult, RunResult, SampleScore
from src.schemas.prompt_config import EmailCategory, RunStatus


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _make_sample(
    sample_id: str,
    run_id: str,
    match: bool = True,
    judge: float = 4.0,
    embed: float = 0.85,
) -> SampleScore:
    return SampleScore(
        sample_id=sample_id,
        run_id=run_id,
        expected_category=EmailCategory.BILLING,
        expected_summary="Customer was double charged.",
        expected_difficulty="easy",
        tags=["refund"],
        predicted_category=EmailCategory.BILLING if match else EmailCategory.GENERAL,
        predicted_summary="Customer reports a billing issue.",
        category_match=match,
        llm_judge_score=judge,
        embedding_similarity=embed,
        latency_ms=400.0,
        prompt_char_count=180,
        response_char_count=70,
        parse_retries=0,
    )


def _make_run(
    n_pass: int = 8,
    n_fail: int = 2,
    prompt_version: str = "1.0.0",
) -> RunResult:
    rid = str(uuid.uuid4())
    scores = (
        [_make_sample(f"s-{i:03d}", rid, match=True) for i in range(n_pass)]
        + [_make_sample(f"s-{i + n_pass:03d}", rid, match=False) for i in range(n_fail)]
    )
    return RunResult(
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


def _make_comparison(
    run: RunResult,
    baseline_pass_rate: float = 0.8,
    status: RunStatus = RunStatus.PASS,
    regressions: list = None,
    drift: bool = False,
) -> ComparisonResult:
    return ComparisonResult(
        baseline_run_id=str(uuid.uuid4()),
        current_run_id=run.run_id,
        baseline_prompt_version="1.0.0",
        current_prompt_version=run.prompt_version,
        baseline_pass_rate=baseline_pass_rate,
        current_pass_rate=run.category_pass_rate,
        baseline_avg_composite=0.8,
        current_avg_composite=run.avg_embedding_similarity,
        regressions=regressions or [],
        improvements=[],
        moving_avg_pass_rate=0.82 if drift else None,
        drift_detected=drift,
        status=status,
    )


# ---------------------------------------------------------------------------
# HTMLReportGenerator
# ---------------------------------------------------------------------------


def test_html_report_generates_file(tmp_path: Path):
    run = _make_run()
    comparison = _make_comparison(run)

    storage = SQLiteStorage(data_dir=tmp_path)
    storage.save_run(run)

    generator = HTMLReportGenerator(reports_dir=tmp_path / "reports", storage=storage)
    report_path = generator.generate(run, comparison)

    assert report_path.exists()
    assert report_path.suffix == ".html"


def test_html_report_contains_run_id(tmp_path: Path):
    run = _make_run()
    comparison = _make_comparison(run)
    storage = SQLiteStorage(data_dir=tmp_path)
    storage.save_run(run)

    gen = HTMLReportGenerator(reports_dir=tmp_path / "reports", storage=storage)
    path = gen.generate(run, comparison)
    content = path.read_text(encoding="utf-8")

    assert run.run_id[:8] in content


def test_html_report_contains_status_badge(tmp_path: Path):
    run = _make_run(n_pass=4, n_fail=6)
    comparison = _make_comparison(run, baseline_pass_rate=0.9, status=RunStatus.CRITICAL)
    storage = SQLiteStorage(data_dir=tmp_path)
    storage.save_run(run)

    gen = HTMLReportGenerator(reports_dir=tmp_path / "reports", storage=storage)
    path = gen.generate(run, comparison)
    content = path.read_text(encoding="utf-8")

    assert "critical" in content.lower()


def test_html_report_drift_banner_present_when_drift(tmp_path: Path):
    run = _make_run()
    comparison = _make_comparison(run, drift=True, status=RunStatus.WARN)
    storage = SQLiteStorage(data_dir=tmp_path)
    storage.save_run(run)

    gen = HTMLReportGenerator(reports_dir=tmp_path / "reports", storage=storage)
    path = gen.generate(run, comparison)
    content = path.read_text(encoding="utf-8")

    assert "drift" in content.lower()


def test_html_report_trend_chart_included_with_history(tmp_path: Path):
    storage = SQLiteStorage(data_dir=tmp_path)

    # Save 3 historical runs first
    for _ in range(3):
        old_run = _make_run()
        storage.save_run(old_run)

    current = _make_run()
    storage.save_run(current)
    comparison = _make_comparison(current)

    gen = HTMLReportGenerator(reports_dir=tmp_path / "reports", storage=storage)
    path = gen.generate(current, comparison)
    content = path.read_text(encoding="utf-8")

    assert "trendChart" in content
    assert "chart.js" in content.lower()


def test_html_report_no_chart_without_history(tmp_path: Path):
    run = _make_run()
    comparison = _make_comparison(run)
    # No storage — no trend data
    gen = HTMLReportGenerator(reports_dir=tmp_path / "reports", storage=None)
    path = gen.generate(run, comparison)
    content = path.read_text(encoding="utf-8")

    assert "trendChart" not in content


def test_html_report_all_samples_rendered(tmp_path: Path):
    run = _make_run(n_pass=5, n_fail=3)
    comparison = _make_comparison(run)
    gen = HTMLReportGenerator(reports_dir=tmp_path / "reports", storage=None)
    path = gen.generate(run, comparison)
    content = path.read_text(encoding="utf-8")

    # All 8 sample IDs should appear in the table
    for score in run.sample_scores:
        assert score.sample_id in content


# ---------------------------------------------------------------------------
# SlackAlerter — payload structure (no HTTP calls)
# ---------------------------------------------------------------------------


def test_slack_payload_status_in_header():
    run = _make_run()
    comparison = _make_comparison(run, status=RunStatus.CRITICAL)
    alerter = SlackAlerter(webhook_url="https://hooks.slack.com/fake")

    payload = alerter._build_payload(run, comparison, report_path=None)

    # Check the human-readable fallback (not JSON-dumped, so emojis are literal)
    fallback: str = payload["attachments"][0]["fallback"]
    assert "CRITICAL" in fallback
    # Emoji appears in the Block Kit header text field
    header_text = payload["attachments"][0]["blocks"][0]["text"]["text"]
    assert "🔴" in header_text


def test_slack_payload_pass_rate_present():
    run = _make_run(n_pass=10, n_fail=0)
    comparison = _make_comparison(run, baseline_pass_rate=0.9)
    alerter = SlackAlerter(webhook_url="https://hooks.slack.com/fake")

    payload = alerter._build_payload(run, comparison, report_path=None)
    text = json.dumps(payload)

    assert "100.0%" in text


def test_slack_payload_includes_regressions(tmp_path):
    from src.schemas.eval_result import RegressionItem

    run = _make_run()
    reg = RegressionItem(
        sample_id="b-easy-001",
        expected_category=EmailCategory.BILLING,
        difficulty="easy",
        tags=["refund"],
        baseline_category_match=True,
        current_category_match=False,
        baseline_predicted=EmailCategory.BILLING,
        current_predicted=EmailCategory.GENERAL,
        baseline_composite_score=0.9,
        current_composite_score=0.5,
        change_type="regression",
    )
    comparison = _make_comparison(run, status=RunStatus.WARN, regressions=[reg])
    alerter = SlackAlerter(webhook_url="https://hooks.slack.com/fake")

    payload = alerter._build_payload(run, comparison, report_path=None)
    text = json.dumps(payload)

    assert "b-easy-001" in text


def test_slack_payload_drift_banner():
    run = _make_run()
    comparison = _make_comparison(run, drift=True, status=RunStatus.WARN)
    alerter = SlackAlerter(webhook_url="https://hooks.slack.com/fake")

    payload = alerter._build_payload(run, comparison)
    text = json.dumps(payload)

    assert "drift" in text.lower()


def test_slack_noop_without_webhook():
    run = _make_run()
    comparison = _make_comparison(run)
    alerter = SlackAlerter(webhook_url="")  # no URL

    result = alerter.send(run, comparison)
    assert result is False  # skipped, not errored


def test_slack_send_calls_post_with_webhook(tmp_path):
    run = _make_run()
    comparison = _make_comparison(run)
    alerter = SlackAlerter(webhook_url="https://hooks.slack.com/fake")

    with patch.object(alerter, "_post") as mock_post:
        result = alerter.send(run, comparison)

    mock_post.assert_called_once()
    assert result is True


def test_slack_send_returns_false_on_http_error():
    run = _make_run()
    comparison = _make_comparison(run)
    alerter = SlackAlerter(webhook_url="https://hooks.slack.com/fake")

    with patch.object(alerter, "_post", side_effect=Exception("timeout")):
        result = alerter.send(run, comparison)

    assert result is False  # non-fatal
