"""
End-to-end evaluation entry point.

Usage:
    py scripts/run_eval.py
    py scripts/run_eval.py --prompt prompts/v1/email_classifier.yaml
    py scripts/run_eval.py --prompt prompts/v1/email_classifier.yaml --no-judge --no-embeddings
    py scripts/run_eval.py --concurrency 2 --limit 10   # quick smoke: 10 samples

The script:
  1. Loads the prompt config
  2. Runs the classifier against the golden dataset (async, concurrency-capped)
  3. Scores results (LLM judge + embeddings)
  4. Compares against the previous run
  5. Generates an HTML report in reports/
  6. Sends a Slack alert (if SLACK_WEBHOOK_URL is set)
  7. Prints a rich scorecard to stdout
  8. Exits with code 0 (pass), 1 (warn), or 2 (critical/error)
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import io
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

from src.eval.comparator import ComparatorConfig, RunComparator
from src.eval.runner import EvalRunner, RunnerConfig
from src.eval.scoring import ScoringConfig
from src.reporting.html_report import HTMLReportGenerator
from src.reporting.slack_alerts import SlackAlerter
from src.schemas.prompt_config import PromptConfig, RunStatus

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
# Force UTF-8 output on Windows so unicode chars (arrows, boxes) render correctly
console = Console(file=io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace") if hasattr(sys.stdout, "buffer") else sys.stdout)

_STATUS_COLOR = {
    RunStatus.PASS: "green",
    RunStatus.WARN: "yellow",
    RunStatus.CRITICAL: "red",
    RunStatus.ERROR: "red",
}

_EXIT_CODE = {
    RunStatus.PASS: 0,
    RunStatus.WARN: 1,
    RunStatus.CRITICAL: 2,
    RunStatus.ERROR: 2,
}


def print_scorecard(run, comparison) -> None:
    scorecard = run.scorecard()
    color = _STATUS_COLOR.get(comparison.status, "white")

    # Header panel
    console.print(
        Panel(
            f"[bold {color}]{comparison.status.value.upper()}[/]  "
            f"pass_rate=[bold]{scorecard['pass_rate']}[/]  "
            f"delta=[bold]{'+' if comparison.pass_rate_delta >= 0 else ''}"
            f"{comparison.pass_rate_delta:.1%}[/]  "
            f"regressions=[bold red]{len(comparison.regressions)}[/]  "
            f"improvements=[bold green]{len(comparison.improvements)}[/]",
            title=f"[bold]Eval Run - {run.prompt_name} v{run.prompt_version}[/]",
            border_style=color,
        )
    )

    # Scorecard table
    sc_table = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan")
    sc_table.add_column("Metric")
    sc_table.add_column("Value")
    rows = [
        ("Run ID", run.run_id[:8] + "..."),
        ("Model", run.model),
        ("Dataset version", run.dataset_version),
        ("Total samples", str(scorecard["total"])),
        ("Error samples", str(scorecard["errors"])),
        ("Category pass rate", scorecard["pass_rate"]),
        ("Pass rate delta", f"{'+' if comparison.pass_rate_delta >= 0 else ''}{comparison.pass_rate_delta:.1%}"),
        ("Avg LLM judge", scorecard["avg_judge"]),
        ("Avg embedding sim", scorecard["avg_embedding_sim"]),
        ("Avg latency (ms)", scorecard["avg_latency_ms"]),
        ("Avg parse retries", f"{run.avg_parse_retries:.2f}"),
    ]
    if comparison.moving_avg_pass_rate is not None:
        rows.append(("7-run moving avg", f"{comparison.moving_avg_pass_rate:.1%}"))
        rows.append(("Drift detected", "[red]YES[/]" if comparison.drift_detected else "[green]NO[/]"))
    for label, value in rows:
        sc_table.add_row(label, value)
    console.print(sc_table)

    # Regressions table
    if comparison.regressions:
        console.print("\n[bold red]Regressions[/]")
        reg_table = Table(box=box.SIMPLE, show_header=True, header_style="bold red")
        reg_table.add_column("Sample ID", width=14)
        reg_table.add_column("Difficulty", width=10)
        reg_table.add_column("Expected", width=12)
        reg_table.add_column("Baseline pred", width=12)
        reg_table.add_column("Current pred", width=12)
        reg_table.add_column("Score Delta", width=12)
        reg_table.add_column("Tags", width=30)
        for r in comparison.regressions:
            delta_str = (
                f"{r.score_delta:+.2f}" if r.score_delta is not None else "N/A"
            )
            reg_table.add_row(
                r.sample_id,
                r.difficulty,
                r.expected_category.value,
                r.baseline_predicted.value,
                r.current_predicted.value,
                delta_str,
                ", ".join(r.tags[:3]),
            )
        console.print(reg_table)

    # Improvements table
    if comparison.improvements:
        console.print("\n[bold green]Improvements[/]")
        imp_table = Table(box=box.SIMPLE, show_header=True, header_style="bold green")
        imp_table.add_column("Sample ID", width=14)
        imp_table.add_column("Expected", width=12)
        imp_table.add_column("Baseline pred", width=12)
        imp_table.add_column("Current pred", width=12)
        for i in comparison.improvements:
            imp_table.add_row(
                i.sample_id,
                i.expected_category.value,
                i.baseline_predicted.value,
                i.current_predicted.value,
            )
        console.print(imp_table)


async def main(args: argparse.Namespace) -> int:
    config = PromptConfig.from_yaml(args.prompt)

    scoring_config = ScoringConfig(
        enable_llm_judge=not args.no_judge,
        enable_embeddings=not args.no_embeddings,
        judge_model=config.model,
    )
    runner_config = RunnerConfig(
        concurrency=args.concurrency,
        scoring=scoring_config,
        dataset_path=args.dataset,
    )

    runner = EvalRunner(config, runner_config)

    # If limit is set, monkey-patch the dataset loader to cap samples
    if args.limit:
        from src.data.dataset_loader import DatasetLoader
        original_from_json = DatasetLoader.from_json

        @classmethod  # type: ignore[misc]
        def capped_from_json(cls, path):
            loader = original_from_json(path)
            loader._dataset.samples = loader._dataset.samples[: args.limit]
            return loader

        DatasetLoader.from_json = capped_from_json

    run_result = await runner.run()

    comparator = RunComparator(
        runner.storage,
        ComparatorConfig(
            warn_delta=args.warn_delta,
            critical_delta=args.critical_delta,
        ),
    )
    comparison = comparator.auto_compare(run_result)

    # Generate HTML report
    reporter = HTMLReportGenerator(reports_dir="reports", storage=runner.storage)
    report_path = reporter.generate(run_result, comparison)
    console.print(f"\n[dim]Report:[/] [link=file://{report_path.resolve()}]{report_path}[/link]")

    # Send Slack alert (no-op if SLACK_WEBHOOK_URL not set)
    alerter = SlackAlerter()
    alerter.send(run_result, comparison, report_path=report_path)

    print_scorecard(run_result, comparison)

    return _EXIT_CODE.get(comparison.status, 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LLM eval pipeline")
    parser.add_argument(
        "--prompt",
        default="prompts/v1/email_classifier.yaml",
        help="Path to prompt YAML",
    )
    parser.add_argument(
        "--dataset",
        default="data/golden_dataset/email_classifier_v1.json",
        help="Path to golden dataset JSON",
    )
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="Cap number of samples")
    parser.add_argument("--no-judge", action="store_true", help="Disable LLM judge scoring")
    parser.add_argument("--no-embeddings", action="store_true", help="Disable embedding scoring")
    parser.add_argument("--warn-delta", type=float, default=0.03)
    parser.add_argument("--critical-delta", type=float, default=0.08)

    parsed = parser.parse_args()
    exit_code = asyncio.run(main(parsed))
    sys.exit(exit_code)
