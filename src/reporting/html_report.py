"""
HTML report generator.

Produces a self-contained single-file HTML report for one eval run.
The report embeds all data and renders a Chart.js trend line from CDN.
It degrades gracefully if the CDN is unreachable (chart just won't render).

Output: reports/{run_id[:8]}_v{prompt_version}_{YYYYMMDD_HHMM}.html
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from src.eval.storage import SQLiteStorage
from src.schemas.eval_result import ComparisonResult, RunResult

logger = logging.getLogger(__name__)

_TEMPLATE_DIR = Path(__file__).parent / "templates"


class HTMLReportGenerator:
    """Renders a RunResult + ComparisonResult into an HTML report file."""

    def __init__(
        self,
        reports_dir: str | Path = "reports",
        storage: SQLiteStorage | None = None,
    ) -> None:
        self._reports_dir = Path(reports_dir)
        self._reports_dir.mkdir(parents=True, exist_ok=True)
        self._storage = storage

        self._env = Environment(
            loader=FileSystemLoader(str(_TEMPLATE_DIR)),
            autoescape=select_autoescape(["html"]),
        )
        # Add tojson filter so the template can embed data safely
        self._env.filters["tojson"] = lambda v: json.dumps(v)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        run: RunResult,
        comparison: ComparisonResult,
    ) -> Path:
        """
        Render and write the HTML report.  Returns the output file path.
        """
        trend_labels, trend_values = self._build_trend_data(run)

        template = self._env.get_template("report.html.j2")
        html = template.render(
            run=run,
            comparison=comparison,
            avg_judge=run.avg_llm_judge_score,
            avg_embedding=run.avg_embedding_similarity,
            trend_labels=trend_labels,
            trend_values=trend_values,
        )

        output_path = self._output_path(run)
        output_path.write_text(html, encoding="utf-8")
        logger.info("HTML report written: %s", output_path)
        return output_path

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_trend_data(
        self, current_run: RunResult
    ) -> tuple[list[str], list[float]]:
        """
        Build chart labels and pass-rate values from storage history.

        Includes the current run as the rightmost point so the chart
        shows the full picture including today.
        """
        if self._storage is None:
            return [], []

        historical_rates = self._storage.load_recent_pass_rates(
            prompt_name=current_run.prompt_name,
            limit=6,  # up to 6 historical + 1 current = 7 total
            exclude_run_id=current_run.run_id,
        )

        # Build parallel label list (Run N, Run N-1, ..., Current)
        n_historical = len(historical_rates)
        labels: list[str] = [f"Run -{n_historical - i}" for i in range(n_historical)]
        labels.append("Current")

        values = historical_rates + [current_run.category_pass_rate]
        return labels, values

    @staticmethod
    def _output_path(run: RunResult) -> Path:
        timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M")
        filename = f"{run.run_id[:8]}_v{run.prompt_version}_{timestamp}.html"
        return Path("reports") / filename
