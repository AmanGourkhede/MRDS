"""
Slack alerting via incoming webhooks (Block Kit format).

Reads SLACK_WEBHOOK_URL from the environment. If the variable is absent or
empty the alerter no-ops silently — this keeps the pipeline runnable in
environments without Slack configured (local dev, CI without secrets).

Block Kit reference:
  https://api.slack.com/block-kit

Retry behaviour:
  Uses tenacity to retry on transient HTTP errors (429, 5xx).
  Gives up after 3 attempts and logs a warning — alerting failure must
  not crash the eval pipeline.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.schemas.eval_result import ComparisonResult, RunResult
from src.schemas.prompt_config import RunStatus

logger = logging.getLogger(__name__)

_STATUS_EMOJI = {
    RunStatus.PASS: "✅",
    RunStatus.WARN: "⚠️",
    RunStatus.CRITICAL: "🔴",
    RunStatus.ERROR: "💥",
}

_STATUS_COLOR = {
    RunStatus.PASS: "#22c55e",
    RunStatus.WARN: "#f59e0b",
    RunStatus.CRITICAL: "#ef4444",
    RunStatus.ERROR: "#ef4444",
}


class SlackAlerter:
    """
    Sends eval run summaries to Slack via an incoming webhook.

    Construct once per pipeline run; call send() after eval completes.
    """

    def __init__(
        self,
        webhook_url: str | None = None,
        timeout_seconds: int = 10,
    ) -> None:
        self._webhook_url = webhook_url or os.environ.get("SLACK_WEBHOOK_URL", "")
        self._timeout = timeout_seconds

        if not self._webhook_url:
            logger.info(
                "SLACK_WEBHOOK_URL not set — Slack alerting disabled. "
                "Set it in .env to enable."
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def send(
        self,
        run: RunResult,
        comparison: ComparisonResult,
        report_path: Path | None = None,
    ) -> bool:
        """
        Send an alert to Slack.

        Returns True if the message was sent successfully, False otherwise.
        A return value of False should NOT be treated as a pipeline failure.
        """
        if not self._webhook_url:
            return False

        payload = self._build_payload(run, comparison, report_path)
        try:
            self._post(payload)
            logger.info("Slack alert sent | status=%s", comparison.status.value)
            return True
        except Exception as exc:
            logger.warning("Slack alert failed (non-fatal): %s", exc)
            return False

    # ------------------------------------------------------------------
    # Payload builder
    # ------------------------------------------------------------------

    def _build_payload(
        self,
        run: RunResult,
        comparison: ComparisonResult,
        report_path: Path | None = None,
    ) -> dict:
        """
        Build a Slack Block Kit payload.

        Structure:
          Header block (status emoji + title)
          Context block (model, version, timestamp)
          Divider
          Fields section (pass rate, delta, regressions, latency)
          Regressions detail (up to 5)
          Action button → report link (if path provided)
        """
        status = comparison.status
        emoji = _STATUS_EMOJI.get(status, "❓")
        color = _STATUS_COLOR.get(status, "#94a3b8")

        delta_sign = "+" if comparison.pass_rate_delta >= 0 else ""
        delta_str = f"{delta_sign}{comparison.pass_rate_delta:.1%}"

        # Core fields
        fields = [
            {
                "type": "mrkdwn",
                "text": f"*Pass Rate*\n`{comparison.current_pass_rate:.1%}` ({delta_str})",
            },
            {
                "type": "mrkdwn",
                "text": f"*Regressions*\n`{len(comparison.regressions)}`",
            },
            {
                "type": "mrkdwn",
                "text": f"*Improvements*\n`{len(comparison.improvements)}`",
            },
            {
                "type": "mrkdwn",
                "text": f"*Avg Latency*\n`{run.avg_latency_ms:.0f} ms`",
            },
        ]

        if run.avg_llm_judge_score is not None:
            fields.append({
                "type": "mrkdwn",
                "text": f"*LLM Judge*\n`{run.avg_llm_judge_score:.2f}/5`",
            })
        if run.avg_embedding_similarity is not None:
            fields.append({
                "type": "mrkdwn",
                "text": f"*Embed Sim*\n`{run.avg_embedding_similarity:.3f}`",
            })

        blocks: list[dict] = [
            {
                "type": "header",
                "text": {
                    "type": "plain_text",
                    "text": f"{emoji}  {status.value.upper()} — {run.prompt_name} v{run.prompt_version}",
                },
            },
            {
                "type": "context",
                "elements": [
                    {
                        "type": "mrkdwn",
                        "text": (
                            f"Model: `{run.model}` · "
                            f"Dataset: `v{run.dataset_version}` · "
                            f"Run: `{run.run_id[:8]}` · "
                            f"{run.started_at.strftime('%Y-%m-%d %H:%M UTC') if run.started_at else '—'}"
                        ),
                    }
                ],
            },
            {"type": "divider"},
            {"type": "section", "fields": fields},
        ]

        # Drift banner
        if comparison.drift_detected:
            blocks.append({
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": (
                        f"⚠️ *Drift detected* — current pass rate "
                        f"(`{comparison.current_pass_rate:.1%}`) is below the "
                        f"{comparison.moving_avg_pass_rate:.1%} moving average."
                    ),
                },
            })

        # Top regressions
        if comparison.regressions:
            reg_lines = [
                f"• `{r.sample_id}` ({r.expected_category.value}/{r.difficulty}) — "
                f"was `{r.baseline_predicted.value}`, now `{r.current_predicted.value}`"
                for r in comparison.regressions[:5]
            ]
            if len(comparison.regressions) > 5:
                reg_lines.append(f"_…and {len(comparison.regressions) - 5} more_")
            blocks.append({"type": "divider"})
            blocks.append({
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"*Regressions*\n" + "\n".join(reg_lines),
                },
            })

        # Report link button
        if report_path is not None:
            report_url = report_path.resolve().as_uri()
            blocks.append({"type": "divider"})
            blocks.append({
                "type": "actions",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "📄 View Full Report"},
                        "url": report_url,
                        "style": "primary" if status == RunStatus.PASS else "danger",
                    }
                ],
            })

        # Slack attachment for the colored sidebar
        return {
            "attachments": [
                {
                    "color": color,
                    "blocks": blocks,
                    "fallback": (
                        f"[{status.value.upper()}] {run.prompt_name} v{run.prompt_version} "
                        f"pass_rate={comparison.current_pass_rate:.1%} "
                        f"delta={delta_str} regressions={len(comparison.regressions)}"
                    ),
                }
            ]
        }

    # ------------------------------------------------------------------
    # HTTP transport
    # ------------------------------------------------------------------

    @retry(
        retry=retry_if_exception_type(httpx.HTTPStatusError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _post(self, payload: dict) -> None:
        with httpx.Client(timeout=self._timeout) as client:
            response = client.post(self._webhook_url, json=payload)
            response.raise_for_status()
