"""
Quick smoke test — run this to confirm Ollama is reachable and the classifier
returns a valid output before touching the full eval pipeline.

Usage:
    python scripts/smoke_test.py
    python scripts/smoke_test.py --prompt prompts/v1/email_classifier.yaml
"""

from __future__ import annotations

import asyncio
import argparse
import logging
import sys
from pathlib import Path

# Allow running from project root without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.table import Table

from src.classifier import EmailClassifier
from src.schemas import ClassificationInput, PromptConfig

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
console = Console()

SAMPLE_EMAILS = [
    ("billing", "I was charged twice for last month's subscription. Please issue a refund."),
    ("technical", "Your API keeps returning 503 errors since this morning. Our integration is broken."),
    ("account", "I forgot my password and the reset email never arrived. Can you help?"),
    ("general", "Love the product! Any chance you're adding dark mode soon?"),
    # Edge case: ambiguous / mixed
    ("billing", "My account was suspended and I don't know why. I already paid the invoice."),
]


async def main(prompt_path: str) -> None:
    config = PromptConfig.from_yaml(prompt_path)
    classifier = EmailClassifier(config)

    table = Table(title=f"Smoke Test — {config.name} v{config.version}", show_lines=True)
    table.add_column("Expected", style="cyan", width=12)
    table.add_column("Got", style="green", width=12)
    table.add_column("Match", width=6)
    table.add_column("Latency (ms)", width=12)
    table.add_column("Retries", width=8)
    table.add_column("Summary", width=55)

    passed = 0
    for expected_cat, email_text in SAMPLE_EMAILS:
        sample = ClassificationInput(email_text=email_text)
        try:
            result = await classifier.classify(sample)
            match = result.category.value == expected_cat
            if match:
                passed += 1
            table.add_row(
                expected_cat,
                result.category.value,
                "[green]✓[/]" if match else "[red]✗[/]",
                f"{result.latency_ms:.0f}",
                str(result.parse_retries),
                result.summary,
            )
        except Exception as exc:
            table.add_row(expected_cat, "ERROR", "[red]✗[/]", "-", "-", str(exc))

    console.print(table)
    total = len(SAMPLE_EMAILS)
    console.print(
        f"\n[bold]Result:[/] {passed}/{total} correct  "
        f"({'[green]PASS[/]' if passed == total else '[yellow]PARTIAL[/]'})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prompt",
        default="prompts/v1/email_classifier.yaml",
        help="Path to the prompt YAML file",
    )
    args = parser.parse_args()
    asyncio.run(main(args.prompt))
