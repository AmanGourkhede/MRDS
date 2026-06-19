"""
Async evaluation runner.

Orchestrates the full eval loop:
  1. Load dataset via DatasetLoader
  2. Classify each sample concurrently (semaphore-capped)
  3. Score each result via ScoringEngine
  4. Aggregate into a RunResult
  5. Persist via SQLiteStorage

Concurrency model:
  A single asyncio.Semaphore caps parallel Ollama calls. Local Ollama
  serves one request at a time per model, so the bottleneck is inference
  throughput, not network. Default concurrency=1 gives correct results;
  increase to 2-3 if you're running a faster model or have a GPU.

Progress reporting:
  Uses rich.progress for a live terminal progress bar. Falls back gracefully
  if rich is not installed.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from src.classifier.email_classifier import ClassifierError, EmailClassifier
from src.data.dataset_loader import DatasetLoader
from src.eval.scoring import ScoringConfig, ScoringEngine
from src.eval.storage import SQLiteStorage
from src.schemas.eval_result import RunResult, SampleScore
from src.schemas.prompt_config import (
    ClassificationInput,
    EmailCategory,
    PromptConfig,
    RunStatus,
)

logger = logging.getLogger(__name__)


class RunnerConfig(BaseModel):
    """Runtime settings for the eval runner."""

    concurrency: int = Field(
        default=1,
        ge=1,
        le=10,
        description=(
            "Max parallel Ollama requests. Keep at 1 for local single-GPU setups; "
            "raise to 2-3 for CPU-only or multi-GPU."
        ),
    )
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    data_dir: str = "data"
    dataset_path: str = "data/golden_dataset/email_classifier_v1.json"


class EvalRunner:
    """
    Runs the full evaluation pipeline for one prompt version against the
    golden dataset, scores results, and persists the RunResult.
    """

    def __init__(
        self,
        prompt_config: PromptConfig,
        runner_config: RunnerConfig | None = None,
    ) -> None:
        self._prompt_config = prompt_config
        self._runner_config = runner_config or RunnerConfig()
        self._classifier = EmailClassifier(prompt_config)
        self._scoring_engine = ScoringEngine(self._runner_config.scoring)
        self._storage = SQLiteStorage(self._runner_config.data_dir)
        self._semaphore = asyncio.Semaphore(self._runner_config.concurrency)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self) -> RunResult:
        """
        Execute a full eval run and return the persisted RunResult.

        This is the primary entry point. Caller should await this and then
        pass the result to RunComparator.
        """
        loader = DatasetLoader.from_json(self._runner_config.dataset_path)
        samples = loader.as_classifier_inputs()

        run_id = str(uuid.uuid4())
        run = RunResult(
            run_id=run_id,
            prompt_name=self._prompt_config.name,
            prompt_version=self._prompt_config.version,
            model=self._prompt_config.model,
            dataset_version=loader.dataset.version,
            started_at=datetime.now(tz=timezone.utc),
            total_samples=len(samples),
        )

        logger.info(
            "Starting eval run %s | prompt=%s v%s | samples=%d | concurrency=%d",
            run_id,
            self._prompt_config.name,
            self._prompt_config.version,
            len(samples),
            self._runner_config.concurrency,
        )

        sample_scores = await self._run_samples(samples, run_id)

        run.sample_scores = sample_scores
        run.error_samples = sum(1 for s in sample_scores if s.is_error)
        run.completed_at = datetime.now(tz=timezone.utc)

        self._storage.save_run(run)
        self._scoring_engine.shutdown()

        logger.info(
            "Run %s complete | pass_rate=%.1f%% | errors=%d | elapsed=%.1fs",
            run_id,
            run.category_pass_rate * 100,
            run.error_samples,
            (run.completed_at - run.started_at).total_seconds(),
        )
        return run

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _run_samples(
        self, samples: list[ClassificationInput], run_id: str
    ) -> list[SampleScore]:
        """Classify and score all samples concurrently under the semaphore."""
        try:
            from rich.progress import (
                BarColumn,
                MofNCompleteColumn,
                Progress,
                SpinnerColumn,
                TextColumn,
                TimeElapsedColumn,
            )

            progress = Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
            )
            use_rich = True
        except ImportError:
            progress = None
            use_rich = False

        async def process_one(sample: ClassificationInput) -> SampleScore:
            async with self._semaphore:
                return await self._classify_and_score(sample, run_id)

        tasks = [process_one(s) for s in samples]

        if use_rich:
            with progress:
                task_id = progress.add_task(
                    f"[cyan]Evaluating {self._prompt_config.name} v{self._prompt_config.version}",
                    total=len(samples),
                )
                results: list[SampleScore] = []
                for coro in asyncio.as_completed(tasks):
                    score = await coro
                    results.append(score)
                    progress.advance(task_id)
            return results
        else:
            return list(await asyncio.gather(*tasks))

    async def _classify_and_score(
        self, sample: ClassificationInput, run_id: str
    ) -> SampleScore:
        """Classify one sample, score it, and return a SampleScore."""
        expected_cat = EmailCategory(sample.metadata["expected_category"])

        try:
            output = await self._classifier.classify(sample)
        except (ClassifierError, Exception) as exc:
            logger.error("Classification failed for %s: %s", sample.id, exc)
            # Return an error SampleScore so the run continues
            return SampleScore(
                sample_id=sample.id,
                run_id=run_id,
                expected_category=expected_cat,
                expected_summary=sample.metadata["expected_summary"],
                expected_difficulty=sample.metadata["expected_difficulty"],
                tags=sample.metadata.get("tags", []),
                predicted_category=expected_cat,  # placeholder
                predicted_summary="",
                category_match=False,
                latency_ms=0.0,
                prompt_char_count=0,
                response_char_count=0,
                parse_retries=0,
                error=str(exc),
            )

        try:
            category_match, llm_judge_score, embedding_sim = (
                await self._scoring_engine.score_sample(sample, output)
            )
        except Exception as exc:
            logger.warning("Scoring failed for %s: %s", sample.id, exc)
            category_match = output.category.value == sample.metadata["expected_category"]
            llm_judge_score = None
            embedding_sim = None

        return SampleScore(
            sample_id=sample.id,
            run_id=run_id,
            expected_category=expected_cat,
            expected_summary=sample.metadata["expected_summary"],
            expected_difficulty=sample.metadata["expected_difficulty"],
            tags=sample.metadata.get("tags", []),
            predicted_category=output.category,
            predicted_summary=output.summary,
            category_match=category_match,
            llm_judge_score=llm_judge_score,
            embedding_similarity=embedding_sim,
            latency_ms=output.latency_ms,
            prompt_char_count=output.prompt_char_count,
            response_char_count=output.response_char_count,
            parse_retries=output.parse_retries,
        )

    @property
    def storage(self) -> SQLiteStorage:
        """Expose storage so the caller can run the comparator."""
        return self._storage
