"""
Multi-dimensional scoring engine.

Three scoring signals per sample:
  1. category_match     — binary exact match (0 or 1)
  2. llm_judge_score    — Ollama model rates summary quality 1-5
  3. embedding_similarity — cosine similarity between summary embeddings

Design notes:
- Embedding model is loaded once at construction time and reused across all
  samples. sentence-transformers downloads the model on first use (~80 MB for
  all-MiniLM-L6-v2 — expect a one-time delay).
- LLM judge calls run async through the same Ollama client used by the
  classifier, so they respect the same semaphore in the runner.
- Both signals are optional via ScoringConfig — disable them to speed up
  CI smoke tests or when Ollama isn't available.
"""

from __future__ import annotations

import asyncio
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import ollama
from pydantic import BaseModel, Field

from src.schemas.prompt_config import ClassificationInput, ClassificationOutput, EmailCategory

logger = logging.getLogger(__name__)

# Regex to extract the first digit 1-5 from an LLM judge response.
# Local models sometimes wrap the number in prose ("I would rate this a 4 out of 5").
_JUDGE_SCORE_RE = re.compile(r"\b([1-5])\b")

_JUDGE_SYSTEM_PROMPT = """\
You are an expert evaluator. You will be shown:
  1. A customer email
  2. A reference summary (written by a human)
  3. A model-generated summary

Rate the model-generated summary on a scale of 1 to 5:
  5 - Excellent: captures the key issue accurately and concisely
  4 - Good: mostly accurate, minor omissions
  3 - Acceptable: partially captures the issue
  2 - Poor: misses important details or is misleading
  1 - Fail: wrong, empty, or completely off-topic

Respond with ONLY a single digit (1, 2, 3, 4, or 5). No explanation."""

_JUDGE_USER_TEMPLATE = """\
Customer Email:
{email_text}

Reference Summary:
{reference_summary}

Model Summary:
{predicted_summary}

Score (1-5):"""


class ScoringConfig(BaseModel):
    """Runtime configuration for the scoring engine."""

    # LLM judge settings
    enable_llm_judge: bool = True
    judge_model: str = Field(default="llama3", description="Ollama model used as judge")
    judge_temperature: float = 0.0
    judge_max_tokens: int = 8  # We only need one digit

    # Embedding settings
    enable_embeddings: bool = True
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="sentence-transformers model name. ~80 MB download on first use.",
    )

    # Thread pool size for CPU-bound embedding inference
    embedding_threads: int = 2


class ScoringEngine:
    """
    Scores a (ClassificationInput, ClassificationOutput) pair across all
    configured dimensions.

    Instantiate once per eval run and call score_sample() per sample.
    """

    def __init__(self, config: ScoringConfig) -> None:
        self._config = config
        self._ollama_client = ollama.AsyncClient()
        self._executor = ThreadPoolExecutor(max_workers=config.embedding_threads)

        # Lazy-load the embedding model only if enabled, to avoid startup cost
        # when running in category-only mode.
        self._embedding_model = None
        if config.enable_embeddings:
            self._embedding_model = self._load_embedding_model(config.embedding_model)

        logger.info(
            "ScoringEngine ready | judge=%s | embeddings=%s",
            config.judge_model if config.enable_llm_judge else "disabled",
            config.embedding_model if config.enable_embeddings else "disabled",
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def score_sample(
        self,
        inp: ClassificationInput,
        out: ClassificationOutput,
    ) -> tuple[bool, float | None, float | None]:
        """
        Score one sample. Returns (category_match, llm_judge_score, embedding_sim).

        Runs LLM judge and embedding scoring concurrently where both are enabled.
        """
        expected_category = inp.metadata["expected_category"]
        expected_summary: str = inp.metadata["expected_summary"]

        category_match = out.category.value == expected_category

        # Run both async scoring paths concurrently
        judge_task = None
        embed_task = None

        if self._config.enable_llm_judge:
            judge_task = asyncio.create_task(
                self._llm_judge(inp.email_text, expected_summary, out.summary)
            )
        if self._config.enable_embeddings and self._embedding_model is not None:
            embed_task = asyncio.create_task(
                self._embedding_similarity_async(expected_summary, out.summary)
            )

        llm_judge_score: float | None = None
        embedding_sim: float | None = None

        if judge_task is not None:
            try:
                llm_judge_score = await judge_task
            except Exception as exc:
                logger.warning("LLM judge failed for sample %s: %s", inp.id, exc)

        if embed_task is not None:
            try:
                embedding_sim = await embed_task
            except Exception as exc:
                logger.warning("Embedding scoring failed for sample %s: %s", inp.id, exc)

        return category_match, llm_judge_score, embedding_sim

    # ------------------------------------------------------------------
    # LLM judge
    # ------------------------------------------------------------------

    async def _llm_judge(
        self,
        email_text: str,
        reference_summary: str,
        predicted_summary: str,
    ) -> float | None:
        """Ask the judge model to rate the predicted summary 1-5."""
        user_message = _JUDGE_USER_TEMPLATE.format(
            email_text=email_text,
            reference_summary=reference_summary,
            predicted_summary=predicted_summary,
        )
        response = await self._ollama_client.chat(
            model=self._config.judge_model,
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            options={
                "temperature": self._config.judge_temperature,
                "num_predict": self._config.judge_max_tokens,
            },
            stream=False,
        )
        raw: str = response.message.content or ""
        return self._parse_judge_score(raw)

    @staticmethod
    def _parse_judge_score(raw: str) -> float | None:
        """Extract the first 1-5 digit from the judge's response."""
        match = _JUDGE_SCORE_RE.search(raw.strip())
        if match:
            return float(match.group(1))
        logger.warning("Could not parse judge score from: %r", raw[:50])
        return None

    # ------------------------------------------------------------------
    # Embedding similarity
    # ------------------------------------------------------------------

    async def _embedding_similarity_async(
        self, text_a: str, text_b: str
    ) -> float:
        """Run synchronous embedding inference in a thread pool."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            self._cosine_similarity,
            text_a,
            text_b,
        )

    def _cosine_similarity(self, text_a: str, text_b: str) -> float:
        """Compute cosine similarity between two text embeddings."""
        import numpy as np

        model = self._embedding_model
        # encode() is thread-safe in sentence-transformers
        embeddings = model.encode([text_a, text_b], normalize_embeddings=True)
        # With L2-normalised vectors, dot product == cosine similarity
        similarity: float = float(np.dot(embeddings[0], embeddings[1]))
        # Clamp to [0, 1] to handle floating-point edge cases
        return max(0.0, min(1.0, similarity))

    @staticmethod
    @lru_cache(maxsize=1)
    def _load_embedding_model(model_name: str):
        """
        Load sentence-transformers model once and cache it.

        lru_cache(maxsize=1) means the model is only loaded once per process,
        even if multiple ScoringEngine instances are created.
        """
        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s (may download ~80 MB on first use)", model_name)
            return SentenceTransformer(model_name)
        except ImportError:
            logger.error(
                "sentence-transformers not installed. "
                "Run: pip install sentence-transformers"
            )
            return None

    def shutdown(self) -> None:
        """Release thread pool. Call after the eval run completes."""
        self._executor.shutdown(wait=False)
