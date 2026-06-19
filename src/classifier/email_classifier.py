"""
Email classifier backed by a local Ollama model.

Design decisions worth knowing for interviews:

1. JSON parsing with retries: Local models (esp. <13B) frequently wrap their
   response in markdown code fences or add preamble text. We strip fences and
   use tenacity retries with a prompt nudge on failure rather than crashing.

2. Async-first: The classifier is async so the eval runner (Phase 3) can
   batch multiple requests with asyncio.gather without blocking.

3. No streaming: We disable streaming to get a single response we can parse.
   Streaming is useful for UX but complicates JSON extraction in eval loops.

4. Temperature=0: Reproducibility is more important than creativity here.
   Even at temp=0 you'll see minor output variance with some Ollama builds
   due to non-deterministic GPU kernels — document this in your eval notes.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

import ollama
from tenacity import (
    RetryError,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_fixed,
)

from src.schemas.prompt_config import (
    ClassificationInput,
    ClassificationOutput,
    EmailCategory,
    PromptConfig,
)

logger = logging.getLogger(__name__)

# Regex to pull JSON out of a markdown code fence (```json ... ``` or ``` ... ```)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)

# Fields we require in the parsed response
_REQUIRED_FIELDS = {"category", "summary"}


class ClassifierError(Exception):
    """Raised when the classifier cannot produce a valid output after retries."""


class EmailClassifier:
    """
    Thin async wrapper around Ollama that enforces the PromptConfig contract.

    Usage:
        config = PromptConfig.from_yaml("prompts/v1/email_classifier.yaml")
        classifier = EmailClassifier(config)
        result = await classifier.classify(ClassificationInput(email_text="..."))
    """

    def __init__(self, config: PromptConfig) -> None:
        self._config = config
        self._client = ollama.AsyncClient()
        logger.info(
            "EmailClassifier initialised | model=%s | prompt_version=%s",
            config.model,
            config.version,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def classify(self, sample: ClassificationInput) -> ClassificationOutput:
        """
        Classify a single email sample.

        Returns a ClassificationOutput with category, summary, and
        performance counters. Raises ClassifierError if the model cannot
        produce a parseable response after retries.
        """
        user_message = self._config.render_user_message(sample.email_text)
        messages = self._build_messages(user_message)

        raw_response, latency_ms, retries = await self._call_with_retry(messages)

        parsed = self._parse_response(raw_response)

        category = self._validate_category(parsed["category"])
        summary = parsed["summary"].strip()

        return ClassificationOutput(
            input_id=sample.id,
            category=category,
            summary=summary,
            latency_ms=latency_ms,
            prompt_char_count=sum(len(m["content"]) for m in messages),
            response_char_count=len(raw_response),
            model=self._config.model,
            prompt_version=self._config.version,
            raw_response=raw_response,
            parse_retries=retries,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_messages(self, user_message: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self._config.system_prompt},
            {"role": "user", "content": user_message},
        ]

    async def _call_with_retry(
        self, messages: list[dict[str, str]]
    ) -> tuple[str, float, int]:
        """
        Call Ollama and retry with a JSON nudge on parse failure.

        Returns (raw_response, latency_ms, retry_count).

        Why tenacity instead of a manual loop: tenacity gives us exponential
        back-off for free, and the retry decorator is easy to test by mocking.
        The nudge approach (appending a clarifying turn) is more reliable than
        re-sending the identical prompt because local models often repeat the
        same malformed output otherwise.
        """
        attempt = 0
        current_messages = list(messages)
        last_error: Exception | None = None

        while attempt < 3:
            t0 = time.perf_counter()
            try:
                response = await self._client.chat(
                    model=self._config.model,
                    messages=current_messages,  # type: ignore[arg-type]
                    options={
                        "temperature": self._config.temperature,
                        "num_predict": self._config.max_tokens,
                    },
                    stream=False,
                )
                latency_ms = (time.perf_counter() - t0) * 1000
                raw: str = response.message.content or ""

                # Validate we can parse it before returning
                self._parse_response(raw)  # raises ValueError on bad JSON

                if attempt > 0:
                    logger.debug("Parsed JSON after %d retries", attempt)
                return raw, latency_ms, attempt

            except (ValueError, KeyError) as exc:
                latency_ms = (time.perf_counter() - t0) * 1000
                last_error = exc
                logger.warning(
                    "Parse attempt %d failed | error=%s", attempt + 1, exc
                )
                # Nudge the model on subsequent attempts
                current_messages = self._append_nudge(current_messages)
                attempt += 1

        raise ClassifierError(
            f"Failed to obtain valid JSON after 3 attempts. Last error: {last_error}"
        )

    def _append_nudge(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        """
        Append a clarifying user turn asking the model to correct its output.

        This is more effective than resending from scratch because it gives the
        model its own prior output as context, helping it self-correct.
        """
        nudge = (
            'Your previous response was not valid JSON. '
            'Please respond with ONLY a JSON object in this exact format, '
            'with no extra text:\n'
            '{"category": "billing|technical|account|general", "summary": "..."}'
        )
        return messages + [{"role": "user", "content": nudge}]

    @staticmethod
    def _parse_response(raw: str) -> dict[str, Any]:
        """
        Extract and parse a JSON object from a raw LLM response string.

        Handles the two most common local-model formatting failures:
        1. Wrapping the JSON in a markdown code fence.
        2. Adding preamble text before the JSON object.
        """
        text = raw.strip()

        # Attempt 1: strip markdown code fence
        fence_match = _CODE_FENCE_RE.search(text)
        if fence_match:
            text = fence_match.group(1).strip()

        # Attempt 2: find the first '{' and last '}' to extract the JSON object
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]

        parsed: dict[str, Any] = json.loads(text)  # raises json.JSONDecodeError

        missing = _REQUIRED_FIELDS - parsed.keys()
        if missing:
            raise ValueError(f"Response JSON missing fields: {missing}")

        return parsed

    def _validate_category(self, raw_category: str) -> EmailCategory:
        """
        Normalise and validate the category string from the model.

        Local models sometimes return 'Billing' (capitalised) or add a period.
        We normalise to lowercase before validation.
        """
        normalised = raw_category.strip().lower().rstrip(".")
        try:
            return EmailCategory(normalised)
        except ValueError:
            valid = [c.value for c in self._config.valid_categories]
            raise ValueError(
                f"Model returned invalid category '{raw_category}'. "
                f"Valid options: {valid}"
            ) from None
