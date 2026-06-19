"""
Dataset loader: validates, filters, and converts golden samples to classifier inputs.

Keeping the loader separate from the schema means the eval runner can swap in
a different dataset (e.g. a domain-specific subset) without touching business logic.
"""

from __future__ import annotations

import logging
from pathlib import Path

from src.schemas.golden_dataset import DifficultyLevel, GoldenDataset, GoldenSample
from src.schemas.prompt_config import ClassificationInput, EmailCategory

logger = logging.getLogger(__name__)


class DatasetLoader:
    """
    Loads and optionally filters a GoldenDataset, then converts samples
    into ClassificationInput objects ready for the eval runner.
    """

    def __init__(self, dataset: GoldenDataset) -> None:
        self._dataset = dataset
        logger.info(
            "DatasetLoader ready | feature=%s | version=%s | samples=%d",
            dataset.feature,
            dataset.version,
            len(dataset.samples),
        )

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_json(cls, path: str | Path) -> DatasetLoader:
        dataset = GoldenDataset.from_json(path)
        return cls(dataset)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def dataset(self) -> GoldenDataset:
        return self._dataset

    def all_samples(self) -> list[GoldenSample]:
        return list(self._dataset.samples)

    def as_classifier_inputs(
        self,
        *,
        difficulty: DifficultyLevel | None = None,
        category: EmailCategory | None = None,
        tag: str | None = None,
        limit: int | None = None,
    ) -> list[ClassificationInput]:
        """
        Return ClassificationInput objects ready for the classifier.

        All filter parameters are optional and composable (AND logic).
        Metadata from the golden sample is preserved in ClassificationInput.metadata
        so the eval engine can recover ground-truth labels after prediction.

        Args:
            difficulty: Filter to a single difficulty tier.
            category:   Filter to a specific expected category.
            tag:        Filter to samples that include this tag.
            limit:      Cap total number of samples returned (useful for smoke tests).
        """
        samples = list(self._dataset.samples)

        if difficulty is not None:
            samples = [s for s in samples if s.expected_difficulty == difficulty]
        if category is not None:
            samples = [s for s in samples if s.expected_category == category]
        if tag is not None:
            tag_lower = tag.lower()
            samples = [s for s in samples if tag_lower in s.tags]
        if limit is not None:
            samples = samples[:limit]

        logger.debug("DatasetLoader returning %d samples after filtering", len(samples))

        return [self._to_input(s) for s in samples]

    def print_stats(self) -> None:
        """Log a human-readable breakdown of the dataset to stdout."""
        stats = self._dataset.summary_stats()
        print(f"\n--- Dataset: {self._dataset.feature} v{self._dataset.version} ---")
        print(f"  Total samples : {stats['total']}")
        print(f"  By category   : {stats['by_category']}")
        print(f"  By difficulty : {stats['by_difficulty']}")
        print(f"  Tags present  : {', '.join(stats['unique_tags'])}\n")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _to_input(sample: GoldenSample) -> ClassificationInput:
        """
        Convert a GoldenSample to a ClassificationInput.

        We store ground-truth labels in .metadata so the eval engine can
        access them after prediction without coupling the classifier to the
        golden dataset schema.
        """
        return ClassificationInput(
            id=sample.id,
            email_text=sample.email_text,
            metadata={
                "expected_category": sample.expected_category.value,
                "expected_summary": sample.expected_summary,
                "expected_difficulty": sample.expected_difficulty.value,
                "tags": sample.tags,
                "notes": sample.notes,
                "dataset_version": sample.dataset_version,
            },
        )
