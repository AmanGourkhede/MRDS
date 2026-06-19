"""
Pydantic schemas for the golden evaluation dataset.

Design notes:
- Each GoldenSample has a stable UUID that never changes across dataset versions.
  This lets the eval comparator track per-sample regression history over time.
- expected_summary is a human-written reference, NOT the ground truth label.
  The eval engine uses it for embedding similarity, not exact string match.
- tags drive filtered eval runs (e.g. "run only edge cases before a release").
"""

from __future__ import annotations

import json
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from src.schemas.prompt_config import EmailCategory


class DifficultyLevel(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class GoldenSample(BaseModel):
    """One labelled test case in the golden dataset."""

    id: str = Field(..., description="Stable UUID — never regenerate after first commit")
    dataset_version: str = Field(..., description="Semver of the dataset file, e.g. '1.0.0'")

    email_text: str = Field(..., min_length=1)
    expected_category: EmailCategory
    expected_summary: str = Field(
        ...,
        description=(
            "Human-written reference summary used for embedding similarity scoring. "
            "One sentence, ≤30 words."
        ),
    )

    expected_difficulty: DifficultyLevel
    tags: list[str] = Field(
        default_factory=list,
        description=(
            "Searchable labels: typos, sarcasm, multilingual, ambiguous, "
            "mixed_intent, short, long, formal, aggressive, edge_case"
        ),
    )
    notes: str = Field(
        default="",
        description="Curator notes — why this case is interesting or tricky",
    )
    created_at: datetime = Field(default_factory=datetime.utcnow)

    @field_validator("expected_summary")
    @classmethod
    def summary_must_be_one_sentence(cls, v: str) -> str:
        stripped = v.strip()
        sentences = [s for s in stripped.split(".") if s.strip()]
        if len(sentences) > 2:
            raise ValueError("expected_summary must be a single sentence (≤ 2 clauses)")
        return stripped

    @field_validator("tags")
    @classmethod
    def tags_must_be_lowercase(cls, v: list[str]) -> list[str]:
        return [t.lower().strip() for t in v]


class GoldenDataset(BaseModel):
    """Top-level wrapper for a versioned dataset file."""

    version: str
    feature: str = Field(..., description="Feature name this dataset targets")
    description: str
    created_at: datetime
    samples: list[GoldenSample]

    @field_validator("samples")
    @classmethod
    def ids_must_be_unique(cls, v: list[GoldenSample]) -> list[GoldenSample]:
        seen: set[str] = set()
        for sample in v:
            if sample.id in seen:
                raise ValueError(f"Duplicate sample id: {sample.id}")
            seen.add(sample.id)
        return v

    @classmethod
    def from_json(cls, path: str | Path) -> GoldenDataset:
        resolved = Path(path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Dataset not found: {resolved}")
        with resolved.open("r", encoding="utf-8") as fh:
            data: dict[str, Any] = json.load(fh)
        return cls.model_validate(data)

    def filter_by_difficulty(self, level: DifficultyLevel) -> list[GoldenSample]:
        return [s for s in self.samples if s.expected_difficulty == level]

    def filter_by_tag(self, tag: str) -> list[GoldenSample]:
        return [s for s in self.samples if tag.lower() in s.tags]

    def filter_by_category(self, category: EmailCategory) -> list[GoldenSample]:
        return [s for s in self.samples if s.expected_category == category]

    def summary_stats(self) -> dict[str, Any]:
        from collections import Counter
        return {
            "total": len(self.samples),
            "by_category": dict(Counter(s.expected_category for s in self.samples)),
            "by_difficulty": dict(Counter(s.expected_difficulty for s in self.samples)),
            "unique_tags": sorted({t for s in self.samples for t in s.tags}),
        }
