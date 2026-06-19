"""
Unit tests for GoldenDataset schema validation and DatasetLoader.
No Ollama dependency — pure data-layer tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.schemas.golden_dataset import DifficultyLevel, GoldenDataset, GoldenSample
from src.schemas.prompt_config import EmailCategory
from src.data.dataset_loader import DatasetLoader

DATASET_PATH = Path("data/golden_dataset/email_classifier_v1.json")


# ------------------------------------------------------------------
# Dataset file integrity
# ------------------------------------------------------------------


def test_dataset_loads_without_error():
    dataset = GoldenDataset.from_json(DATASET_PATH)
    assert len(dataset.samples) == 60


def test_all_ids_are_unique():
    dataset = GoldenDataset.from_json(DATASET_PATH)
    ids = [s.id for s in dataset.samples]
    assert len(ids) == len(set(ids))


def test_category_balance():
    dataset = GoldenDataset.from_json(DATASET_PATH)
    stats = dataset.summary_stats()
    for cat in EmailCategory:
        assert stats["by_category"].get(cat.value, 0) == 15, (
            f"Expected 15 samples for category '{cat}', "
            f"got {stats['by_category'].get(cat.value, 0)}"
        )


def test_all_samples_have_valid_categories():
    dataset = GoldenDataset.from_json(DATASET_PATH)
    valid = set(EmailCategory)
    for sample in dataset.samples:
        assert sample.expected_category in valid


def test_all_samples_have_expected_summary():
    dataset = GoldenDataset.from_json(DATASET_PATH)
    for sample in dataset.samples:
        assert len(sample.expected_summary) > 10, f"Summary too short for id={sample.id}"


def test_duplicate_id_raises():
    dataset = GoldenDataset.from_json(DATASET_PATH)
    raw = dataset.model_dump()
    raw["samples"].append(raw["samples"][0])  # duplicate the first sample
    with pytest.raises(ValueError, match="Duplicate"):
        GoldenDataset.model_validate(raw)


# ------------------------------------------------------------------
# GoldenDataset filter methods
# ------------------------------------------------------------------


def test_filter_by_difficulty():
    dataset = GoldenDataset.from_json(DATASET_PATH)
    hard = dataset.filter_by_difficulty(DifficultyLevel.HARD)
    assert len(hard) == 5
    assert all(s.expected_difficulty == DifficultyLevel.HARD for s in hard)


def test_filter_by_category():
    dataset = GoldenDataset.from_json(DATASET_PATH)
    billing = dataset.filter_by_category(EmailCategory.BILLING)
    assert len(billing) == 15


def test_filter_by_tag():
    dataset = GoldenDataset.from_json(DATASET_PATH)
    typo_samples = dataset.filter_by_tag("typos")
    assert len(typo_samples) >= 3
    assert all("typos" in s.tags for s in typo_samples)


# ------------------------------------------------------------------
# DatasetLoader
# ------------------------------------------------------------------


def test_loader_from_json():
    loader = DatasetLoader.from_json(DATASET_PATH)
    assert loader.dataset.version == "1.0.0"


def test_loader_as_classifier_inputs_all():
    loader = DatasetLoader.from_json(DATASET_PATH)
    inputs = loader.as_classifier_inputs()
    assert len(inputs) == 60


def test_loader_metadata_preserved():
    loader = DatasetLoader.from_json(DATASET_PATH)
    inputs = loader.as_classifier_inputs()
    for inp in inputs:
        assert "expected_category" in inp.metadata
        assert "expected_summary" in inp.metadata
        assert "expected_difficulty" in inp.metadata
        assert "tags" in inp.metadata


def test_loader_filter_difficulty():
    loader = DatasetLoader.from_json(DATASET_PATH)
    inputs = loader.as_classifier_inputs(difficulty=DifficultyLevel.EASY)
    assert len(inputs) == 40


def test_loader_filter_category():
    loader = DatasetLoader.from_json(DATASET_PATH)
    inputs = loader.as_classifier_inputs(category=EmailCategory.TECHNICAL)
    assert len(inputs) == 15


def test_loader_filter_tag():
    loader = DatasetLoader.from_json(DATASET_PATH)
    inputs = loader.as_classifier_inputs(tag="multilingual")
    assert len(inputs) >= 3


def test_loader_filter_limit():
    loader = DatasetLoader.from_json(DATASET_PATH)
    inputs = loader.as_classifier_inputs(limit=10)
    assert len(inputs) == 10


def test_loader_filters_compose():
    loader = DatasetLoader.from_json(DATASET_PATH)
    inputs = loader.as_classifier_inputs(
        difficulty=DifficultyLevel.MEDIUM,
        category=EmailCategory.BILLING,
    )
    assert all(
        inp.metadata["expected_difficulty"] == "medium"
        and inp.metadata["expected_category"] == "billing"
        for inp in inputs
    )


def test_loader_input_ids_match_sample_ids():
    loader = DatasetLoader.from_json(DATASET_PATH)
    inputs = loader.as_classifier_inputs()
    dataset_ids = {s.id for s in loader.dataset.samples}
    input_ids = {inp.id for inp in inputs}
    assert input_ids == dataset_ids
