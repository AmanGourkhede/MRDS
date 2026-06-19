"""
Unit tests for the PromptConfig schemas.

These tests do NOT call Ollama — they validate schema validation logic only.
Run with:  pytest tests/test_schemas.py -v
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from src.schemas import PromptConfig, EmailCategory
from src.classifier.email_classifier import EmailClassifier


# ------------------------------------------------------------------
# PromptConfig validation
# ------------------------------------------------------------------


def _minimal_config(**overrides) -> dict:
    base = {
        "version": "1.0.0",
        "name": "email_classifier",
        "description": "Test config",
        "model": "llama3",
        "temperature": 0.0,
        "max_tokens": 256,
        "system_prompt": "You are a classifier.",
        "user_template": "Classify: {{ email_text }}",
        "output_format": "json",
    }
    return {**base, **overrides}


def test_prompt_config_valid():
    cfg = PromptConfig(**_minimal_config())
    assert cfg.version == "1.0.0"
    assert cfg.model == "llama3"


def test_version_must_be_semver():
    with pytest.raises(ValueError, match="semver"):
        PromptConfig(**_minimal_config(version="v1"))


def test_user_template_must_have_placeholder():
    with pytest.raises(ValueError, match="placeholder"):
        PromptConfig(**_minimal_config(user_template="Classify this email."))


def test_output_format_must_be_json():
    with pytest.raises(ValueError, match="json"):
        PromptConfig(**_minimal_config(output_format="text"))


def test_from_yaml_loads_correctly(tmp_path: Path):
    yaml_content = textwrap.dedent("""
        version: "1.0.0"
        name: "email_classifier"
        description: "Test"
        model: "llama3"
        temperature: 0.0
        max_tokens: 256
        output_format: "json"
        system_prompt: "You are a classifier."
        user_template: "Classify: {{ email_text }}"
    """)
    yaml_file = tmp_path / "test.yaml"
    yaml_file.write_text(yaml_content)

    cfg = PromptConfig.from_yaml(yaml_file)
    assert cfg.name == "email_classifier"


def test_render_user_message():
    cfg = PromptConfig(**_minimal_config())
    rendered = cfg.render_user_message("My invoice is wrong.")
    assert "My invoice is wrong." in rendered
    assert "{{ email_text }}" not in rendered


# ------------------------------------------------------------------
# EmailCategory
# ------------------------------------------------------------------


def test_email_category_values():
    assert EmailCategory("billing") == EmailCategory.BILLING
    assert str(EmailCategory.TECHNICAL) == "technical"


# ------------------------------------------------------------------
# JSON parsing logic (no Ollama needed)
# ------------------------------------------------------------------


def test_parse_clean_json():
    raw = '{"category": "billing", "summary": "Customer was double charged."}'
    result = EmailClassifier._parse_response(raw)
    assert result["category"] == "billing"


def test_parse_json_with_code_fence():
    raw = '```json\n{"category": "technical", "summary": "API is returning errors."}\n```'
    result = EmailClassifier._parse_response(raw)
    assert result["category"] == "technical"


def test_parse_json_with_preamble():
    raw = 'Sure! Here is the JSON:\n{"category": "account", "summary": "Password reset issue."}'
    result = EmailClassifier._parse_response(raw)
    assert result["category"] == "account"


def test_parse_raises_on_missing_field():
    with pytest.raises((ValueError, KeyError)):
        EmailClassifier._parse_response('{"category": "billing"}')


def test_parse_raises_on_invalid_json():
    with pytest.raises(Exception):
        EmailClassifier._parse_response("This is not JSON at all.")
