"""
Pydantic schemas for the prompt versioning system and classifier I/O contracts.

Design note: keeping input, output, and config schemas in one module makes the
eval pipeline's type surface explicit and prevents schema drift between the
classifier and the golden dataset loader.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Domain enums
# ---------------------------------------------------------------------------


class EmailCategory(StrEnum):
    """
    Closed set of categories the classifier may return.

    Using StrEnum means values are plain strings at runtime (no .value needed),
    which makes JSON serialization and LLM output comparison trivial.
    """

    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    GENERAL = "general"


class RunStatus(StrEnum):
    PASS = "pass"
    WARN = "warn"
    CRITICAL = "critical"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Prompt versioning contract
# ---------------------------------------------------------------------------


class PromptConfig(BaseModel):
    """
    Represents one versioned snapshot of a prompt.

    Loaded from a YAML file in /prompts/<version>/<feature>.yaml.
    The eval pipeline treats this as immutable once a run starts — never
    mutate a loaded config; bump the version and create a new YAML instead.
    """

    # Versioning & identity
    version: str = Field(..., description="Semantic version string, e.g. '1.0.0'")
    name: str = Field(..., description="Snake-case feature name, e.g. 'email_classifier'")
    description: str = Field(..., description="Human-readable summary of what changed")
    created_at: datetime = Field(default_factory=datetime.utcnow)

    # Model settings
    model: str = Field(..., description="Ollama model tag, e.g. 'llama3' or 'mistral'")
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, gt=0)

    # Prompt templates (Jinja2-compatible)
    system_prompt: str = Field(..., description="System-role content sent to the model")
    user_template: str = Field(
        ...,
        description=(
            "User-role template. Use {{ email_text }} as the injection point. "
            "Jinja2 syntax is supported."
        ),
    )

    # Output contract
    output_format: str = Field(
        default="json",
        description="Expected output format. Only 'json' is supported in v1.",
    )
    valid_categories: list[EmailCategory] = Field(
        default_factory=lambda: list(EmailCategory),
        description="Categories the model is allowed to emit. Used for output validation.",
    )

    @field_validator("version")
    @classmethod
    def version_must_be_semver(cls, v: str) -> str:
        parts = v.split(".")
        if len(parts) != 3 or not all(p.isdigit() for p in parts):
            raise ValueError(f"version must be semver (X.Y.Z), got '{v}'")
        return v

    @field_validator("output_format")
    @classmethod
    def output_format_must_be_json(cls, v: str) -> str:
        if v != "json":
            raise ValueError("Only 'json' output_format is supported in v1")
        return v

    @model_validator(mode="after")
    def user_template_must_contain_placeholder(self) -> PromptConfig:
        if "{{ email_text }}" not in self.user_template:
            raise ValueError("user_template must contain '{{ email_text }}' placeholder")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> PromptConfig:
        """Load and validate a PromptConfig from a YAML file."""
        resolved = Path(path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Prompt config not found: {resolved}")
        with resolved.open("r", encoding="utf-8") as fh:
            data: dict[str, Any] = yaml.safe_load(fh)
        return cls.model_validate(data)

    def render_user_message(self, email_text: str) -> str:
        """
        Render the user_template with the provided email text.

        Uses simple str.replace for safety; switch to Jinja2 if you need
        loops or conditionals in future prompt versions.
        """
        return self.user_template.replace("{{ email_text }}", email_text)


# ---------------------------------------------------------------------------
# Classifier I/O contracts
# ---------------------------------------------------------------------------


class ClassificationInput(BaseModel):
    """Single evaluation sample fed to the classifier."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    email_text: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Passthrough bag for golden dataset fields like difficulty, notes, etc.",
    )


class ClassificationOutput(BaseModel):
    """
    Structured result from one classifier call.

    Captures everything the eval engine needs: prediction, performance
    counters, and enough debugging context to reproduce failures.
    """

    input_id: str
    category: EmailCategory
    summary: str = Field(..., min_length=1)

    # Performance observability
    latency_ms: float = Field(..., ge=0.0)
    prompt_char_count: int = Field(..., ge=0, description="Approx token proxy for local models")
    response_char_count: int = Field(..., ge=0)

    # Traceability
    model: str
    prompt_version: str
    raw_response: str = Field(..., description="Unmodified LLM output for debugging")
    parse_retries: int = Field(default=0, description="How many retries were needed to parse JSON")


# ---------------------------------------------------------------------------
# Run-level metadata (used by eval engine and reporting)
# ---------------------------------------------------------------------------


class RunMetadata(BaseModel):
    """Top-level envelope written alongside every eval run's results."""

    run_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    started_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: datetime | None = None

    prompt_name: str
    prompt_version: str
    model: str

    total_samples: int = 0
    completed_samples: int = 0
    failed_samples: int = 0

    status: RunStatus = RunStatus.PASS

    def mark_complete(self, status: RunStatus) -> None:
        self.completed_at = datetime.utcnow()
        self.status = status
