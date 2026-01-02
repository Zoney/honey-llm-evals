"""Pydantic models for configuration and results."""

from typing import Any

from pydantic import BaseModel, Field


class GenerationConfig(BaseModel):
    """Generation parameters for model inference."""

    max_new_tokens: int = 512
    do_sample: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = 42


class ModelConfig(BaseModel):
    """Model configuration from YAML file."""

    alias: str
    provider: str = "hf_transformers"
    runner: str
    model_id: str
    revision: str = "main"
    device: str = "auto"
    dtype: str = "auto"
    generation: GenerationConfig = Field(default_factory=GenerationConfig)


class Message(BaseModel):
    """A single message in a conversation."""

    role: str
    content: str


class CheckConfig(BaseModel):
    """Check configuration for test cases."""

    json_valid: bool | None = None
    max_sentences: int | None = None
    must_contain: list[str] | None = None
    must_not_contain: list[str] | None = None


class TestCase(BaseModel):
    """A single test case in a suite."""

    id: str
    tags: list[str] = Field(default_factory=list)
    messages: list[Message]
    checks: CheckConfig | None = None


class SuiteConfig(BaseModel):
    """Suite configuration from YAML file."""

    suite_id: str
    version: str
    description: str
    cases: list[TestCase]


class CheckResult(BaseModel):
    """Result of running checks on output."""

    passed: bool
    errors: list[str] = Field(default_factory=list)


class RunResult(BaseModel):
    """Result of running a single test case."""

    model_alias: str
    model_id: str
    suite_id: str
    case_id: str
    prompt_messages: list[Message]
    output_text: str
    token_count_input: int | None = None
    token_count_output: int | None = None
    runtime_seconds: float
    check_results: CheckResult | None = None
    generation_config: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class RunMetadata(BaseModel):
    """Metadata for a complete evaluation run."""

    timestamp: str
    models: list[dict[str, Any]]
    suite: dict[str, Any]
    platform: str
    device_used: str
    torch_version: str
    transformers_version: str
    resolved_revisions: dict[str, str] = Field(default_factory=dict)
