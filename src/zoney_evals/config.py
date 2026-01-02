"""Configuration loading and file listing utilities."""

from pathlib import Path

import yaml

from zoney_evals.schema import ModelConfig, SuiteConfig


def load_model_config(path: str | Path) -> ModelConfig:
    """
    Load and validate a model configuration from YAML.

    Args:
        path: Path to the model YAML file

    Returns:
        Validated ModelConfig instance

    Raises:
        FileNotFoundError: If the file doesn't exist
        yaml.YAMLError: If the YAML is invalid
        pydantic.ValidationError: If the config doesn't match the schema
    """
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return ModelConfig(**data)


def load_suite_config(path: str | Path) -> SuiteConfig:
    """
    Load and validate a suite configuration from YAML.

    Args:
        path: Path to the suite YAML file

    Returns:
        Validated SuiteConfig instance

    Raises:
        FileNotFoundError: If the file doesn't exist
        yaml.YAMLError: If the YAML is invalid
        pydantic.ValidationError: If the config doesn't match the schema
    """
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return SuiteConfig(**data)


def list_model_files() -> list[Path]:
    """
    List all model YAML files in the models/ directory.

    Returns:
        List of paths to model YAML files
    """
    models_dir = Path("models")
    if not models_dir.exists():
        return []
    return sorted(models_dir.glob("*.yaml"))


def list_suite_files() -> list[Path]:
    """
    List all suite YAML files in the suites/ directory.

    Returns:
        List of paths to suite YAML files
    """
    suites_dir = Path("suites")
    if not suites_dir.exists():
        return []
    return sorted(suites_dir.glob("*.yaml"))
