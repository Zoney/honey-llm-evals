"""Tests for suite loading."""

from pathlib import Path

import pytest

from zoney_evals.config import load_suite_config
from zoney_evals.schema import SuiteConfig


def test_load_suite_config():
    """Test loading a suite configuration."""
    suite_path = Path("suites/norwegian_smoke.yaml")
    if not suite_path.exists():
        pytest.skip("Suite file not found")

    config = load_suite_config(suite_path)
    assert isinstance(config, SuiteConfig)
    assert config.suite_id == "norwegian_smoke"
    assert len(config.cases) > 0


def test_suite_config_validation():
    """Test that suite config validation works."""
    suite_path = Path("suites/norwegian_smoke.yaml")
    if not suite_path.exists():
        pytest.skip("Suite file not found")

    config = load_suite_config(suite_path)
    # Check that all cases have required fields
    for case in config.cases:
        assert case.id
        assert case.messages
        assert len(case.messages) > 0
