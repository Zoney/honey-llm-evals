"""Tests for check system."""

from zoney_evals.checks import (
    check_json_valid,
    check_max_sentences,
    check_must_contain,
    check_must_not_contain,
    run_checks,
)
from zoney_evals.schema import CheckConfig


def test_check_json_valid():
    """Test JSON validation check."""
    # Valid JSON
    passed, errors = check_json_valid('{"key": "value"}')
    assert passed
    assert len(errors) == 0

    # Invalid JSON
    passed, errors = check_json_valid('{"key": "value"')
    assert not passed
    assert len(errors) > 0


def test_check_max_sentences():
    """Test max sentences check."""
    # Within limit
    passed, errors = check_max_sentences("First sentence. Second sentence.", 2)
    assert passed

    # Over limit
    passed, errors = check_max_sentences("First. Second. Third.", 2)
    assert not passed
    assert len(errors) > 0


def test_check_must_contain():
    """Test must contain check."""
    text = "This is a test with required text."
    passed, errors = check_must_contain(text, ["required text"])
    assert passed

    passed, errors = check_must_contain(text, ["missing text"])
    assert not passed
    assert len(errors) > 0


def test_check_must_not_contain():
    """Test must not contain check."""
    text = "This is a test."
    passed, errors = check_must_not_contain(text, ["forbidden"])
    assert passed

    passed, errors = check_must_not_contain(text, ["test"])
    assert not passed
    assert len(errors) > 0


def test_run_checks():
    """Test running all checks."""
    check_config = CheckConfig(
        json_valid=True,
        max_sentences=2,
        must_contain=["test"],
        must_not_contain=["forbidden"],
    )

    # All checks pass
    result = run_checks('{"test": "value"}', check_config)
    assert result.passed

    # Some checks fail
    result = run_checks('{"test": "value"}. This is forbidden.', check_config)
    assert not result.passed
    assert len(result.errors) > 0
