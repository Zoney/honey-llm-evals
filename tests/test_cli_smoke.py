"""Smoke tests for CLI commands."""

from typer.testing import CliRunner

from zoney_evals.cli import app

runner = CliRunner()


def test_list_models():
    """Test list-models command."""
    result = runner.invoke(app, ["list-models"])
    assert result.exit_code == 0
    # Should list at least the example models
    assert (
        "borealis" in result.stdout.lower()
        or "gemma" in result.stdout.lower()
        or "qwen" in result.stdout.lower()
    )


def test_list_suites():
    """Test list-suites command."""
    result = runner.invoke(app, ["list-suites"])
    assert result.exit_code == 0
    # Should list at least the norwegian_smoke suite
    assert "norwegian" in result.stdout.lower() or "smoke" in result.stdout.lower()


def test_help():
    """Test help command."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "list-models" in result.stdout
    assert "list-suites" in result.stdout
    assert "run" in result.stdout
