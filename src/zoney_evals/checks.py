"""Check system for validating test outputs."""

import json
import re

from zoney_evals.schema import CheckConfig, CheckResult


def check_json_valid(text: str) -> tuple[bool, list[str]]:
    """
    Check if text is valid JSON.

    Args:
        text: Text to validate

    Returns:
        Tuple of (is_valid, list of errors)
    """
    try:
        json.loads(text)
        return True, []
    except json.JSONDecodeError as e:
        return False, [f"Invalid JSON: {str(e)}"]


def check_max_sentences(text: str, max_sentences: int) -> tuple[bool, list[str]]:
    """
    Check if text has at most max_sentences sentences.

    Args:
        text: Text to check
        max_sentences: Maximum number of sentences allowed

    Returns:
        Tuple of (passed, list of errors)
    """
    # Simple sentence detection: split on . ! ? followed by space or end of string
    sentences = re.split(r"[.!?]+(?:\s+|$)", text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    count = len(sentences)
    if count > max_sentences:
        return False, [f"Expected at most {max_sentences} sentences, got {count}"]
    return True, []


def check_must_contain(text: str, required: list[str]) -> tuple[bool, list[str]]:
    """
    Check if text contains all required substrings.

    Args:
        text: Text to check
        required: List of required substrings

    Returns:
        Tuple of (passed, list of errors)
    """
    errors = []
    for substring in required:
        if substring not in text:
            errors.append(f"Missing required substring: '{substring}'")
    return len(errors) == 0, errors


def check_must_not_contain(text: str, forbidden: list[str]) -> tuple[bool, list[str]]:
    """
    Check if text does not contain any forbidden substrings.

    Args:
        text: Text to check
        forbidden: List of forbidden substrings

    Returns:
        Tuple of (passed, list of errors)
    """
    errors = []
    for substring in forbidden:
        if substring in text:
            errors.append(f"Contains forbidden substring: '{substring}'")
    return len(errors) == 0, errors


def run_checks(output: str, check_config: CheckConfig | None) -> CheckResult:
    """
    Run all checks specified in the check configuration.

    Args:
        output: The output text to check
        check_config: Configuration for which checks to run

    Returns:
        CheckResult with pass/fail status and any errors
    """
    if check_config is None:
        return CheckResult(passed=True, errors=[])

    all_errors: list[str] = []
    all_passed = True

    if check_config.json_valid is True:
        passed, errors = check_json_valid(output)
        if not passed:
            all_passed = False
            all_errors.extend(errors)

    if check_config.max_sentences is not None:
        passed, errors = check_max_sentences(output, check_config.max_sentences)
        if not passed:
            all_passed = False
            all_errors.extend(errors)

    if check_config.must_contain:
        passed, errors = check_must_contain(output, check_config.must_contain)
        if not passed:
            all_passed = False
            all_errors.extend(errors)

    if check_config.must_not_contain:
        passed, errors = check_must_not_contain(output, check_config.must_not_contain)
        if not passed:
            all_passed = False
            all_errors.extend(errors)

    return CheckResult(passed=all_passed, errors=all_errors)
