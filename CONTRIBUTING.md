# Contributing to zoney-llm-evals

Thank you for your interest in contributing to zoney-llm-evals! This document provides guidelines and instructions for contributing.

## Development Setup

1. **Clone the repository:**
   ```bash
   git clone git@github.com:Zoney/zoney-llm-evals.git
   cd zoney-llm-evals
   ```

2. **Install uv** (if not already installed):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

3. **Install dependencies:**
   ```bash
   uv sync --dev
   ```

4. **Set up pre-commit hooks:**
   ```bash
   uv run pre-commit install
   ```

5. **Set up environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env and add your HF_TOKEN
   ```

## How to Add a Model File

1. Create a new YAML file in the `models/` directory
2. Use the following structure:
   ```yaml
   alias: my-model-name
   provider: hf_transformers
   runner: hf_causal_lm  # or hf_gemma3_conditional
   model_id: org/model-name
   revision: main  # or specific commit SHA
   device: auto
   dtype: auto
   generation:
     max_new_tokens: 512
     do_sample: false
     temperature: 0.0
     top_p: 1.0
     seed: 42
   ```

3. Test your model configuration:
   ```bash
   uv run zoney-evals list-models
   ```

## How to Add a Suite

1. Create a new YAML file in the `suites/` directory
2. Use the following structure:
   ```yaml
   suite_id: my_suite
   version: 0.1.0
   description: "Description of what this suite tests"
   cases:
     - id: test_case_1
       tags: [tag1, tag2]
       messages:
         - role: system
           content: "System prompt"
         - role: user
           content: "User prompt"
       checks:
         json_valid: true
         max_sentences: 2
         must_contain: ["required text"]
         must_not_contain: ["forbidden text"]
   ```

3. Test your suite:
   ```bash
   uv run zoney-evals list-suites
   ```

## How to Add a New External Eval Framework Adapter

1. Create a new adapter file in `src/zoney_evals/external/` (e.g., `my_framework.py`)
2. Implement the adapter class with:
   - `list_suites()`: Return list of suite IDs
   - `get_suite_path(suite_id)`: Return path to suite file
   - `load_suite(suite_id)`: Load and convert to `SuiteConfig`
3. Register the adapter in `src/zoney_evals/external/manager.py`:
   - Add repository URL and path to `REPOSITORIES` dict
   - Import and reference the adapter class
4. Test the integration:
   ```bash
   uv run zoney-evals sync-external my_framework
   uv run zoney-evals list-suites
   ```

## How to Run Checks

Before submitting a pull request, ensure:

1. **Code formatting:**
   ```bash
   uv run ruff format .
   ```

2. **Linting:**
   ```bash
   uv run ruff check .
   ```

3. **Type checking (optional):**
   ```bash
   uv run mypy src/
   ```

4. **Tests:**
   ```bash
   uv run pytest
   ```

## Pull Request Process

1. Create a feature branch from `main`
2. Make your changes
3. Ensure all checks pass (formatting, linting, tests)
4. Update documentation if needed
5. Submit a pull request with a clear description of changes

## Code Style

- Follow PEP 8 style guidelines
- Use type hints where appropriate
- Keep functions focused and small
- Add docstrings to public functions and classes
- Use meaningful variable and function names

## Questions?

If you have questions, please open an issue or contact the maintainers.

