# zoney-llm-evals

A clean, contributor-friendly harness for running local evaluations of Hugging Face models. Designed for comparing models like Borealis-4B-Instruct-Preview against Gemma-3-4B-IT and future models.

## Features

- **Model Registry**: YAML-based model definitions with revision pinning
- **Prompt Suites**: YAML-based test cases with automated checks
- **External Eval Integration**: Automatic download and integration with OpenAI Evals, HELM, and llm_benchmarks
- **Multiple Model Support**: Run evaluations across all models with side-by-side comparison reports
- **Comprehensive Error Handling**: Clear, actionable error messages for missing environment variables and authentication issues

## Requirements

- **macOS M1/M3** (or compatible system with Apple Silicon)
- **Python 3.14**
- **uv** package manager ([installation instructions](https://github.com/astral-sh/uv))

## Environment Variables

### HF_TOKEN

Required for accessing gated models (Gemma, Borealis, etc.).

**How to set:**
```bash
export HF_TOKEN=your_token_here
```

Or add it to a `.env` file in the project root:
```
HF_TOKEN=your_token_here
```

**How to get a token:**
1. Visit the model page on Hugging Face (e.g., https://huggingface.co/google/gemma-3-4b-it)
2. Accept the model license
3. Go to Settings → Access Tokens
4. Create a new token with "Read" permissions
5. Copy the token and set it as `HF_TOKEN`

**Note:** Clear error messages will guide you if the token is missing when running evaluations.

## Quickstart

1. **Install dependencies:**
   ```bash
   uv sync --dev
   ```

2. **Set up environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env and add your HF_TOKEN
   ```

3. **List available models:**
   ```bash
   uv run zoney-evals list-models
   ```

4. **List available test suites:**
   ```bash
   uv run zoney-evals list-suites
   ```

5. **Run an evaluation:**
   ```bash
   # Run with specific models
   uv run zoney-evals run suites/norwegian_smoke.yaml --models models/borealis-4b-instruct-preview.yaml models/gemma-3-4b-it.yaml
   
   # Run with all models
   uv run zoney-evals run suites/norwegian_smoke.yaml --all-models
   ```

6. **View results:**
   Results are saved in `runs/YYYY-MM-DDTHHMMSSZ/` with:
   - `results.jsonl`: All results in JSONL format
   - `report.md`: Human-readable Markdown report
   - `run_meta.json`: Run metadata

## Usage Examples

### Running Single Model Evaluation

```bash
uv run zoney-evals run suites/norwegian_smoke.yaml --models models/borealis-4b-instruct-preview.yaml
```

### Running All Models

```bash
uv run zoney-evals run suites/norwegian_smoke.yaml --all-models
```

### Running External Evals

External eval frameworks are automatically downloaded on first use:

```bash
# List external evals (auto-downloads if needed)
uv run zoney-evals list-suites

# Run an OpenAI eval
uv run zoney-evals run openai:coqa --models models/borealis-4b-instruct-preview.yaml

# Manually sync external evals
uv run zoney-evals sync-external
```

### Comparing Runs

```bash
uv run zoney-evals compare runs/2026-01-02T120102Z runs/2026-01-02T130000Z
```

## External Eval Frameworks

This repository automatically integrates with:

- **OpenAI Evals**: Comprehensive evaluation suite from OpenAI
- **HELM**: Holistic Evaluation of Language Models from Stanford
- **llm_benchmarks**: Additional benchmark collections

External evals are automatically downloaded on first use and cached in `.external_evals/` (gitignored). They appear in `list-suites` output with a `external:framework` source indicator.

### Adding New External Eval Frameworks

See [CONTRIBUTING.md](CONTRIBUTING.md) for instructions on adding new external eval framework adapters.

## Notes

### Gemma Models

Gemma models are gated and require:
1. Accepting the model license on Hugging Face
2. Setting `HF_TOKEN` environment variable

If you encounter authentication errors, the CLI will provide clear instructions on how to fix them.

### Local Execution

This tool runs models locally using PyTorch. Large models require significant RAM:
- 4B models should be feasible on most modern systems
- CPU inference may be slow
- MPS (Metal Performance Shaders) on Apple Silicon provides significant speedup

### MPS Usage

On macOS with Apple Silicon, the tool automatically uses MPS when available. MPS provides:
- Faster inference compared to CPU
- Better memory efficiency
- Automatic dtype optimization (float16 for MPS)

### Model Caching

Models are automatically cached by the Hugging Face `transformers` library:
- **First run**: Models are downloaded and cached to `~/.cache/huggingface/` (or `$HF_HOME` if set)
- **Subsequent runs**: Cached models are reused, no re-downloading required
- **Cache location**: Default is `~/.cache/huggingface/`, but can be customized with the `HF_HOME` environment variable
- **Cache management**: To clear the cache, delete the cache directory or use `huggingface-cli scan-cache` and `huggingface-cli delete-cache`

This means you only download each model once, even when running evaluations multiple times or with different suites.

## Troubleshooting

### Missing HF_TOKEN Error

If you see an error about missing `HF_TOKEN`:
1. Get your token from Hugging Face (see Environment Variables section)
2. Set it: `export HF_TOKEN=your_token_here`
3. Or add it to `.env` file

### Model Authentication Errors

If you see authentication errors:
1. Visit the model page on Hugging Face
2. Accept the license if prompted
3. Ensure `HF_TOKEN` is set correctly
4. Try `huggingface-cli login` as an alternative

### Network Issues with External Evals

If external eval downloads fail:
1. Check your internet connection
2. Try manually syncing: `uv run zoney-evals sync-external`
3. External evals are cached, so subsequent runs won't require downloads

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and contribution guidelines.

## License

MIT License - see [LICENSE](LICENSE) for details.

