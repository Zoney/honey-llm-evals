"""Evaluation runner that orchestrates model loading, generation, and checks."""

import platform
import time

import torch
import transformers
from huggingface_hub import HfApi, model_info
from huggingface_hub.utils import HfHubHTTPError

from zoney_evals.checks import run_checks
from zoney_evals.providers.base import ModelProvider
from zoney_evals.providers.hf_causal_lm import HFCausalLMProvider
from zoney_evals.providers.hf_gemma3_conditional import HFGemma3ConditionalProvider
from zoney_evals.providers.mlx_lm import MLXProvider
from zoney_evals.schema import ModelConfig, RunResult, SuiteConfig


class EvaluationRunner:
    """Runner for executing evaluations."""

    def __init__(self):
        self.api = HfApi()

    def _get_provider(self, model_config: ModelConfig) -> ModelProvider:
        """Get the appropriate provider for a model config."""
        runner_map = {
            "hf_causal_lm": HFCausalLMProvider,
            "hf_gemma3_conditional": HFGemma3ConditionalProvider,
            "mlx": MLXProvider,
        }

        provider_class = runner_map.get(model_config.runner)
        if provider_class is None:
            raise ValueError(f"Unknown runner: {model_config.runner}")

        return provider_class(model_config)

    def _get_model_info(self, model_id: str, revision: str) -> dict:
        """Get model info including resolved commit SHA."""
        try:
            info = model_info(model_id, revision=revision)
            return {
                "resolved_revision": info.sha if hasattr(info, "sha") else revision,
                "model_id": model_id,
            }
        except HfHubHTTPError as e:
            # If we can't get model info, just return what we have
            return {
                "resolved_revision": revision,
                "model_id": model_id,
                "error": f"Could not fetch model info: {str(e)}",
            }

    def run_evaluation(
        self, model_config: ModelConfig, suite_config: SuiteConfig
    ) -> tuple[list[RunResult], dict]:
        """
        Run evaluation for a single model.

        Args:
            model_config: Model configuration
            suite_config: Suite configuration

        Returns:
            Tuple of (list of RunResult objects, model metadata dict)
        """
        results = []
        provider = None

        try:
            # Get model info
            model_metadata = self._get_model_info(model_config.model_id, model_config.revision)

            # Load model
            provider = self._get_provider(model_config)
            provider.load_model()

            # Run each test case
            for case in suite_config.cases:
                start_time = time.time()

                try:
                    # Normalize messages
                    normalized_messages = provider.normalize_messages(case.messages)

                    # Generate output
                    output_text = provider.generate(normalized_messages)

                    # Calculate runtime
                    runtime_seconds = time.time() - start_time

                    # Run checks if configured
                    check_results = None
                    if case.checks:
                        check_results = run_checks(output_text, case.checks)

                    # Create result
                    result = RunResult(
                        model_alias=model_config.alias,
                        model_id=model_config.model_id,
                        suite_id=suite_config.suite_id,
                        case_id=case.id,
                        prompt_messages=case.messages,
                        output_text=output_text,
                        runtime_seconds=runtime_seconds,
                        check_results=check_results,
                        generation_config=model_config.generation.model_dump(),
                    )
                    results.append(result)

                except Exception as e:
                    # Record error for this case
                    runtime_seconds = time.time() - start_time
                    result = RunResult(
                        model_alias=model_config.alias,
                        model_id=model_config.model_id,
                        suite_id=suite_config.suite_id,
                        case_id=case.id,
                        prompt_messages=case.messages,
                        output_text="",
                        runtime_seconds=runtime_seconds,
                        error=str(e),
                    )
                    results.append(result)

        except Exception as e:
            # If model loading fails, create error results for all cases
            for case in suite_config.cases:
                result = RunResult(
                    model_alias=model_config.alias,
                    model_id=model_config.model_id,
                    suite_id=suite_config.suite_id,
                    case_id=case.id,
                    prompt_messages=case.messages,
                    output_text="",
                    runtime_seconds=0.0,
                    error=f"Model loading failed: {str(e)}",
                )
                results.append(result)

            # Still try to get model metadata
            model_metadata = self._get_model_info(model_config.model_id, model_config.revision)
            model_metadata["error"] = str(e)

        return results, model_metadata

    def run_evaluations(
        self, model_configs: list[ModelConfig], suite_config: SuiteConfig
    ) -> tuple[list[RunResult], dict]:
        """
        Run evaluation for multiple models sequentially.

        Args:
            model_configs: List of model configurations
            suite_config: Suite configuration

        Returns:
            Tuple of (list of all RunResult objects, run metadata dict)
        """
        all_results = []
        all_model_metadata = []

        for model_config in model_configs:
            results, model_metadata = self.run_evaluation(model_config, suite_config)
            all_results.extend(results)
            all_model_metadata.append(
                {
                    "alias": model_config.alias,
                    "model_id": model_config.model_id,
                    "revision": model_config.revision,
                    **model_metadata,
                }
            )

        # Create run metadata
        run_metadata = {
            "models": all_model_metadata,
            "suite": {
                "suite_id": suite_config.suite_id,
                "version": suite_config.version,
                "description": suite_config.description,
            },
            "platform": platform.platform(),
            "device_used": all_model_metadata[0].get("device", "unknown")
            if all_model_metadata
            else "unknown",
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "resolved_revisions": {
                meta["alias"]: meta.get("resolved_revision", meta["revision"])
                for meta in all_model_metadata
            },
        }

        return all_results, run_metadata
