"""Provider for standard Hugging Face causal language models."""

import os

import torch
from huggingface_hub.utils import HfHubHTTPError
from transformers import AutoModelForCausalLM, AutoTokenizer

from zoney_evals.errors import MissingEnvVarError, ModelAuthError
from zoney_evals.providers.base import ModelProvider
from zoney_evals.schema import Message


class HFCausalLMProvider(ModelProvider):
    """Provider for standard Hugging Face causal language models."""

    def load_model(self) -> None:
        """Load the model and tokenizer."""
        # Check for HF_TOKEN if needed (for gated models)
        # We'll let the actual download attempt fail and catch the error
        self.device = self._detect_device()
        self.dtype = self._detect_dtype()

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_id,
                revision=self.config.revision,
                trust_remote_code=True,
            )

            # Determine torch_dtype
            torch_dtype = self.dtype
            if self.device == "cpu":
                # CPU typically needs float32
                torch_dtype = torch.float32

            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_id,
                revision=self.config.revision,
                torch_dtype=torch_dtype,
                device_map=self.device if self.device != "cpu" else None,
                trust_remote_code=True,
            )

            if self.device == "cpu":
                self.model = self.model.to(self.device)

            self.model.eval()

        except HfHubHTTPError as e:
            if e.status_code in (401, 403):
                # Authentication error
                model_url = f"https://huggingface.co/{self.config.model_id}"
                token = os.getenv("HF_TOKEN")
                if not token:
                    raise MissingEnvVarError(
                        "HF_TOKEN",
                        f"accessing gated model {self.config.model_id}",
                        "your_hf_token_here",
                    ) from e
                else:
                    raise ModelAuthError(
                        self.config.model_id,
                        f"Authentication failed for {self.config.model_id}. "
                        "This model may require you to accept the license on Hugging Face.",
                        model_url=model_url,
                        requires_license=True,
                    ) from e
            raise

    def generate(self, messages: list[Message]) -> str:
        """Generate text from messages."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Convert messages to format expected by tokenizer
        # Try to use chat template if available
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            formatted = self.tokenizer.apply_chat_template(
                [{"role": msg.role, "content": msg.content} for msg in messages],
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self.tokenizer(formatted, return_tensors="pt").to(self.device)
        else:
            # Fallback: concatenate messages
            text = "\n".join([f"{msg.role}: {msg.content}" for msg in messages])
            inputs = self.tokenizer(text, return_tensors="pt").to(self.device)

        input_ids = inputs["input_ids"]
        input_length = input_ids.shape[1]

        # Generation parameters
        gen_config = self.config.generation
        generation_kwargs = {
            "max_new_tokens": gen_config.max_new_tokens,
            "do_sample": gen_config.do_sample,
            "temperature": gen_config.temperature if gen_config.do_sample else None,
            "top_p": gen_config.top_p if gen_config.do_sample else None,
        }
        # Remove None values
        generation_kwargs = {k: v for k, v in generation_kwargs.items() if v is not None}

        if gen_config.seed is not None:
            torch.manual_seed(gen_config.seed)

        with torch.no_grad():
            outputs = self.model.generate(input_ids, **generation_kwargs)

        # Decode only the newly generated tokens
        generated_ids = outputs[0][input_length:]
        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        return generated_text.strip()
