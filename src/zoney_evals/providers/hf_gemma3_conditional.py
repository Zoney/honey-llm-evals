"""Provider for Gemma 3 conditional generation models."""

import os

import torch
from huggingface_hub.utils import HfHubHTTPError
from transformers import AutoProcessor
from transformers.models.gemma3 import Gemma3ForConditionalGeneration

from zoney_evals.errors import MissingEnvVarError, ModelAuthError
from zoney_evals.providers.base import ModelProvider
from zoney_evals.schema import Message


class HFGemma3ConditionalProvider(ModelProvider):
    """Provider for Gemma 3 conditional generation models."""

    def load_model(self) -> None:
        """Load the model and processor."""
        # Check for HF_TOKEN if needed
        self.device = self._detect_device()
        self.dtype = self._detect_dtype()

        try:
            self.processor = AutoProcessor.from_pretrained(
                self.config.model_id,
                revision=self.config.revision,
                trust_remote_code=True,
            )
        except ImportError as e:
            if "PIL" in str(e) or "pillow" in str(e).lower():
                raise ImportError(
                    f"PIL (pillow) is required for {self.config.model_id}. "
                    f"Install it with: uv add pillow"
                ) from e
            raise

        try:
            # Determine torch_dtype
            torch_dtype = self.dtype
            if self.device == "cpu":
                torch_dtype = torch.float32

            self.model = Gemma3ForConditionalGeneration.from_pretrained(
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
                        f"accessing gated Gemma model {self.config.model_id}",
                        "your_hf_token_here",
                    ) from e
                else:
                    raise ModelAuthError(
                        self.config.model_id,
                        f"Gemma models require you to accept the model license on Hugging Face and set HF_TOKEN. "
                        f"Authentication failed for {self.config.model_id}.",
                        model_url=model_url,
                        requires_license=True,
                    ) from e
            raise

    def normalize_messages(self, messages: list[Message]) -> list[Message]:
        """
        Convert messages to Gemma 3 format.

        Gemma 3 expects content as a list of content parts with type and text.
        """
        # For now, we'll handle this in generate() since the processor
        # handles the conversion internally
        return messages

    def generate(self, messages: list[Message]) -> str:
        """Generate text from messages using Gemma 3 processor."""
        if self.model is None or self.processor is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Convert messages to format expected by Gemma 3 processor
        # Gemma 3 expects messages with content as list of parts
        formatted_messages = []
        for msg in messages:
            formatted_messages.append(
                {
                    "role": msg.role,
                    "content": [{"type": "text", "text": msg.content}],
                }
            )

        # Apply chat template with tokenization
        inputs = self.processor.apply_chat_template(
            formatted_messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        # Move inputs to device
        if isinstance(inputs, dict):
            inputs = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in inputs.items()
            }
        else:
            inputs = inputs.to(self.device)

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
            outputs = self.model.generate(**inputs, **generation_kwargs)

        # Decode the output
        # Remove input tokens - processor includes the prompt in the output
        input_length = inputs["input_ids"].shape[1]
        generated_ids = outputs[0][input_length:]
        generated_text = self.processor.decode(generated_ids, skip_special_tokens=True)

        return generated_text.strip()
