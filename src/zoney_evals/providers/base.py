"""Base model provider interface."""

from abc import ABC, abstractmethod

import torch

from zoney_evals.schema import Message, ModelConfig


class ModelProvider(ABC):
    """Abstract base class for model providers."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.processor = None
        self.device = None
        self.dtype = None

    @abstractmethod
    def load_model(self) -> None:
        """Load the model and tokenizer/processor."""
        pass

    @abstractmethod
    def generate(self, messages: list[Message]) -> str:
        """Generate text from messages."""
        pass

    def normalize_messages(self, messages: list[Message]) -> list[Message]:
        """
        Convert suite format to model format.

        Default implementation returns messages as-is.
        Subclasses can override to convert to model-specific format.
        """
        return messages

    def _detect_device(self) -> str:
        """Detect the best available device."""
        if self.config.device != "auto":
            return self.config.device

        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    def _detect_dtype(self) -> torch.dtype:
        """Detect the appropriate dtype for the device."""
        if self.config.dtype != "auto":
            dtype_map = {
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
                "float32": torch.float32,
            }
            return dtype_map.get(self.config.dtype, torch.float32)

        # Auto-detect based on device
        if self.device == "mps":
            # MPS works best with float16
            return torch.float16
        elif self.device == "cuda":
            # CUDA can use bfloat16 if available
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            # CPU default
            return torch.float32
