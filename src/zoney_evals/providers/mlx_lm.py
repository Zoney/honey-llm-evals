"""Provider for MLX language models."""

try:
    from mlx_lm import generate, load
    from mlx_lm import sample_utils
except ImportError:
    raise ImportError(
        "mlx-lm is required for MLX models. Install it with: uv add mlx-lm"
    )

from zoney_evals.providers.base import ModelProvider
from zoney_evals.schema import Message


class MLXProvider(ModelProvider):
    """Provider for MLX language models."""

    def load_model(self) -> None:
        """Load the model and tokenizer using MLX."""
        # MLX doesn't use device/dtype in the same way as PyTorch
        # It automatically uses Apple Silicon (MPS) if available
        self.device = "mlx"  # MLX runs on Apple Silicon
        self.dtype = None  # MLX handles dtype internally

        # Load model and tokenizer using mlx_lm
        self.model, self.tokenizer = load(
            self.config.model_id,
            lazy=False,  # Load immediately
        )

    def generate(self, messages: list[Message]) -> str:
        """Generate text from messages using MLX."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Convert messages to format expected by tokenizer
        # MLX tokenizers typically support chat templates
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            # Use chat template if available
            formatted_messages = [{"role": msg.role, "content": msg.content} for msg in messages]
            prompt = self.tokenizer.apply_chat_template(
                formatted_messages, add_generation_prompt=True, tokenize=False
            )
        else:
            # Fallback: concatenate messages
            prompt = "\n".join([f"{msg.role}: {msg.content}" for msg in messages])

        # Generation parameters
        gen_config = self.config.generation
        
        # MLX uses a sampler function created by make_sampler
        # Create sampler based on generation config
        if gen_config.do_sample:
            sampler = sample_utils.make_sampler(
                temp=gen_config.temperature,
                top_p=gen_config.top_p,
            )
        else:
            # For deterministic generation, use temperature=0
            sampler = sample_utils.make_sampler(temp=0.0)

        # Set seed if provided
        if gen_config.seed is not None:
            import mlx.core as mx

            mx.random.seed(gen_config.seed)

        # Generate using MLX
        # MLX generate accepts: model, tokenizer, prompt, max_tokens, sampler, verbose
        response = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=gen_config.max_new_tokens,
            sampler=sampler,
            verbose=False,
        )

        return response.strip()

