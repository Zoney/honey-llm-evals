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
            # For Gemma3, pass input_ids directly as first positional argument
            # This is the standard way transformers models expect it
            input_ids = inputs["input_ids"]
            attention_mask = inputs.get("attention_mask", None)
            
            # Build generation kwargs with input_ids
            # Debug: check what we're passing
            import sys
            print(f"DEBUG: input_ids shape={input_ids.shape}, dtype={input_ids.dtype}", file=sys.stderr)
            print(f"DEBUG: generation_kwargs={generation_kwargs}", file=sys.stderr)
            
            if attention_mask is not None:
                outputs = self.model.generate(
                    input_ids, 
                    attention_mask=attention_mask,
                    **generation_kwargs
                )
            else:
                outputs = self.model.generate(
                    input_ids,
                    **generation_kwargs
                )
            
            print(f"DEBUG: outputs type={type(outputs)}, shape={outputs.shape if hasattr(outputs, 'shape') else 'N/A'}", file=sys.stderr)

        # Extract only the newly generated tokens
        # model.generate() returns the full sequence (input_ids + generated_ids)
        input_length = inputs["input_ids"].shape[1]
        
        # Get the first sequence from outputs (handle batch dimension)
        if isinstance(outputs, torch.Tensor):
            if outputs.dim() > 1:
                output_ids = outputs[0]
            else:
                output_ids = outputs
        else:
            output_ids = outputs[0] if len(outputs) > 0 else outputs
        
        # Get output length
        if isinstance(output_ids, torch.Tensor):
            output_length = output_ids.shape[0]
        else:
            output_length = len(output_ids)
        
        # Check if we actually got more tokens than input
        # Note: Even if output_length == input_length, we should still try to decode
        # as the model might have generated an EOS token or similar
        if output_length < input_length:
            # This shouldn't happen, but if it does, return empty
            return ""
        
        # Try to get the tokenizer from the processor
        # Gemma3 processors should have a tokenizer attribute
        # Processors are often wrappers around tokenizers
        tokenizer = None
        if hasattr(self.processor, "tokenizer"):
            tokenizer = self.processor.tokenizer
        elif hasattr(self.processor, "_tokenizer"):
            tokenizer = self.processor._tokenizer
        elif hasattr(self.processor, "text_processor") and hasattr(self.processor.text_processor, "tokenizer"):
            # Some processors nest the tokenizer
            tokenizer = self.processor.text_processor.tokenizer
        
        # Extract only the newly generated tokens
        # For Gemma3, model.generate() returns the full sequence (input + generated)
        # We need to find where the actual generation starts/ends
        # The output might be padded, so we need to find non-padding tokens
        
        # Convert to CPU for easier manipulation
        if isinstance(output_ids, torch.Tensor):
            output_ids_cpu = output_ids.cpu()
        else:
            output_ids_cpu = output_ids
        
        # Find where the input ends and generation begins
        # The output should start with the input, then have generated tokens
        # But we need to handle padding (zeros) at the end
        
        # Check if output starts with input (it should)
        input_ids_cpu = inputs["input_ids"][0].cpu() if isinstance(inputs["input_ids"], torch.Tensor) else inputs["input_ids"][0]
        
        # Find the first position where output differs from input, or where input ends
        # This should be where generation starts
        generated_start = input_length
        
        # The model.generate() should return input + generated tokens
        # But it might pad with zeros. We need to find where actual generation ends
        # Check for EOS token (typically 1 or 2 for Gemma models) or find first padding
        
        # Get the EOS token ID from the tokenizer if available
        eos_token_id = None
        if tokenizer is not None:
            eos_token_id = getattr(tokenizer, "eos_token_id", None) or getattr(tokenizer, "_eos_token_id", None)
        
        # Find where generation actually ends
        # Look for EOS token or first sequence of zeros
        generated_end = input_length
        for i in range(input_length, min(input_length + gen_config.max_new_tokens + 10, output_length)):
            token_val = output_ids_cpu[i].item() if isinstance(output_ids_cpu, torch.Tensor) else output_ids_cpu[i]
            if token_val == 0:
                # Found padding, generation ended before this
                generated_end = i
                break
            elif eos_token_id is not None and token_val == eos_token_id:
                # Found EOS token, generation ends here (inclusive)
                generated_end = i + 1
                break
        else:
            # No EOS or padding found in reasonable range, use max_new_tokens
            generated_end = min(input_length + gen_config.max_new_tokens, output_length)
        
        # Extract generated tokens (excluding EOS if it's the last token)
        generated_ids = output_ids_cpu[input_length:generated_end]
        
        # Get the number of generated tokens
        if isinstance(generated_ids, torch.Tensor):
            num_generated = generated_ids.shape[0]
        else:
            num_generated = len(generated_ids)
        
        # Debug output (temporary)
        import sys
        print(f"DEBUG: input_length={input_length}, output_length={output_length}, generated_end={generated_end}, num_generated={num_generated}", file=sys.stderr)
        print(f"DEBUG: Token at position {input_length}={output_ids_cpu[input_length].item() if isinstance(output_ids_cpu, torch.Tensor) else output_ids_cpu[input_length]}", file=sys.stderr)
        print(f"DEBUG: eos_token_id={eos_token_id}", file=sys.stderr)
        print(f"DEBUG: output_ids[{input_length-2}:{input_length+10}]={output_ids_cpu[input_length-2:input_length+10]}", file=sys.stderr)
        if num_generated > 0:
            print(f"DEBUG: generated_ids={generated_ids}", file=sys.stderr)
        
        # If no tokens were generated, return empty
        if num_generated == 0:
            return ""
        
        # Decode the generated tokens
        # The processor has both a decode method and a tokenizer attribute
        # Try processor.decode first (it's the direct method)
        try:
            # processor.decode can handle tensors directly
            generated_text = self.processor.decode(generated_ids, skip_special_tokens=True)
            print(f"DEBUG: processor.decode succeeded, text length={len(generated_text)}, text={repr(generated_text[:50])}", file=sys.stderr)
        except Exception as e:
            print(f"DEBUG: processor.decode failed: {e}", file=sys.stderr)
            # Fallback to tokenizer.decode
            try:
                if tokenizer is not None:
                    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
                    print(f"DEBUG: tokenizer.decode succeeded, text length={len(generated_text)}", file=sys.stderr)
                else:
                    # Last fallback: batch_decode
                    generated_text = self.processor.batch_decode(
                        [generated_ids], skip_special_tokens=True
                    )[0]
                    print(f"DEBUG: batch_decode succeeded, text length={len(generated_text)}", file=sys.stderr)
            except Exception as e:
                print(f"DEBUG: tokenizer.decode/batch_decode failed: {e}", file=sys.stderr)
                # Final fallback: decode full sequence and extract difference
                try:
                    full_output_text = self.processor.batch_decode(
                        [output_ids.cpu()], skip_special_tokens=True
                    )[0]
                    input_text = self.processor.batch_decode(
                        [inputs["input_ids"][0].cpu()], skip_special_tokens=True
                    )[0]
                    
                    # Remove input from output to get generated text
                    if full_output_text.startswith(input_text):
                        generated_text = full_output_text[len(input_text):]
                    else:
                        generated_text = ""
                except Exception:
                    generated_text = ""

        return generated_text.strip()
