"""
Qwen2.5-based response generation for DMCV-RAG.

The generator provides instruction-following text generation using
Qwen2.5-7B-Instruct. It supports chat messages, evidence-grounded
prompts, deterministic decoding, and lazy model initialization.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Union

logger = logging.getLogger(__name__)

Message = Dict[str, str]
Prompt = Union[str, Sequence[Message]]


class LLMGenerator:
    """Generate responses using Qwen2.5-7B-Instruct."""

    DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        max_new_tokens: int = 512,
        do_sample: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        trust_remote_code: bool = False,
        load_in_4bit: bool = False,
        model: Any = None,
        tokenizer: Any = None,
    ) -> None:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive.")
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1].")
        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive.")

        self.model_name = model_name
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.trust_remote_code = trust_remote_code
        self.load_in_4bit = load_in_4bit

        self.model = model
        self.tokenizer = tokenizer
        self._loaded = model is not None and tokenizer is not None

    def load_model(self) -> None:
        """Load the tokenizer and causal language model when required."""
        if self._loaded:
            return

        try:
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
            )
        except ImportError as exc:
            raise ImportError(
                "Generation requires torch and transformers. "
                "Install them in the active environment."
            ) from exc

        logger.info("Loading generation model: %s", self.model_name)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code,
            padding_side="left",
        )

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_kwargs: Dict[str, Any] = {
            "device_map": self.device_map,
            "trust_remote_code": self.trust_remote_code,
        }

        if self.torch_dtype == "auto":
            model_kwargs["torch_dtype"] = "auto"
        elif isinstance(self.torch_dtype, str):
            dtype = getattr(torch, self.torch_dtype, None)
            if dtype is None:
                raise ValueError(
                    f"Unsupported torch dtype: {self.torch_dtype}"
                )
            model_kwargs["torch_dtype"] = dtype
        else:
            model_kwargs["torch_dtype"] = self.torch_dtype

        if self.load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **model_kwargs,
        )
        self.model.eval()
        self._loaded = True

        logger.info("Generation model loaded successfully.")

    @staticmethod
    def _validate_messages(messages: Sequence[Message]) -> List[Message]:
        """Validate and normalize chat messages."""
        if not messages:
            raise ValueError("At least one chat message is required.")

        normalized: List[Message] = []
        allowed_roles = {"system", "user", "assistant"}

        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise TypeError(
                    f"Message {index} must be a dictionary."
                )

            role = message.get("role")
            content = message.get("content")

            if role not in allowed_roles:
                raise ValueError(
                    f"Unsupported message role at index {index}: {role}"
                )

            if not isinstance(content, str) or not content.strip():
                raise ValueError(
                    f"Message {index} must contain non-empty text."
                )

            normalized.append({
                "role": role,
                "content": content,
            })

        return normalized

    def _format_prompt(self, prompt: Prompt) -> str:
        """Convert text or chat messages into the model input format."""
        self.load_model()

        if isinstance(prompt, str):
            if not prompt.strip():
                raise ValueError("Prompt cannot be empty.")

            messages = [
                {"role": "user", "content": prompt}
            ]
        else:
            messages = self._validate_messages(prompt)

        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        # Fallback for tokenizers without a chat template.
        return "\n".join(
            f"{message['role'].upper()}: {message['content']}"
            for message in messages
        ) + "\nASSISTANT:"

    def generate(
        self,
        prompt: Prompt,
        max_new_tokens: Optional[int] = None,
        do_sample: Optional[bool] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
    ) -> str:
        """
        Generate a response from a text prompt or chat message sequence.

        Returns:
            Generated assistant response as plain text.
        """
        import torch

        formatted_prompt = self._format_prompt(prompt)

        tokenized = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
        )

        try:
            input_device = self.model.get_input_embeddings().weight.device
        except (AttributeError, RuntimeError):
            input_device = next(self.model.parameters()).device

        tokenized = {
            key: value.to(input_device)
            for key, value in tokenized.items()
        }

        sampling = (
            self.do_sample if do_sample is None else do_sample
        )

        generation_kwargs: Dict[str, Any] = {
            "max_new_tokens": (
                max_new_tokens
                if max_new_tokens is not None
                else self.max_new_tokens
            ),
            "do_sample": sampling,
            "repetition_penalty": (
                repetition_penalty
                if repetition_penalty is not None
                else self.repetition_penalty
            ),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }

        if sampling:
            generation_kwargs["temperature"] = (
                temperature
                if temperature is not None
                else self.temperature
            )
            generation_kwargs["top_p"] = (
                top_p if top_p is not None else self.top_p
            )

        with torch.inference_mode():
            output_ids = self.model.generate(
                **tokenized,
                **generation_kwargs,
            )

        input_length = tokenized["input_ids"].shape[1]
        generated_ids = output_ids[:, input_length:]

        response = self.tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )[0]

        return response.strip()

    def generate_messages(
        self,
        messages: Sequence[Message],
        **generation_kwargs: Any,
    ) -> str:
        """Convenience method for chat-style generation."""
        return self.generate(
            messages,
            **generation_kwargs,
        )

    def unload_model(self) -> None:
        """Release model resources when explicitly requested."""
        if self.model is None:
            return

        try:
            import torch

            del self.model
            self.model = None
            self._loaded = False

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            logger.info("Generation model resources released.")

        except ImportError:
            self.model = None
            self._loaded = False

    def __repr__(self) -> str:
        return (
            f"LLMGenerator("
            f"model_name={self.model_name!r}, "
            f"loaded={self._loaded}, "
            f"max_new_tokens={self.max_new_tokens}, "
            f"do_sample={self.do_sample})"
        )
