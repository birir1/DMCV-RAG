"""Optional QLoRA fine-tuning utilities for DMCV-RAG."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"


@dataclass
class QLoRAConfig:
    """Configuration for parameter-efficient QLoRA fine-tuning."""

    model_name: str = DEFAULT_MODEL_NAME
    output_dir: str = "artifacts/checkpoints/dmcv_rag_qlora"
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    learning_rate: float = 2e-4
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    max_seq_length: int = 2048
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    logging_steps: int = 10
    save_steps: int = 100
    seed: int = 42

    def validate(self) -> None:
        if self.r <= 0:
            raise ValueError("LoRA rank must be positive")
        if self.lora_alpha <= 0:
            raise ValueError("LoRA alpha must be positive")
        if not 0 <= self.lora_dropout < 1:
            raise ValueError("LoRA dropout must be in [0, 1)")
        if not self.target_modules:
            raise ValueError("At least one LoRA target module is required")
        if self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive")
        if self.num_train_epochs <= 0:
            raise ValueError("Training epochs must be positive")
        if self.per_device_train_batch_size <= 0:
            raise ValueError("Batch size must be positive")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("Gradient accumulation must be positive")
        if self.max_seq_length <= 0:
            raise ValueError("Maximum sequence length must be positive")
        if not 0 <= self.warmup_ratio < 1:
            raise ValueError("Warmup ratio must be in [0, 1)")
        if self.seed < 0:
            raise ValueError("Seed must be non-negative")


def _require_training_dependencies():
    """Import optional QLoRA dependencies only when training is requested."""
    try:
        import torch
        from peft import (
            LoraConfig,
            get_peft_model,
            prepare_model_for_kbit_training,
        )
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            TrainingArguments,
        )
        from trl import SFTTrainer
    except ImportError as exc:
        raise ImportError(
            "QLoRA training requires torch, transformers, peft, "
            "bitsandbytes, and trl. Install the project's training "
            "dependencies before running fine-tuning."
        ) from exc

    return {
        "torch": torch,
        "LoraConfig": LoraConfig,
        "get_peft_model": get_peft_model,
        "prepare_model_for_kbit_training": prepare_model_for_kbit_training,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
        "BitsAndBytesConfig": BitsAndBytesConfig,
        "TrainingArguments": TrainingArguments,
        "SFTTrainer": SFTTrainer,
    }


def load_qlora_model(
    config: Optional[QLoRAConfig] = None,
):
    """Load the base causal language model in 4-bit QLoRA mode."""
    config = config or QLoRAConfig()
    config.validate()
    dependencies = _require_training_dependencies()

    torch = dependencies["torch"]

    if not torch.cuda.is_available():
        raise RuntimeError(
            "QLoRA 4-bit training requires a CUDA-enabled GPU."
        )

    compute_dtype = getattr(torch, config.bnb_4bit_compute_dtype, None)
    if compute_dtype is None:
        raise ValueError(
            f"Unsupported compute dtype: {config.bnb_4bit_compute_dtype}"
        )

    quantization_config = dependencies["BitsAndBytesConfig"](
        load_in_4bit=config.load_in_4bit,
        bnb_4bit_quant_type=config.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    tokenizer = dependencies["AutoTokenizer"].from_pretrained(
        config.model_name,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = dependencies["AutoModelForCausalLM"].from_pretrained(
        config.model_name,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )

    model.config.use_cache = False

    model = dependencies["prepare_model_for_kbit_training"](model)

    lora_config = dependencies["LoraConfig"](
        r=config.r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = dependencies["get_peft_model"](model, lora_config)

    return model, tokenizer


def train_qlora(
    train_dataset: Any,
    config: Optional[QLoRAConfig] = None,
    eval_dataset: Optional[Any] = None,
):
    """
    Fine-tune Qwen2.5-7B-Instruct using QLoRA.

    The supplied datasets must expose a text field containing
    formatted instruction/response examples. Evaluation data is
    optional and should be kept separate from training data.
    """
    config = config or QLoRAConfig()
    config.validate()

    if train_dataset is None or len(train_dataset) == 0:
        raise ValueError("Training dataset must not be empty")

    dependencies = _require_training_dependencies()
    model, tokenizer = load_qlora_model(config)

    training_args = dependencies["TrainingArguments"](
        output_dir=config.output_dir,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        save_strategy="steps",
        evaluation_strategy="steps" if eval_dataset is not None else "no",
        bf16=dependencies["torch"].cuda.is_bf16_supported(),
        fp16=not dependencies["torch"].cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        report_to="none",
        seed=config.seed,
        data_seed=config.seed,
        remove_unused_columns=False,
    )

    trainer = dependencies["SFTTrainer"](
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        max_seq_length=config.max_seq_length,
        dataset_text_field="text",
    )

    trainer.train()

    output_path = Path(config.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    trainer.model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    return trainer


def load_qlora_adapter(
    adapter_path: str | Path,
    base_model_name: str = DEFAULT_MODEL_NAME,
):
    """Load a saved PEFT adapter for inference."""
    try:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Loading a QLoRA adapter requires transformers and peft."
        ) from exc

    adapter_path = Path(adapter_path)
    if not adapter_path.exists():
        raise FileNotFoundError(
            f"QLoRA adapter directory not found: {adapter_path}"
        )

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype="auto",
        device_map="auto",
    )

    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()

    return model, tokenizer


def save_qlora_config(
    config: QLoRAConfig,
    output_path: str | Path,
) -> Path:
    """Save the QLoRA configuration as JSON for experiment tracking."""
    import json
    from dataclasses import asdict

    config.validate()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(asdict(config), file, indent=2)

    return output_path


def load_qlora_config(
    config_path: str | Path,
) -> QLoRAConfig:
    """Load and validate a previously saved QLoRA configuration."""
    import json

    config_path = Path(config_path)

    with config_path.open("r", encoding="utf-8") as file:
        values = json.load(file)

    if "target_modules" in values:
        values["target_modules"] = tuple(values["target_modules"])

    config = QLoRAConfig(**values)
    config.validate()

    return config
