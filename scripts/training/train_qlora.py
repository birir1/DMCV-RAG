
#!/usr/bin/env python3
"""
DMCV-RAG QLoRA fine-tuning.

Base model:
    Qwen/Qwen2.5-7B-Instruct

Configuration:
    4-bit NF4 quantization
    LoRA rank: 16
    LoRA alpha: 32
    LoRA dropout: 0.05
    Epochs: 20
    Learning rate: 2e-4
    Effective batch size: 16

Dataset format:
    inference.input
    inference.context_units
    supervision.reference

The script also supports explicit classification labels under
supervision.labels.label when a reference answer is unavailable.

Only training and validation splits are loaded. Test splits are untouched.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from datasets import Dataset
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

DATASETS = (
    "fever",
    "hotpotqa",
    "musique",
    "qasper",
    "ragtruth",
)

SEED = 42

MAX_SEQUENCE_LENGTH = 4096
MAX_TARGET_LENGTH = 512

NUM_EPOCHS = 20
LEARNING_RATE = 2e-4

EFFECTIVE_BATCH_SIZE = 16
PER_DEVICE_BATCH_SIZE = 1

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

LOGGER = logging.getLogger("dmcv_rag.train_qlora")


class TrainingDataError(RuntimeError):
    """Raised when benchmark records cannot be converted to SFT examples."""


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL records and validate their basic structure."""
    if not path.is_file():
        raise TrainingDataError(f"Dataset file not found: {path}")

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise TrainingDataError(
                    f"Blank line in {path}, line {line_number}"
                )

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TrainingDataError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise TrainingDataError(
                    f"Expected JSON object in {path}, line {line_number}"
                )

            records.append(record)

    if not records:
        raise TrainingDataError(f"No records found in {path}")

    return records


def extract_context(record: dict[str, Any]) -> str:
    """Convert actual context units into readable evidence text."""
    inference = record.get("inference", {})
    context_units = inference.get("context_units", [])

    if not isinstance(context_units, list):
        raise TrainingDataError(
            f"Invalid context_units in record {record.get('record_id')}"
        )

    context_parts = []

    for index, unit in enumerate(context_units, start=1):
        if not isinstance(unit, dict):
            continue

        text = unit.get("text")

        if not isinstance(text, str) or not text.strip():
            continue

        title = unit.get("title") or unit.get("page_title")
        section = unit.get("section_title")

        metadata = []

        if title:
            metadata.append(f"Title: {title}")

        if section:
            metadata.append(f"Section: {section}")

        heading = " | ".join(metadata)

        if heading:
            context_parts.append(
                f"[Evidence {index}]\n{heading}\n{text.strip()}"
            )
        else:
            context_parts.append(
                f"[Evidence {index}]\n{text.strip()}"
            )

    return "\n\n".join(context_parts)


def extract_target(record: dict[str, Any]) -> str:
    """
    Extract an explicit supervision target.

    No target is inferred from the question, context, or record identifier.
    """
    supervision = record.get("supervision")

    if not isinstance(supervision, dict):
        raise TrainingDataError(
            f"Missing supervision object in record "
            f"{record.get('record_id')}"
        )

    # Primary standardized target.
    reference = supervision.get("reference")

    if isinstance(reference, str) and reference.strip():
        return reference.strip()

    if isinstance(reference, (int, float)):
        return str(reference)

    # Explicit classification supervision.
    labels = supervision.get("labels")

    if isinstance(labels, dict):
        label = labels.get("label")

        if isinstance(label, str) and label.strip():
            return label.strip()

    # Explicit source reference, when present.
    source_reference = supervision.get("source_reference")

    if isinstance(source_reference, str) and source_reference.strip():
        return source_reference.strip()

    raise TrainingDataError(
        f"No usable supervision target in record "
        f"{record.get('record_id')}. "
        f"Available supervision fields: {list(supervision.keys())}"
    )


def extract_instruction(record: dict[str, Any]) -> str:
    """Build the user instruction from the prepared benchmark record."""
    inference = record.get("inference", {})

    question = inference.get("input")

    if not isinstance(question, str) or not question.strip():
        raise TrainingDataError(
            f"Missing inference.input in record "
            f"{record.get('record_id')}"
        )

    task_type = record.get("task_type", "question_answering")
    dataset_name = record.get("dataset", "unknown")

    context = extract_context(record)

    if context:
        evidence_section = (
            "Available evidence:\n"
            f"{context}"
        )
    else:
        evidence_section = (
            "Available evidence:\n"
            "No evidence text is available in this record. "
            "Do not invent supporting evidence."
        )

    return (
        f"Task: {task_type}\n"
        f"Benchmark: {dataset_name}\n\n"
        f"Input:\n{question.strip()}\n\n"
        f"{evidence_section}\n\n"
        "Provide the response supported by the available supervision "
        "and evidence. Do not invent facts or evidence."
    )


def build_examples(
    records: list[dict[str, Any]],
    dataset_name: str,
    split: str,
) -> list[dict[str, str]]:
    """Convert standardized benchmark records into supervised examples."""
    examples = []
    skipped = 0

    for record in records:
        try:
            instruction = extract_instruction(record)
            target = extract_target(record)

            examples.append(
                {
                    "prompt": instruction,
                    "target": target,
                    "dataset": dataset_name,
                    "record_id": str(record.get("record_id", "")),
                }
            )

        except TrainingDataError:
            raise

    if not examples:
        raise TrainingDataError(
            f"No usable examples for {dataset_name}/{split}"
        )

    LOGGER.info(
        "%s/%s: %s examples prepared",
        dataset_name,
        split,
        len(examples),
    )

    return examples


def load_benchmark_examples(
    data_dir: Path,
    dataset_names: list[str],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Load and combine training and validation records."""
    training_examples = []
    validation_examples = []

    for dataset_name in dataset_names:
        LOGGER.info("Loading benchmark: %s", dataset_name)

        train_path = data_dir / dataset_name / "train.jsonl"
        validation_path = data_dir / dataset_name / "validation.jsonl"

        train_records = load_jsonl(train_path)
        validation_records = load_jsonl(validation_path)

        training_examples.extend(
            build_examples(
                train_records,
                dataset_name,
                "train",
            )
        )

        validation_examples.extend(
            build_examples(
                validation_records,
                dataset_name,
                "validation",
            )
        )

    if not training_examples or not validation_examples:
        raise TrainingDataError(
            "Training or validation dataset is empty."
        )

    return training_examples, validation_examples


def prepare_model_and_tokenizer(
    model_name: str,
    output_dir: Path,
):
    """Load Qwen using 4-bit NF4 and prepare LoRA fine-tuning."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. QLoRA training requires a CUDA GPU."
        )

    compute_dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    LOGGER.info("GPU: %s", torch.cuda.get_device_name(0))
    LOGGER.info("Compute dtype: %s", compute_dtype)

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map={"": 0},
        torch_dtype=compute_dtype,
        trust_remote_code=True,
    )

    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer, compute_dtype


def tokenize_example(
    example: dict[str, str],
    tokenizer,
) -> dict[str, list[int]]:
    """
    Tokenize a chat-formatted prompt and its supervised answer.

    Prompt tokens are masked with -100. Loss is computed only on the
    target response and its end-of-sequence token.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a careful scientific knowledge assistant. "
                "Answer using available evidence, distinguish supported "
                "claims from unsupported claims, and abstain when the "
                "supervision requires an unanswerable response."
            ),
        },
        {
            "role": "user",
            "content": example["prompt"],
        },
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    prompt_tokens = tokenizer(
        prompt_text,
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_SEQUENCE_LENGTH - MAX_TARGET_LENGTH,
    )

    target_tokens = tokenizer(
        example["target"],
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_TARGET_LENGTH - 1,
    )

    input_ids = (
        prompt_tokens["input_ids"]
        + target_tokens["input_ids"]
        + [tokenizer.eos_token_id]
    )

    labels = (
        [-100] * len(prompt_tokens["input_ids"])
        + target_tokens["input_ids"]
        + [tokenizer.eos_token_id]
    )

    attention_mask = [1] * len(input_ids)

    if len(input_ids) > MAX_SEQUENCE_LENGTH:
        raise TrainingDataError(
            "Tokenized sequence exceeds configured maximum length."
        )

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def tokenize_dataset(
    examples: list[dict[str, str]],
    tokenizer,
    split_name: str,
) -> Dataset:
    """Create a Hugging Face Dataset and tokenize it."""
    dataset = Dataset.from_list(examples)

    tokenized = dataset.map(
        lambda example: tokenize_example(example, tokenizer),
        remove_columns=dataset.column_names,
        desc=f"Tokenizing {split_name}",
    )

    return tokenized


def save_training_metadata(
    output_dir: Path,
    args: argparse.Namespace,
    training_count: int,
    validation_count: int,
    compute_dtype: torch.dtype,
    trainer,
) -> None:
    """Save reproducibility metadata and training metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "project": "DMCV-RAG",
        "model": MODEL_NAME,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": args.datasets,
        "training_examples": training_count,
        "validation_examples": validation_count,
        "training_configuration": {
            "quantization": "4-bit NF4",
            "double_quantization": True,
            "compute_dtype": str(compute_dtype),
            "lora_rank": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT,
            "epochs": NUM_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "effective_batch_size": EFFECTIVE_BATCH_SIZE,
            "per_device_batch_size": PER_DEVICE_BATCH_SIZE,
            "gradient_accumulation_steps": (
                EFFECTIVE_BATCH_SIZE // PER_DEVICE_BATCH_SIZE
            ),
            "max_sequence_length": MAX_SEQUENCE_LENGTH,
            "max_target_length": MAX_TARGET_LENGTH,
            "seed": args.seed,
        },
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "cuda_version": torch.version.cuda,
        },
        "trainer_state": trainer.state.log_history,
    }

    metadata_path = output_dir / "training_metadata.json"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    LOGGER.info("Training metadata saved: %s", metadata_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen2.5-7B-Instruct using QLoRA."
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "qlora",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_NAME,
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=list(DATASETS),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)
    seed_everything(args.seed)

    if EFFECTIVE_BATCH_SIZE % PER_DEVICE_BATCH_SIZE != 0:
        LOGGER.error("Effective batch size must be divisible by device batch.")
        return 1

    accumulation_steps = (
        EFFECTIVE_BATCH_SIZE // PER_DEVICE_BATCH_SIZE
    )

    LOGGER.info("Starting DMCV-RAG QLoRA training")
    LOGGER.info("Model: %s", args.model)
    LOGGER.info("Datasets: %s", ", ".join(args.datasets))
    LOGGER.info("Data directory: %s", args.data_dir)
    LOGGER.info("Output directory: %s", args.output_dir)

    try:
        train_examples, validation_examples = load_benchmark_examples(
            args.data_dir,
            args.datasets,
        )

        LOGGER.info(
            "Total training examples: %s",
            len(train_examples),
        )
        LOGGER.info(
            "Total validation examples: %s",
            len(validation_examples),
        )

        model, tokenizer, compute_dtype = prepare_model_and_tokenizer(
            args.model,
            args.output_dir,
        )

        train_dataset = tokenize_dataset(
            train_examples,
            tokenizer,
            "training",
        )

        validation_dataset = tokenize_dataset(
            validation_examples,
            tokenizer,
            "validation",
        )

        collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            padding=True,
            label_pad_token_id=-100,
            pad_to_multiple_of=8,
        )

        training_args = TrainingArguments(
            output_dir=str(args.output_dir),
            num_train_epochs=NUM_EPOCHS,
            learning_rate=LEARNING_RATE,
            per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
            per_device_eval_batch_size=PER_DEVICE_BATCH_SIZE,
            gradient_accumulation_steps=accumulation_steps,
            optim="paged_adamw_8bit",
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            weight_decay=0.01,
            max_grad_norm=0.3,
            fp16=compute_dtype == torch.float16,
            bf16=compute_dtype == torch.bfloat16,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={
                "use_reentrant": False,
            },
            logging_strategy="steps",
            logging_steps=20,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to=["tensorboard"],
            logging_dir=str(args.output_dir / "logs"),
            dataloader_num_workers=2,
            dataloader_pin_memory=True,
            remove_unused_columns=False,
            group_by_length=False,
            seed=args.seed,
            data_seed=args.seed,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=validation_dataset,
            data_collator=collator,
            processing_class=tokenizer,
        )

        LOGGER.info("Beginning QLoRA optimization")

        train_result = trainer.train(
            resume_from_checkpoint=args.resume_from_checkpoint,
        )

        LOGGER.info("Training finished")

        trainer.save_model(str(args.output_dir / "best_adapter"))
        tokenizer.save_pretrained(
            args.output_dir / "best_adapter"
        )

        train_metrics = train_result.metrics
        train_metrics["training_examples"] = len(train_dataset)

        trainer.log_metrics("train", train_metrics)
        trainer.save_metrics("train", train_metrics)
        trainer.save_state()

        evaluation_metrics = trainer.evaluate(
            eval_dataset=validation_dataset,
        )

        trainer.log_metrics("validation", evaluation_metrics)
        trainer.save_metrics("validation", evaluation_metrics)

        save_training_metadata(
            output_dir=args.output_dir,
            args=args,
            training_count=len(train_dataset),
            validation_count=len(validation_dataset),
            compute_dtype=compute_dtype,
            trainer=trainer,
        )

        LOGGER.info(
            "Adapter saved to: %s",
            args.output_dir / "best_adapter",
        )

        LOGGER.info("QLoRA training completed successfully")
        return 0

    except (TrainingDataError, RuntimeError, ValueError, OSError) as exc:
        LOGGER.exception("QLoRA training failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
