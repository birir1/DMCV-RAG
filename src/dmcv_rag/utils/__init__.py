"""
Shared utility functions for DMCV-RAG.

Provides configuration loading, reproducibility, logging,
file input/output, and validation utilities.
"""

from dmcv_rag.utils.config_loader import (
    ConfigLoader,
    ConfigurationError,
    get_config_value,
    load_config,
)

from dmcv_rag.utils.seed import (
    DEFAULT_SEEDS,
    get_seed_sequence,
    seed_everything,
    set_seed,
)

from dmcv_rag.utils.logging_config import (
    configure_logging,
    get_logger,
)

from dmcv_rag.utils.io import (
    ensure_dir,
    read_csv,
    read_json,
    read_jsonl,
    write_csv,
    write_json,
    write_jsonl,
)

from dmcv_rag.utils.validation import (
    ValidationError,
    validate_benchmark_name,
    validate_dataset_record,
    validate_evidence,
    validate_evidence_list,
    validate_non_empty_string,
    validate_positive_integer,
    validate_prediction_record,
    validate_probability,
    validate_record,
    validate_split,
)


__all__ = [
    # Configuration
    "ConfigLoader",
    "ConfigurationError",
    "get_config_value",
    "load_config",

    # Reproducibility
    "DEFAULT_SEEDS",
    "get_seed_sequence",
    "seed_everything",
    "set_seed",

    # Logging
    "configure_logging",
    "get_logger",

    # File I/O
    "ensure_dir",
    "read_csv",
    "read_json",
    "read_jsonl",
    "write_csv",
    "write_json",
    "write_jsonl",

    # Validation
    "ValidationError",
    "validate_benchmark_name",
    "validate_dataset_record",
    "validate_evidence",
    "validate_evidence_list",
    "validate_non_empty_string",
    "validate_positive_integer",
    "validate_prediction_record",
    "validate_probability",
    "validate_record",
    "validate_split",
]
