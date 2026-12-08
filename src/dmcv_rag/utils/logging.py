"""Logging utilities for DMCV-RAG experiments."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional, Union


DEFAULT_FORMAT = (
    "%(asctime)s | %(levelname)-8s | "
    "%(name)s | %(message)s"
)

DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: Union[str, int] = logging.INFO,
    log_file: Optional[Union[str, Path]] = None,
    logger_name: Optional[str] = None,
    console: bool = True,
    file_mode: str = "a",
    log_format: str = DEFAULT_FORMAT,
) -> logging.Logger:
    """
    Configure logging for DMCV-RAG.

    Args:
        level: Logging level, e.g. INFO, DEBUG, WARNING.
        log_file: Optional path for persistent experiment logs.
        logger_name: Logger to configure. None configures the root logger.
        console: Whether to write logs to the console.
        file_mode: File mode, normally append ('a') or overwrite ('w').
        log_format: Log message format.

    Returns:
        Configured logger.
    """
    if file_mode not in {"a", "w"}:
        raise ValueError("file_mode must be 'a' or 'w'")

    resolved_level = (
        getattr(logging, level.upper(), None)
        if isinstance(level, str)
        else level
    )

    if not isinstance(resolved_level, int):
        raise ValueError(f"Invalid logging level: {level!r}")

    logger = (
        logging.getLogger(logger_name)
        if logger_name
        else logging.getLogger()
    )

    logger.setLevel(resolved_level)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        fmt=log_format,
        datefmt=DEFAULT_DATE_FORMAT,
    )

    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(resolved_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if log_file is not None:
        output_path = Path(log_file).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(
            output_path,
            mode=file_mode,
            encoding="utf-8",
        )
        file_handler.setLevel(resolved_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a named logger."""
    if not name or not isinstance(name, str):
        raise ValueError("Logger name must be a non-empty string")

    return logging.getLogger(name)


def set_log_level(
    logger: logging.Logger,
    level: Union[str, int],
) -> None:
    """Change the logging level of a logger and its handlers."""
    resolved_level = (
        getattr(logging, level.upper(), None)
        if isinstance(level, str)
        else level
    )

    if not isinstance(resolved_level, int):
        raise ValueError(f"Invalid logging level: {level!r}")

    logger.setLevel(resolved_level)

    for handler in logger.handlers:
        handler.setLevel(resolved_level)


def log_experiment_start(
    logger: logging.Logger,
    experiment_name: str,
    dataset: str,
    seed: int,
) -> None:
    """Log the start of a reproducible experiment."""
    logger.info("=" * 72)
    logger.info("EXPERIMENT STARTED")
    logger.info("Experiment: %s", experiment_name)
    logger.info("Dataset: %s", dataset)
    logger.info("Random seed: %d", seed)
    logger.info("=" * 72)


def log_experiment_end(
    logger: logging.Logger,
    experiment_name: str,
    status: str = "completed",
) -> None:
    """Log experiment completion or failure."""
    logger.info("=" * 72)
    logger.info("EXPERIMENT %s: %s", status.upper(), experiment_name)
    logger.info("=" * 72)


def log_metrics(
    logger: logging.Logger,
    metrics: dict,
    prefix: str = "Evaluation",
) -> None:
    """Log evaluation metrics in a consistent format."""
    logger.info("%s metrics:", prefix)

    for name, value in sorted(metrics.items()):
        if isinstance(value, float):
            logger.info("  %s: %.6f", name, value)
        else:
            logger.info("  %s: %s", name, value)


def log_component_status(
    logger: logging.Logger,
    component: str,
    status: str,
    details: Optional[str] = None,
) -> None:
    """Log the status of a DMCV-RAG component."""
    message = "Component '%s': %s"

    if details:
        message += " | %s"
        logger.info(message, component, status, details)
    else:
        logger.info(message, component, status)


def close_logging(logger: logging.Logger) -> None:
    """Flush and close handlers attached to a logger."""
    for handler in logger.handlers[:]:
        handler.flush()
        handler.close()
        logger.removeHandler(handler)


# Compatibility aliases.
configure_logging = setup_logging
create_logger = get_logger
