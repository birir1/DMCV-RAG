"""
Centralized logging configuration for DMCV-RAG.
"""

import logging
import logging.handlers
from pathlib import Path
from typing import Optional, Union


PathLike = Union[str, Path]

DEFAULT_FORMAT = (
    "%(asctime)s | %(levelname)s | "
    "%(name)s | %(message)s"
)

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(
    level: Union[str, int] = "INFO",
    log_dir: Optional[PathLike] = "experiments/logs",
    filename: str = "dmcv_rag.log",
    console: bool = True,
    file_logging: bool = True,
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 5,
    logger_name: str = "dmcv_rag",
) -> logging.Logger:
    """
    Configure application logging.

    Existing handlers managed by this logger are replaced to avoid
    duplicate log messages when configuration is called repeatedly.
    """
    if isinstance(level, str):
        numeric_level = getattr(logging, level.upper(), None)
        if not isinstance(numeric_level, int):
            raise ValueError(f"Invalid logging level: {level}")
    elif isinstance(level, int) and not isinstance(level, bool):
        numeric_level = level
    else:
        raise ValueError("level must be a logging level name or integer")

    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")

    if backup_count < 0:
        raise ValueError("backup_count cannot be negative")

    logger = logging.getLogger(logger_name)
    logger.setLevel(numeric_level)
    logger.propagate = False

    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)

    formatter = logging.Formatter(
        fmt=DEFAULT_FORMAT,
        datefmt=DATE_FORMAT,
    )

    if console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if file_logging:
        if log_dir is None:
            raise ValueError(
                "log_dir is required when file_logging is enabled"
            )

        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)

        file_path = directory / filename

        file_handler = logging.handlers.RotatingFileHandler(
            filename=file_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a named child logger."""
    if not name or not isinstance(name, str):
        raise ValueError("Logger name must be a non-empty string")

    return logging.getLogger(f"dmcv_rag.{name}")
