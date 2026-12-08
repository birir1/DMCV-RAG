"""
Reproducibility and random-seed utilities for DMCV-RAG.
"""

import os
import random
from typing import Optional

import numpy as np


DEFAULT_SEEDS = [42, 100, 202, 303, 404]


def set_seed(
    seed: int = 42,
    deterministic: bool = True,
) -> int:
    """
    Set random seeds across supported libraries.

    Args:
        seed: Non-negative random seed.
        deterministic: Enable deterministic PyTorch algorithms
            where supported.

    Returns:
        The seed that was applied.
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(
                True,
                warn_only=True,
            )

    except ImportError:
        pass

    return seed


def get_seed_sequence(
    seeds: Optional[list] = None,
) -> list:
    """Return validated experiment seeds."""
    values = DEFAULT_SEEDS if seeds is None else seeds

    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("seeds must be a non-empty list or tuple")

    validated = []

    for seed in values:
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError(f"Invalid random seed: {seed}")

        if seed in validated:
            raise ValueError(f"Duplicate random seed: {seed}")

        validated.append(seed)

    return validated


def seed_everything(
    seeds: Optional[list] = None,
    deterministic: bool = True,
) -> list:
    """
    Apply each seed in sequence.

    The final seed remains active after this function returns.
    """
    sequence = get_seed_sequence(seeds)

    for seed in sequence:
        set_seed(seed, deterministic=deterministic)

    return sequence
