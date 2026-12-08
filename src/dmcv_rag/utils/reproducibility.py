"""Reproducibility utilities for DMCV-RAG experiments."""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np


DEFAULT_SEEDS = (42, 100, 202, 303, 404)


def set_seed(
    seed: int = 42,
    deterministic: bool = True,
) -> int:
    """
    Set random seeds across supported libraries.

    Seeds Python, NumPy, PyTorch, and available CUDA devices.
    PyTorch is imported lazily so lightweight utilities do not
    require it at import time.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")

    if seed < 0:
        raise ValueError("seed must be non-negative")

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

            try:
                torch.use_deterministic_algorithms(
                    True,
                    warn_only=True,
                )
            except (AttributeError, TypeError):
                pass

    except ImportError:
        pass

    return seed


def set_experiment_seeds(
    seeds: Optional[tuple[int, ...]] = None,
    deterministic: bool = True,
) -> tuple[int, ...]:
    """
    Validate and return the experiment seed set.

    The paper's default evaluation seeds are:
    {42, 100, 202, 303, 404}.
    """
    selected = DEFAULT_SEEDS if seeds is None else tuple(seeds)

    if not selected:
        raise ValueError("At least one experiment seed is required")

    if any(
        not isinstance(seed, int) or isinstance(seed, bool) or seed < 0
        for seed in selected
    ):
        raise ValueError("All seeds must be non-negative integers")

    if len(set(selected)) != len(selected):
        raise ValueError("Experiment seeds must be unique")

    for seed in selected:
        set_seed(seed, deterministic=deterministic)

    return selected


def seed_worker(worker_id: int) -> None:
    """
    Initialize a data-loader worker from its PyTorch-assigned seed.

    Designed for use as a PyTorch DataLoader worker_init_fn.
    """
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "seed_worker requires PyTorch"
        ) from exc

    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def get_rng_state() -> dict:
    """Capture Python, NumPy, and available PyTorch RNG states."""
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }

    try:
        import torch

        state["torch"] = torch.get_rng_state()

        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()

    except ImportError:
        pass

    return state


def restore_rng_state(state: dict) -> None:
    """Restore RNG states previously returned by get_rng_state."""
    if "python" in state:
        random.setstate(state["python"])

    if "numpy" in state:
        np.random.set_state(state["numpy"])

    if "torch" in state or "torch_cuda" in state:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "Restoring this RNG state requires PyTorch"
            ) from exc

        if "torch" in state:
            torch.set_rng_state(state["torch"])

        if "torch_cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["torch_cuda"])


# Compatibility aliases.
seed_everything = set_seed
initialize_seeds = set_experiment_seeds
