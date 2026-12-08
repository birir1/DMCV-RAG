"""Configuration utilities for DMCV-RAG."""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

try:
    import yaml
except ImportError:
    yaml = None


class ConfigurationError(ValueError):
    """Invalid configuration or override."""


def set_config_value(config: Dict[str, Any], key: str, value: Any) -> None:
    """Set a nested configuration value using dot notation."""
    parts = key.split(".")

    if not all(parts):
        raise ConfigurationError(f"Invalid configuration key: {key!r}")

    current = config

    for part in parts[:-1]:
        if part not in current:
            current[part] = {}
        elif not isinstance(current[part], dict):
            raise ConfigurationError(
                f"Cannot create nested key '{key}': '{part}' is not a mapping"
            )
        current = current[part]

    current[parts[-1]] = value


def get_config_value(
    config: Mapping[str, Any],
    key: str,
    default: Any = None,
) -> Any:
    """Get a nested configuration value using dot notation."""
    current: Any = config

    for part in key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return default
        current = current[part]

    return current


def parse_override_value(value: str) -> Any:
    """Parse a command-line override value."""
    if yaml is not None:
        return yaml.safe_load(value)

    lowered = value.lower()

    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None

    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def parse_overrides(values: Optional[Sequence[str]]) -> Dict[str, Any]:
    """Parse KEY=VALUE arguments into nested dictionaries."""
    overrides: Dict[str, Any] = {}

    for item in values or []:
        if "=" not in item:
            raise ConfigurationError(
                f"Invalid override {item!r}; expected KEY=VALUE"
            )

        key, raw_value = item.split("=", 1)
        key = key.strip()

        if not key:
            raise ConfigurationError("Override key cannot be empty")

        set_config_value(
            overrides,
            key,
            parse_override_value(raw_value.strip()),
        )

    return overrides


def load_config(
    path: str | Path,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Load YAML configuration and apply nested overrides."""
    if yaml is None:
        raise ImportError("Install PyYAML: pip install pyyaml")

    config_path = Path(path)

    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    if not isinstance(config, dict):
        raise ConfigurationError("Configuration root must be a mapping")

    config = copy.deepcopy(config)

    def merge(target: Dict[str, Any], source: Mapping[str, Any]) -> None:
        for key, value in source.items():
            if isinstance(value, Mapping) and isinstance(target.get(key), dict):
                merge(target[key], value)
            elif isinstance(value, Mapping):
                target[key] = {}
                merge(target[key], value)
            else:
                target[key] = copy.deepcopy(value)

    if overrides:
        merge(config, overrides)

    return config


def save_config(config: Mapping[str, Any], path: str | Path) -> Path:
    """Save configuration as YAML."""
    if yaml is None:
        raise ImportError("Install PyYAML: pip install pyyaml")

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(
            dict(config),
            file,
            sort_keys=False,
            allow_unicode=True,
        )

    return output_path


def validate_config(config: Mapping[str, Any]) -> None:
    """Validate essential DMCV-RAG configuration values."""
    if not isinstance(config, Mapping):
        raise ConfigurationError("Configuration must be a mapping")

    retrieval = config.get("retrieval", {})
    if retrieval is not None:
        if not isinstance(retrieval, Mapping):
            raise ConfigurationError("'retrieval' must be a mapping")

        top_k = retrieval.get("top_k")
        if top_k is not None and (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ConfigurationError("'retrieval.top_k' must be positive")

        depths = retrieval.get("candidate_depths")
        if depths is not None and (
            not isinstance(depths, (list, tuple))
            or not depths
            or any(
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 1
                for value in depths
            )
        ):
            raise ConfigurationError(
                "'retrieval.candidate_depths' must contain positive integers"
            )

    controller = config.get("controller", {})
    if controller is not None:
        if not isinstance(controller, Mapping):
            raise ConfigurationError("'controller' must be a mapping")

        iterations = controller.get(
            "max_iterations",
            controller.get("t_max"),
        )
        if iterations is not None and (
            not isinstance(iterations, int)
            or isinstance(iterations, bool)
            or iterations < 1
        ):
            raise ConfigurationError(
                "'controller.max_iterations' must be positive"
            )

    generation = config.get("generation", {})
    if generation is not None:
        if not isinstance(generation, Mapping):
            raise ConfigurationError("'generation' must be a mapping")

        tokens = generation.get("max_new_tokens")
        if tokens is not None and (
            not isinstance(tokens, int)
            or isinstance(tokens, bool)
            or tokens < 1
        ):
            raise ConfigurationError(
                "'generation.max_new_tokens' must be positive"
            )

    seed = config.get("seed")
    if seed is not None and (
        not isinstance(seed, int) or isinstance(seed, bool)
    ):
        raise ConfigurationError("'seed' must be an integer")


def load_config_from_args(
    config_path: str | Path,
    override_args: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Load, override, and validate configuration."""
    config = load_config(
        config_path,
        overrides=parse_overrides(override_args),
    )
    validate_config(config)
    return config


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    """Add standard configuration arguments."""
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
    )


def resolve_path(
    path: str | Path,
    base_dir: Optional[str | Path] = None,
) -> Path:
    """Resolve environment variables and relative paths."""
    resolved = Path(os.path.expandvars(str(path))).expanduser()

    if resolved.is_absolute():
        return resolved.resolve()

    root = Path(base_dir).expanduser() if base_dir else Path.cwd()
    return (root / resolved).resolve()


load_yaml_config = load_config
get_nested_config = get_config_value
set_nested_config = set_config_value
