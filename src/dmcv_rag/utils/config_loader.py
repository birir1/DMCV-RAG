"""
Configuration loading utilities for DMCV-RAG.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml


PathLike = Union[str, Path]


class ConfigurationError(ValueError):
    """Raised when a configuration file is missing or invalid."""


class ConfigLoader:
    """Load and access YAML configuration files."""

    def __init__(self, config_dir: Optional[PathLike] = None):
        self.project_root = Path(__file__).resolve().parents[3]
        self.config_dir = (
            Path(config_dir).resolve()
            if config_dir is not None
            else self.project_root / "configs"
        )

    def load(self, filename: str) -> Dict[str, Any]:
        """Load a YAML file and return its mapping."""
        path = Path(filename)

        if not path.is_absolute():
            path = self.config_dir / path

        if not path.is_file():
            raise ConfigurationError(
                f"Configuration file not found: {path}"
            )

        try:
            with path.open("r", encoding="utf-8") as file:
                data = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            raise ConfigurationError(
                f"Invalid YAML in {path}: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise ConfigurationError(
                f"Expected a YAML mapping in {path}"
            )

        return data

    @staticmethod
    def get(
        config: Dict[str, Any],
        key: str,
        default: Any = None,
        required: bool = False,
    ) -> Any:
        """Read a nested value using dot notation."""
        value: Any = config

        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                if required:
                    raise ConfigurationError(
                        f"Required configuration key is missing: {key}"
                    )
                return default

            value = value[part]

        return value

    def resolve_path(self, value: PathLike) -> Path:
        """Resolve a project-relative path."""
        path = Path(value)

        if path.is_absolute():
            return path

        return (self.project_root / path).resolve()

    def load_all(self) -> Dict[str, Dict[str, Any]]:
        """Load the principal project configuration files."""
        filenames = [
            "model_config.yaml",
            "dataset_config.yaml",
            "controller_config.yaml",
            "training_config.yaml",
            "evaluation_config.yaml",
            "generation_config.yaml",
            "experiment_config.yaml",
            "paths.yaml",
            "benchmark_config.yaml",
        ]

        return {
            Path(filename).stem: self.load(filename)
            for filename in filenames
        }


def load_config(
    filename: str,
    config_dir: Optional[PathLike] = None,
) -> Dict[str, Any]:
    """Convenience function for loading one configuration file."""
    return ConfigLoader(config_dir=config_dir).load(filename)


def get_config_value(
    config: Dict[str, Any],
    key: str,
    default: Any = None,
    required: bool = False,
) -> Any:
    """Convenience function for nested configuration access."""
    return ConfigLoader.get(
        config=config,
        key=key,
        default=default,
        required=required,
    )
