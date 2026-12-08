"""
File input/output utilities for DMCV-RAG.
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Union


PathLike = Union[str, Path]


def ensure_dir(path: PathLike) -> Path:
    """Create a directory if it does not exist."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def read_json(path: PathLike) -> Any:
    """Read a JSON file."""
    file_path = Path(path)

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(
    data: Any,
    path: PathLike,
    indent: int = 2,
) -> Path:
    """Write JSON data using UTF-8 encoding."""
    file_path = Path(path)
    ensure_dir(file_path.parent)

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=indent,
        )
        file.write("\n")

    return file_path


def read_jsonl(path: PathLike) -> List[Dict[str, Any]]:
    """Read JSON Lines records with line-specific error reporting."""
    file_path = Path(path)

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    records = []

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at {file_path}:{line_number}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected an object at {file_path}:{line_number}"
                )

            records.append(record)

    return records


def write_jsonl(
    records: Iterable[Dict[str, Any]],
    path: PathLike,
) -> Path:
    """Write dictionaries as JSON Lines records."""
    file_path = Path(path)
    ensure_dir(file_path.parent)

    with file_path.open("w", encoding="utf-8") as file:
        for index, record in enumerate(records, start=1):
            if not isinstance(record, dict):
                raise TypeError(
                    f"Record {index} must be a dictionary"
                )

            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    return file_path


def read_csv(
    path: PathLike,
    encoding: str = "utf-8",
) -> List[Dict[str, str]]:
    """Read a CSV file as dictionaries."""
    file_path = Path(path)

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    with file_path.open(
        "r",
        encoding=encoding,
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def write_csv(
    records: Iterable[Dict[str, Any]],
    path: PathLike,
    fieldnames: List[str] = None,
) -> Path:
    """Write dictionaries to CSV."""
    file_path = Path(path)
    ensure_dir(file_path.parent)

    records = list(records)

    if fieldnames is None:
        if not records:
            raise ValueError(
                "fieldnames are required when writing empty CSV data"
            )

        fieldnames = list(records[0].keys())

    if not fieldnames:
        raise ValueError("CSV fieldnames cannot be empty")

    with file_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(records)

    return file_path
