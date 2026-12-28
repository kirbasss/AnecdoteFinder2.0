from __future__ import annotations

import importlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from core.config import configure_ml_environment
from services.dataset import RawJoke, load_raw_jokes, raw_jokes_from_records

DEFAULT_HF_DATA_FILES: tuple[str, ...] = (
    "dataset.json",
    "data.json",
    "train.json",
    "train.jsonl",
    "dataset.csv",
    "train.csv",
)
RAW_FIRST_DATA_FILE_BY_DATASET: dict[str, str] = {
    "IgorVolochay/russian_jokes": "dataset.json",
}


class HuggingFaceDatasetUnavailableError(RuntimeError):
    """Raised when Hugging Face dataset loading is requested without datasets installed."""


def load_huggingface_jokes(
    *,
    dataset_name: str,
    split: str,
    config_name: str | None = None,
    revision: str | None = None,
    data_file: str | None = None,
    text_column: str = "text",
    source_column: str = "source",
    conversation_column: str = "conversations",
    default_source: str | None = None,
    limit: int | None = None,
) -> list[RawJoke]:
    if limit is not None and limit <= 0:
        msg = "HF dataset limit must be positive"
        raise ValueError(msg)

    configure_ml_environment()
    raw_data_file = data_file or RAW_FIRST_DATA_FILE_BY_DATASET.get(dataset_name)
    if raw_data_file is not None:
        return _load_with_hub_download(
            dataset_name=dataset_name,
            revision=revision,
            data_file=raw_data_file,
            text_column=text_column,
            source_column=source_column,
            default_source=default_source or dataset_name,
            previous_error=None,
            limit=limit,
        )

    try:
        return _load_with_datasets(
            dataset_name=dataset_name,
            split=split,
            config_name=config_name,
            revision=revision,
            text_column=text_column,
            source_column=source_column,
            conversation_column=conversation_column,
            default_source=default_source or dataset_name,
            limit=limit,
        )
    except Exception as exc:
        return _load_with_hub_download(
            dataset_name=dataset_name,
            revision=revision,
            data_file=data_file,
            text_column=text_column,
            source_column=source_column,
            default_source=default_source or dataset_name,
            previous_error=exc,
            limit=limit,
        )


def _load_with_datasets(
    *,
    dataset_name: str,
    split: str,
    config_name: str | None,
    revision: str | None,
    text_column: str,
    source_column: str,
    conversation_column: str,
    default_source: str,
    limit: int | None,
) -> list[RawJoke]:
    datasets = _import_datasets()
    dataset = datasets.load_dataset(
        path=dataset_name,
        name=config_name,
        split=split,
        revision=revision,
    )
    return raw_jokes_from_records(
        _limited_records(dataset, limit=limit),
        text_column=text_column,
        source_column=source_column,
        conversation_column=conversation_column,
        default_source=default_source,
    )


def _load_with_hub_download(
    *,
    dataset_name: str,
    revision: str | None,
    data_file: str | None,
    text_column: str,
    source_column: str,
    default_source: str,
    previous_error: Exception | None,
    limit: int | None,
) -> list[RawJoke]:
    errors: list[str] = []
    for candidate_file in ([data_file] if data_file is not None else DEFAULT_HF_DATA_FILES):
        if candidate_file is None:
            continue
        try:
            path = _hf_hub_download(
                repo_id=dataset_name,
                filename=candidate_file,
                revision=revision,
            )
        except Exception as exc:
            errors.append(f"{candidate_file}: {exc}")
            continue

        raw_jokes = load_raw_jokes(
            Path(path),
            text_column=text_column,
            source_column=source_column,
            default_source=default_source,
        )
        return _limit_raw_jokes(raw_jokes, limit=limit)

    msg = (
        f"Could not load Hugging Face dataset '{dataset_name}' with datasets.load_dataset "
        "or raw file fallback. "
        f"load_dataset error: {previous_error or '<not used>'}. "
        f"raw file errors: {'; '.join(errors) or '<none>'}"
    )
    if previous_error is None:
        raise HuggingFaceDatasetUnavailableError(msg)
    raise HuggingFaceDatasetUnavailableError(msg) from previous_error


def _limited_records(dataset: Iterable[Any], *, limit: int | None) -> Iterable[Any]:
    if limit is None:
        return dataset

    return _take(dataset, limit=limit)


def _take(dataset: Iterable[Any], *, limit: int) -> Iterable[Any]:
    for index, item in enumerate(dataset):
        if index >= limit:
            break
        yield item


def _import_datasets() -> Any:
    try:
        return importlib.import_module("datasets")
    except ImportError as exc:
        msg = (
            "datasets is required for Hugging Face imports. "
            'Install it with: python -m pip install -e ".[ml]"'
        )
        raise HuggingFaceDatasetUnavailableError(msg) from exc


def _hf_hub_download(*, repo_id: str, filename: str, revision: str | None) -> str:
    try:
        huggingface_hub = importlib.import_module("huggingface_hub")
    except ImportError as exc:
        msg = (
            "huggingface_hub is required for raw Hugging Face file imports. "
            'Install it with: python -m pip install -e ".[ml]"'
        )
        raise HuggingFaceDatasetUnavailableError(msg) from exc

    return str(
        huggingface_hub.hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            revision=revision,
        ),
    )


def _limit_raw_jokes(raw_jokes: list[RawJoke], *, limit: int | None) -> list[RawJoke]:
    if limit is None:
        return raw_jokes
    return raw_jokes[:limit]
