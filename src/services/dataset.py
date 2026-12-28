from __future__ import annotations

import csv
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.text import normalize_joke_text, normalize_text_key
from services.joke_quality import assess_joke_quality

_TEXT_SPLIT_RE = re.compile(r"\n\s*\n")


class DatasetFormatError(ValueError):
    """Raised when a dataset file cannot be parsed as jokes."""


@dataclass(frozen=True)
class RawJoke:
    text: str
    source: str | None = None


@dataclass(frozen=True)
class CleanJoke:
    text: str
    source: str | None = None


@dataclass(frozen=True)
class DatasetStats:
    input_count: int
    accepted_count: int
    duplicate_count: int
    skipped_empty_count: int
    skipped_too_short_count: int
    skipped_too_long_count: int
    skipped_low_quality_count: int


@dataclass(frozen=True)
class DatasetBuildResult:
    jokes: list[CleanJoke]
    stats: DatasetStats


def load_joke_dataset(
    path: Path,
    *,
    text_column: str = "text",
    source_column: str = "source",
    default_source: str | None = None,
    min_length: int = 10,
    max_length: int = 5000,
    quality_filter: bool = True,
) -> DatasetBuildResult:
    raw_jokes = load_raw_jokes(
        path,
        text_column=text_column,
        source_column=source_column,
        default_source=default_source,
    )
    return build_joke_dataset(
        raw_jokes,
        min_length=min_length,
        max_length=max_length,
        quality_filter=quality_filter,
    )


def load_raw_jokes(
    path: Path,
    *,
    text_column: str = "text",
    source_column: str = "source",
    default_source: str | None = None,
) -> list[RawJoke]:
    if not path.exists():
        msg = f"Dataset file does not exist: {path}"
        raise FileNotFoundError(msg)

    suffix = path.suffix.lower()
    if suffix == ".txt":
        return _load_txt(path, default_source=default_source)
    if suffix == ".csv":
        return _load_csv(
            path,
            text_column=text_column,
            source_column=source_column,
            default_source=default_source,
        )
    if suffix == ".json":
        return _load_json(
            path,
            text_column=text_column,
            source_column=source_column,
            default_source=default_source,
        )
    if suffix == ".jsonl":
        return _load_jsonl(
            path,
            text_column=text_column,
            source_column=source_column,
            default_source=default_source,
        )

    msg = f"Unsupported dataset format: {suffix or '<none>'}"
    raise DatasetFormatError(msg)


def raw_jokes_from_records(
    records: Iterable[Any],
    *,
    text_column: str = "text",
    source_column: str = "source",
    conversation_column: str = "conversations",
    default_source: str | None = None,
) -> list[RawJoke]:
    return list(
        _raw_jokes_from_json_items(
            records,
            text_column=text_column,
            source_column=source_column,
            conversation_column=conversation_column,
            default_source=default_source,
        ),
    )


def build_joke_dataset(
    raw_jokes: Sequence[RawJoke],
    *,
    min_length: int = 10,
    max_length: int = 5000,
    quality_filter: bool = True,
) -> DatasetBuildResult:
    jokes: list[CleanJoke] = []
    seen_keys: set[str] = set()
    duplicate_count = 0
    skipped_empty_count = 0
    skipped_too_short_count = 0
    skipped_too_long_count = 0
    skipped_low_quality_count = 0

    for raw_joke in raw_jokes:
        text = normalize_joke_text(raw_joke.text)
        if not text:
            skipped_empty_count += 1
            continue
        if len(text) < min_length:
            skipped_too_short_count += 1
            continue
        if len(text) > max_length:
            skipped_too_long_count += 1
            continue
        if quality_filter and not assess_joke_quality(text, source=raw_joke.source).is_acceptable:
            skipped_low_quality_count += 1
            continue

        key = normalize_text_key(text)
        if key in seen_keys:
            duplicate_count += 1
            continue

        seen_keys.add(key)
        jokes.append(CleanJoke(text=text, source=_clean_source(raw_joke.source)))

    stats = DatasetStats(
        input_count=len(raw_jokes),
        accepted_count=len(jokes),
        duplicate_count=duplicate_count,
        skipped_empty_count=skipped_empty_count,
        skipped_too_short_count=skipped_too_short_count,
        skipped_too_long_count=skipped_too_long_count,
        skipped_low_quality_count=skipped_low_quality_count,
    )
    return DatasetBuildResult(jokes=jokes, stats=stats)


def _load_txt(path: Path, *, default_source: str | None) -> list[RawJoke]:
    content = path.read_text(encoding="utf-8-sig")
    blocks = [block.strip() for block in _TEXT_SPLIT_RE.split(content) if block.strip()]

    if len(blocks) <= 1:
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        if len(lines) > len(blocks):
            blocks = lines

    return [RawJoke(text=block, source=default_source) for block in blocks]


def _load_csv(
    path: Path,
    *,
    text_column: str,
    source_column: str,
    default_source: str | None,
) -> list[RawJoke]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or text_column not in reader.fieldnames:
            msg = f"CSV dataset must contain a '{text_column}' column"
            raise DatasetFormatError(msg)

        return [
            RawJoke(
                text=row.get(text_column, ""),
                source=row.get(source_column) or default_source,
            )
            for row in reader
        ]


def _load_json(
    path: Path,
    *,
    text_column: str,
    source_column: str,
    default_source: str | None,
) -> list[RawJoke]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict) and isinstance(data.get("jokes"), list):
        data = data["jokes"]
    if not isinstance(data, list):
        msg = "JSON dataset must be a list or an object with a 'jokes' list"
        raise DatasetFormatError(msg)

    return list(
        _raw_jokes_from_json_items(
            data,
            text_column=text_column,
            source_column=source_column,
            default_source=default_source,
        ),
    )


def _load_jsonl(
    path: Path,
    *,
    text_column: str,
    source_column: str,
    default_source: str | None,
) -> list[RawJoke]:
    items: list[Any] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError as exc:
            msg = f"Invalid JSON on line {line_number}: {exc.msg}"
            raise DatasetFormatError(msg) from exc

    return list(
        _raw_jokes_from_json_items(
            items,
            text_column=text_column,
            source_column=source_column,
            default_source=default_source,
        ),
    )


def _raw_jokes_from_json_items(
    items: Iterable[Any],
    *,
    text_column: str,
    source_column: str,
    conversation_column: str = "conversations",
    default_source: str | None = None,
) -> Iterable[RawJoke]:
    for item in items:
        if isinstance(item, str):
            yield RawJoke(text=item, source=default_source)
            continue

        if isinstance(item, dict):
            value = item.get(text_column)
            if value is None:
                value = _joke_text_from_conversation(item.get(conversation_column))
            if value is None:
                msg = (
                    f"JSON joke object must contain a '{text_column}' field "
                    f"or a supported '{conversation_column}' conversation"
                )
                raise DatasetFormatError(msg)
            yield RawJoke(
                text=str(value),
                source=_clean_source(item.get(source_column)) or default_source,
            )
            continue

        msg = "JSON dataset items must be strings or objects"
        raise DatasetFormatError(msg)


def _joke_text_from_conversation(value: object | None) -> str | None:
    if value is None:
        return None

    conversation = _coerce_conversation(value)
    if conversation is None:
        return None

    fallback_text: str | None = None
    for message in conversation:
        if not isinstance(message, dict):
            continue

        text = _message_text(message)
        if text is None:
            continue

        fallback_text = text
        role = str(message.get("from") or message.get("role") or "").casefold()
        if role in {"gpt", "assistant", "bot"}:
            return text

    return fallback_text


def _coerce_conversation(value: object) -> list[Any] | None:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, list) else None
    return None


def _message_text(message: dict[Any, Any]) -> str | None:
    value = message.get("value") or message.get("content") or message.get("text")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _clean_source(source: object | None) -> str | None:
    if source is None:
        return None
    cleaned = str(source).strip()
    return cleaned or None
