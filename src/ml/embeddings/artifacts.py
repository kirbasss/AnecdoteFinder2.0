from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ml.vectors import FloatArray, as_float_matrix


class EmbeddingArtifactError(ValueError):
    """Raised when embedding artifacts are missing or internally inconsistent."""


@dataclass(frozen=True)
class EmbeddingArtifacts:
    embeddings: FloatArray
    joke_ids: list[int]

    @property
    def embedding_dim(self) -> int:
        return int(self.embeddings.shape[1])

    @property
    def joke_count(self) -> int:
        return len(self.joke_ids)


def save_embedding_artifacts(
    *,
    embeddings: FloatArray,
    joke_ids: list[int],
    embeddings_path: Path,
    joke_ids_path: Path,
) -> None:
    checked_embeddings = as_float_matrix(embeddings)
    _validate_joke_ids(joke_ids, expected_count=int(checked_embeddings.shape[0]))

    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    joke_ids_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(embeddings_path, checked_embeddings)
    joke_ids_path.write_text(
        json.dumps(
            {
                "joke_ids": joke_ids,
                "joke_count": len(joke_ids),
                "embedding_dim": int(checked_embeddings.shape[1]),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def load_embedding_artifacts(
    *,
    embeddings_path: Path,
    joke_ids_path: Path,
) -> EmbeddingArtifacts:
    if not embeddings_path.exists():
        msg = f"Embeddings file does not exist: {embeddings_path}"
        raise FileNotFoundError(msg)
    if not joke_ids_path.exists():
        msg = f"Joke id mapping file does not exist: {joke_ids_path}"
        raise FileNotFoundError(msg)

    embeddings = as_float_matrix(np.load(embeddings_path))
    joke_ids = load_joke_ids(joke_ids_path)
    _validate_joke_ids(joke_ids, expected_count=int(embeddings.shape[0]))

    return EmbeddingArtifacts(embeddings=embeddings, joke_ids=joke_ids)


def load_joke_ids(path: Path) -> list[int]:
    raw_data: Any = json.loads(path.read_text(encoding="utf-8"))
    raw_joke_ids = raw_data.get("joke_ids") if isinstance(raw_data, dict) else raw_data

    if not isinstance(raw_joke_ids, list):
        msg = "Joke id mapping must be a JSON list or an object with a 'joke_ids' list"
        raise EmbeddingArtifactError(msg)

    try:
        return [int(joke_id) for joke_id in raw_joke_ids]
    except (TypeError, ValueError) as exc:
        msg = "Joke id mapping contains non-integer values"
        raise EmbeddingArtifactError(msg) from exc


def _validate_joke_ids(joke_ids: list[int], *, expected_count: int) -> None:
    if len(joke_ids) != expected_count:
        msg = f"Joke id count {len(joke_ids)} does not match embeddings count {expected_count}"
        raise EmbeddingArtifactError(msg)
    if len(set(joke_ids)) != len(joke_ids):
        msg = "Joke id mapping contains duplicates"
        raise EmbeddingArtifactError(msg)
