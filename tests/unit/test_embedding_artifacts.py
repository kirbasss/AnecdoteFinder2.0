from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml.embeddings import (
    EmbeddingArtifactError,
    HashingTextEmbedder,
    load_embedding_artifacts,
    save_embedding_artifacts,
)
from ml.vectors import as_float_matrix


def test_hashing_embedder_is_deterministic_and_normalized() -> None:
    embedder = HashingTextEmbedder(dimension=16)

    first = embedder.encode(["joke about work"])
    second = embedder.encode(["joke about work"])

    assert np.allclose(first, second)
    assert np.isclose(np.linalg.norm(first[0]), 1.0)


def test_save_and_load_embedding_artifacts(tmp_path: Path) -> None:
    embeddings_path = tmp_path / "jokes.npy"
    joke_ids_path = tmp_path / "joke_ids.json"
    embeddings = as_float_matrix([[1.0, 0.0], [0.0, 1.0]])

    save_embedding_artifacts(
        embeddings=embeddings,
        joke_ids=[10, 20],
        embeddings_path=embeddings_path,
        joke_ids_path=joke_ids_path,
    )
    loaded = load_embedding_artifacts(
        embeddings_path=embeddings_path,
        joke_ids_path=joke_ids_path,
    )

    assert loaded.joke_ids == [10, 20]
    assert loaded.joke_count == 2
    assert loaded.embedding_dim == 2
    assert np.allclose(loaded.embeddings, embeddings)


def test_embedding_artifacts_reject_count_mismatch(tmp_path: Path) -> None:
    embeddings_path = tmp_path / "jokes.npy"
    joke_ids_path = tmp_path / "joke_ids.json"
    np.save(embeddings_path, np.array([[1.0, 0.0]], dtype=np.float32))
    joke_ids_path.write_text('{"joke_ids": [1, 2]}', encoding="utf-8")

    with pytest.raises(EmbeddingArtifactError, match="does not match"):
        load_embedding_artifacts(
            embeddings_path=embeddings_path,
            joke_ids_path=joke_ids_path,
        )

