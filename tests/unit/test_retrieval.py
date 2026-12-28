from __future__ import annotations

import numpy as np
import pytest

from ml.retrieval import JokeVectorNotFoundError, NumpyVectorIndex
from ml.vectors import as_float_matrix, as_float_vector


def test_numpy_index_searches_by_cosine_similarity() -> None:
    index = NumpyVectorIndex(
        embeddings=as_float_matrix([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]]),
        joke_ids=[1, 2, 3],
    )

    hits = index.search_by_vector(as_float_vector([1.0, 0.0]), limit=2)

    assert [hit.joke_id for hit in hits] == [1, 2]
    assert hits[0].rank == 1
    assert np.isclose(hits[0].score, 1.0)


def test_numpy_index_similar_excludes_source_joke() -> None:
    index = NumpyVectorIndex(
        embeddings=as_float_matrix([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]),
        joke_ids=[1, 2, 3],
    )

    hits = index.similar(1, limit=2)

    assert [hit.joke_id for hit in hits] == [2, 3]
    assert [hit.rank for hit in hits] == [1, 2]


def test_numpy_index_similar_rejects_unknown_joke_id() -> None:
    index = NumpyVectorIndex(
        embeddings=as_float_matrix([[1.0, 0.0]]),
        joke_ids=[1],
    )

    with pytest.raises(JokeVectorNotFoundError):
        index.similar(99)


def test_numpy_index_get_vector_by_joke_id() -> None:
    index = NumpyVectorIndex(
        embeddings=as_float_matrix([[2.0, 0.0], [0.0, 3.0]]),
        joke_ids=[1, 2],
    )

    vector = index.get_vector(1)

    assert np.allclose(vector, [1.0, 0.0])


def test_numpy_index_ranks_subset_by_cosine_similarity() -> None:
    index = NumpyVectorIndex(
        embeddings=as_float_matrix([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]),
        joke_ids=[1, 2, 3],
    )

    hits = index.rank_by_vector(
        as_float_vector([1.0, 0.0]),
        joke_ids=[3, 2],
        limit=2,
    )

    assert [hit.joke_id for hit in hits] == [2, 3]
    assert [hit.rank for hit in hits] == [1, 2]


def test_numpy_index_ranks_subset_with_offset() -> None:
    index = NumpyVectorIndex(
        embeddings=as_float_matrix([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]]),
        joke_ids=[1, 2, 3],
    )

    hits = index.rank_by_vector(
        as_float_vector([1.0, 0.0]),
        joke_ids=[1, 2, 3],
        limit=1,
        offset=1,
    )

    assert [hit.joke_id for hit in hits] == [2]
    assert hits[0].rank == 2
