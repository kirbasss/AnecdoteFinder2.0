from __future__ import annotations

from collections.abc import Sequence

from ml.embeddings import TextEmbedder
from ml.retrieval import NumpyVectorIndex
from ml.vectors import FloatArray, as_float_matrix
from services.search import SearchService


class StaticEmbedder:
    @property
    def model_name(self) -> str:
        return "static"

    def encode(self, texts: Sequence[str], *, batch_size: int = 32) -> FloatArray:
        del batch_size
        vectors = [[1.0, 0.0] if "work" in text else [0.0, 1.0] for text in texts]
        return as_float_matrix(vectors)


async def test_search_service_returns_ranked_joke_ids() -> None:
    embedder: TextEmbedder = StaticEmbedder()
    index = NumpyVectorIndex(
        embeddings=as_float_matrix([[1.0, 0.0], [0.0, 1.0]]),
        joke_ids=[10, 20],
    )
    service = SearchService(embedder=embedder, index=index)

    assert await service.search("work joke", limit=1) == [10]


async def test_search_service_returns_empty_for_blank_query() -> None:
    embedder: TextEmbedder = StaticEmbedder()
    index = NumpyVectorIndex(
        embeddings=as_float_matrix([[1.0, 0.0]]),
        joke_ids=[10],
    )
    service = SearchService(embedder=embedder, index=index)

    assert await service.search("   ", limit=10) == []


async def test_search_service_supports_offset() -> None:
    embedder: TextEmbedder = StaticEmbedder()
    index = NumpyVectorIndex(
        embeddings=as_float_matrix([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]),
        joke_ids=[10, 20, 30],
    )
    service = SearchService(embedder=embedder, index=index)

    assert await service.search("work joke", limit=1, offset=1) == [20]


async def test_search_service_searches_within_joke_ids() -> None:
    embedder: TextEmbedder = StaticEmbedder()
    index = NumpyVectorIndex(
        embeddings=as_float_matrix([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]]),
        joke_ids=[10, 20, 30],
    )
    service = SearchService(embedder=embedder, index=index)

    assert await service.search_within("work joke", joke_ids=[30, 20], limit=2) == [20, 30]
