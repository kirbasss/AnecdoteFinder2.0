from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from ml.vectors import FloatArray


class VectorIndexError(ValueError):
    """Base error for vector index operations."""


class JokeVectorNotFoundError(VectorIndexError):
    """Raised when a joke id has no vector in the loaded index."""


@dataclass(frozen=True)
class SearchHit:
    joke_id: int
    score: float
    rank: int


class VectorIndex(Protocol):
    def search_by_vector(self, vector: FloatArray, *, limit: int = 10) -> list[SearchHit]:
        ...

    def get_vector(self, joke_id: int) -> FloatArray:
        ...

    def rank_by_vector(
        self,
        vector: FloatArray,
        *,
        joke_ids: Sequence[int],
        limit: int = 10,
        offset: int = 0,
    ) -> list[SearchHit]:
        ...

    def similar(self, joke_id: int, *, limit: int = 10) -> list[SearchHit]:
        ...
