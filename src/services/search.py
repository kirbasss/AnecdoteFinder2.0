from __future__ import annotations

from collections.abc import Sequence

from ml.embeddings import TextEmbedder
from ml.retrieval import FaissVectorIndex, SearchHit, VectorIndex
from ml.vectors import FloatArray


class SearchService:
    def __init__(self, *, embedder: TextEmbedder, index: VectorIndex) -> None:
        self._embedder = embedder
        self._index = index

    def warm_up(self) -> None:
        if isinstance(self._index, FaissVectorIndex):
            self._index.warm_up()

    async def search_hits(
        self,
        query: str,
        limit: int = 10,
        offset: int = 0,
    ) -> list[SearchHit]:
        normalized_query = query.strip()
        if not normalized_query or limit <= 0:
            return []
        if offset < 0:
            msg = "Search offset must be non-negative"
            raise ValueError(msg)

        query_vector = self._embedder.encode([normalized_query], batch_size=1)[0]
        hits = self._index.search_by_vector(query_vector, limit=limit + offset)
        return hits[offset : offset + limit]

    async def search_vector_hits(
        self,
        vector: FloatArray,
        limit: int = 10,
        offset: int = 0,
    ) -> list[SearchHit]:
        if limit <= 0:
            return []
        if offset < 0:
            msg = "Search offset must be non-negative"
            raise ValueError(msg)

        hits = self._index.search_by_vector(vector, limit=limit + offset)
        return hits[offset : offset + limit]

    def get_joke_vector(self, joke_id: int) -> FloatArray:
        return self._index.get_vector(joke_id)

    async def search(self, query: str, limit: int = 10, offset: int = 0) -> list[int]:
        return [
            hit.joke_id
            for hit in await self.search_hits(query, limit=limit, offset=offset)
        ]

    async def search_within_hits(
        self,
        query: str,
        *,
        joke_ids: Sequence[int],
        limit: int = 10,
        offset: int = 0,
    ) -> list[SearchHit]:
        normalized_query = query.strip()
        if not normalized_query or limit <= 0:
            return []
        if offset < 0:
            msg = "Search offset must be non-negative"
            raise ValueError(msg)

        query_vector = self._embedder.encode([normalized_query], batch_size=1)[0]
        return self._index.rank_by_vector(
            query_vector,
            joke_ids=joke_ids,
            limit=limit,
            offset=offset,
        )

    async def search_within(
        self,
        query: str,
        *,
        joke_ids: Sequence[int],
        limit: int = 10,
        offset: int = 0,
    ) -> list[int]:
        return [
            hit.joke_id
            for hit in await self.search_within_hits(
                query,
                joke_ids=joke_ids,
                limit=limit,
                offset=offset,
            )
        ]

    async def similar_hits(
        self,
        joke_id: int,
        limit: int = 10,
        offset: int = 0,
    ) -> list[SearchHit]:
        if limit <= 0:
            return []
        if offset < 0:
            msg = "Similar search offset must be non-negative"
            raise ValueError(msg)

        hits = self._index.similar(joke_id, limit=limit + offset)
        return hits[offset : offset + limit]

    async def similar(self, joke_id: int, limit: int = 10, offset: int = 0) -> list[int]:
        return [
            hit.joke_id
            for hit in await self.similar_hits(joke_id, limit=limit, offset=offset)
        ]
