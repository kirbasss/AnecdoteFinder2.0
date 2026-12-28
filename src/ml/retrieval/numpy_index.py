from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ml.retrieval.base import JokeVectorNotFoundError, SearchHit
from ml.vectors import FloatArray, as_float_vector, normalize_vector, normalize_vectors


class NumpyVectorIndex:
    def __init__(self, *, embeddings: FloatArray, joke_ids: list[int]) -> None:
        if len(joke_ids) != int(embeddings.shape[0]):
            msg = "Joke id count must match embedding row count"
            raise ValueError(msg)
        if len(set(joke_ids)) != len(joke_ids):
            msg = "Joke ids must be unique"
            raise ValueError(msg)

        self._embeddings = normalize_vectors(embeddings)
        self._joke_ids = joke_ids
        self._row_by_joke_id = {joke_id: row for row, joke_id in enumerate(joke_ids)}

    def search_by_vector(self, vector: FloatArray, *, limit: int = 10) -> list[SearchHit]:
        if limit <= 0 or not self._joke_ids:
            return []

        query = normalize_vector(vector)
        scores = self._embeddings @ query
        row_limit = min(limit, len(self._joke_ids))
        ordered_rows = np.argsort(-scores)[:row_limit]

        return [
            SearchHit(
                joke_id=self._joke_ids[int(row)],
                score=float(scores[int(row)]),
                rank=rank,
            )
            for rank, row in enumerate(ordered_rows, start=1)
        ]

    def get_vector(self, joke_id: int) -> FloatArray:
        if joke_id not in self._row_by_joke_id:
            msg = f"Joke vector not found: {joke_id}"
            raise JokeVectorNotFoundError(msg)
        return as_float_vector(self._embeddings[self._row_by_joke_id[joke_id]].copy())

    def rank_by_vector(
        self,
        vector: FloatArray,
        *,
        joke_ids: Sequence[int],
        limit: int = 10,
        offset: int = 0,
    ) -> list[SearchHit]:
        if limit <= 0:
            return []
        if offset < 0:
            msg = "Offset must be non-negative"
            raise ValueError(msg)

        candidate_rows: list[int] = []
        candidate_joke_ids: list[int] = []
        seen_joke_ids: set[int] = set()
        for joke_id in joke_ids:
            if joke_id in seen_joke_ids or joke_id not in self._row_by_joke_id:
                continue
            seen_joke_ids.add(joke_id)
            candidate_joke_ids.append(joke_id)
            candidate_rows.append(self._row_by_joke_id[joke_id])

        if not candidate_rows:
            return []

        query = normalize_vector(vector)
        candidate_matrix = self._embeddings[candidate_rows]
        scores = candidate_matrix @ query
        ordered_candidate_indexes = np.lexsort((np.asarray(candidate_joke_ids), -scores))
        selected_indexes = ordered_candidate_indexes[offset : offset + limit]

        return [
            SearchHit(
                joke_id=candidate_joke_ids[int(candidate_index)],
                score=float(scores[int(candidate_index)]),
                rank=offset + relative_rank,
            )
            for relative_rank, candidate_index in enumerate(selected_indexes, start=1)
        ]

    def similar(self, joke_id: int, *, limit: int = 10) -> list[SearchHit]:
        if limit <= 0:
            return []
        if joke_id not in self._row_by_joke_id:
            msg = f"Joke vector not found: {joke_id}"
            raise JokeVectorNotFoundError(msg)

        row = self._row_by_joke_id[joke_id]
        hits = self.search_by_vector(self._embeddings[row], limit=limit + 1)
        filtered_hits = [hit for hit in hits if hit.joke_id != joke_id][:limit]
        return [
            SearchHit(joke_id=hit.joke_id, score=hit.score, rank=rank)
            for rank, hit in enumerate(filtered_hits, start=1)
        ]
