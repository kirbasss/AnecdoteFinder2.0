from __future__ import annotations

import importlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ml.embeddings.artifacts import load_joke_ids
from ml.retrieval.base import JokeVectorNotFoundError, SearchHit
from ml.vectors import FloatArray, as_float_vector, normalize_vector, normalize_vectors


class FaissVectorIndex:
    def __init__(self, *, index: Any, joke_ids: list[int]) -> None:
        index_size = int(index.ntotal)
        if index_size != len(joke_ids):
            msg = f"FAISS index rows {index_size} do not match joke ids {len(joke_ids)}"
            raise ValueError(msg)
        if len(set(joke_ids)) != len(joke_ids):
            msg = "Joke ids must be unique"
            raise ValueError(msg)

        self._index = index
        self._joke_ids = joke_ids
        self._row_by_joke_id = {joke_id: row for row, joke_id in enumerate(joke_ids)}

    def warm_up(self) -> None:
        """Touch mapped index pages once without loading the text encoder."""
        if self._joke_ids:
            self.search_by_vector(self.get_vector(self._joke_ids[0]), limit=1)

    def search_by_vector(self, vector: FloatArray, *, limit: int = 10) -> list[SearchHit]:
        if limit <= 0 or not self._joke_ids:
            return []

        query = np.expand_dims(normalize_vector(vector), axis=0)
        query = np.ascontiguousarray(query, dtype=np.float32)
        scores, rows = self._index.search(query, min(limit, len(self._joke_ids)))
        score_row = np.asarray(scores)[0]
        index_row = np.asarray(rows)[0]

        hits: list[SearchHit] = []
        for rank, row in enumerate(index_row, start=1):
            row_id = int(row)
            if row_id < 0:
                continue
            hits.append(
                SearchHit(
                    joke_id=self._joke_ids[row_id],
                    score=float(score_row[rank - 1]),
                    rank=len(hits) + 1,
                ),
            )
        return hits

    def get_vector(self, joke_id: int) -> FloatArray:
        if joke_id not in self._row_by_joke_id:
            msg = f"Joke vector not found: {joke_id}"
            raise JokeVectorNotFoundError(msg)
        row = self._row_by_joke_id[joke_id]
        return normalize_vector(as_float_vector(self._index.reconstruct(row)))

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

        candidate_vectors: list[FloatArray] = []
        candidate_joke_ids: list[int] = []
        seen_joke_ids: set[int] = set()
        for joke_id in joke_ids:
            if joke_id in seen_joke_ids or joke_id not in self._row_by_joke_id:
                continue
            seen_joke_ids.add(joke_id)
            row = self._row_by_joke_id[joke_id]
            candidate_joke_ids.append(joke_id)
            candidate_vectors.append(as_float_vector(self._index.reconstruct(row)))

        if not candidate_vectors:
            return []

        matrix = normalize_vectors(np.vstack(candidate_vectors))
        query = normalize_vector(vector)
        scores = matrix @ query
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
        source_vector = as_float_vector(self._index.reconstruct(row))
        hits = self.search_by_vector(source_vector, limit=limit + 1)
        filtered_hits = [hit for hit in hits if hit.joke_id != joke_id][:limit]
        return [
            SearchHit(joke_id=hit.joke_id, score=hit.score, rank=rank)
            for rank, hit in enumerate(filtered_hits, start=1)
        ]


def build_faiss_flat_index(embeddings: FloatArray) -> Any:
    faiss = _import_faiss()
    matrix = normalize_vectors(embeddings)
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)

    index = faiss.IndexFlatIP(int(matrix.shape[1]))
    index.add(matrix)
    return index


def save_faiss_index(index: Any, path: Path) -> None:
    faiss = _import_faiss()
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_faiss_vector_index(*, index_path: Path, joke_ids_path: Path) -> FaissVectorIndex:
    if not index_path.exists():
        msg = f"FAISS index file does not exist: {index_path}"
        raise FileNotFoundError(msg)

    faiss = _import_faiss()
    # Share the read-only flat vector pages across the bot, API and worker.
    flags = getattr(faiss, "IO_FLAG_MMAP_IFC", 0) | faiss.IO_FLAG_READ_ONLY
    index = faiss.read_index(str(index_path), flags)
    return FaissVectorIndex(index=index, joke_ids=load_joke_ids(joke_ids_path))


def _import_faiss() -> Any:
    try:
        return importlib.import_module("faiss")
    except ImportError as exc:
        msg = (
            "faiss-cpu is required for FAISS index operations. "
            "Install it with: python -m pip install -e \".[ml]\""
        )
        raise RuntimeError(msg) from exc
