from __future__ import annotations

import numpy as np

from ml.retrieval import SearchHit
from ml.vectors import FloatArray, normalize_vectors


def diversify_hits(
    hits: list[SearchHit],
    *,
    vectors: list[FloatArray],
    previous: list[FloatArray],
    limit: int,
    penalty: float = 0.25,
) -> list[SearchHit]:
    """Greedy MMR in baseline order. Preserve the original model scores."""
    if len(hits) != len(vectors):
        raise ValueError("Each hit needs a matching embedding")
    if not hits or limit <= 0:
        return []
    if penalty == 0:
        return hits[:limit]

    matrix = normalize_vectors(vectors)
    # Use rank decay because FAISS similarities and LambdaRank margins differ in scale.
    relevance = np.exp(-np.arange(len(hits)) / 40.0)
    closest = np.zeros(len(hits), dtype=np.float32)
    if previous:
        closest = np.maximum(closest, (matrix @ normalize_vectors(previous).T).max(axis=1))

    selected: list[SearchHit] = []
    for _ in range(min(limit, len(hits))):
        position = int(np.argmax(relevance - penalty * closest))
        selected.append(hits[position])
        relevance[position] = -np.inf
        closest = np.maximum(closest, matrix @ matrix[position])
    return selected
