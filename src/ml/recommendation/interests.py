from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ml.vectors import FloatArray, normalize_vector, normalize_vectors


@dataclass(frozen=True)
class Interest:
    center: FloatArray
    share: float


def cluster_likes(vectors: Sequence[FloatArray]) -> tuple[Interest, ...]:
    if len(vectors) < 6:
        return ()
    matrix = normalize_vectors(vectors)
    # Stable input order makes training and serving independent of DB row order.
    unique, counts = np.unique(matrix, axis=0, return_counts=True)
    if len(unique) < 3:
        return ()

    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        model = KMeans(n_clusters=3, random_state=42, n_init=10).fit(
            unique,
            sample_weight=counts,
        )
    return tuple(
        Interest(normalize_vector(center), float(counts[model.labels_ == i].sum() / len(matrix)))
        for i, center in enumerate(model.cluster_centers_)
        if np.linalg.norm(center) > 1e-8
    )
