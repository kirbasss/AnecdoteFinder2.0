from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ml.vectors import FloatArray, normalize_vector, normalize_vectors


@dataclass(frozen=True)
class Interest:
    center: FloatArray
    share: float


def cluster_likes(
    vectors: Sequence[FloatArray], *, fixed_three: bool = False,
) -> tuple[Interest, ...]:
    """Select the best separated interests, retaining k=3 for the blind control."""
    if len(vectors) < 6:
        return ()
    matrix = normalize_vectors(vectors)
    # Stable input order makes training and serving independent of DB row order.
    unique, counts = np.unique(matrix, axis=0, return_counts=True)
    if len(unique) < (3 if fixed_three else 2):
        return ()

    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from threadpoolctl import threadpool_limits

    # Bound both the number of searches and the quadratic silhouette calculation.
    upper = min(len(unique), 6, max(3, len(matrix) // 6))
    sizes = (3,) if fixed_three else range(2, upper + 1)
    sample = np.repeat(np.arange(len(unique)), counts)
    if len(sample) > 256:
        sample = np.random.default_rng(42).choice(sample, 256, replace=False)
    best = -np.inf
    model = None
    with threadpool_limits(limits=1):
        for size in sizes:
            candidate = KMeans(n_clusters=size, random_state=42, n_init=10).fit(
                unique, sample_weight=counts,
            )
            if fixed_three:
                model = candidate
                break
            labels = candidate.labels_[sample]
            if not 1 < len(set(labels)) < len(sample):
                continue
            score = silhouette_score(unique[sample], labels, metric="cosine")
            if score > best:
                best, model = score, candidate
    if model is None:
        return ()
    return tuple(
        Interest(normalize_vector(center), float(counts[model.labels_ == i].sum() / len(matrix)))
        for i, center in enumerate(model.cluster_centers_)
        if np.linalg.norm(center) > 1e-8
    )
