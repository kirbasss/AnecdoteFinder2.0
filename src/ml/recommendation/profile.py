from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import numpy as np

from ml.vectors import FloatArray, as_float_vector, normalize_vector


def recent_like_weights(timestamps: Sequence[datetime]) -> list[float]:
    """Halve the weight every 30 newer likes. Simultaneous ratings have equal weight."""
    newer_counts: dict[datetime, int] = {}
    for i, time in enumerate(sorted(timestamps, reverse=True)):
        newer_counts.setdefault(time, i)
    return [0.5 ** (newer_counts[time] / 30.0) for time in timestamps]


def adaptive_negative_weight(dislike_count: int, maximum: float = 0.35) -> float:
    return maximum * dislike_count / (dislike_count + 10)


def build_recommendation_profile_vector(
    *,
    liked_vectors: list[FloatArray],
    disliked_vectors: list[FloatArray],
    negative_weight: float,
    liked_weights: list[float] | None = None,
) -> FloatArray | None:
    if not liked_vectors and not disliked_vectors:
        return None

    positive_profile = None
    if liked_vectors:
        positive_profile = as_float_vector(
            np.average(np.vstack(liked_vectors), weights=liked_weights, axis=0)
        )
    negative_profile = _mean_vector(disliked_vectors) if disliked_vectors else None

    if positive_profile is None:
        if negative_profile is None:
            return None
        raw_profile = -negative_weight * negative_profile
    elif negative_profile is None:
        raw_profile = positive_profile
    else:
        raw_profile = positive_profile - negative_weight * negative_profile

    profile = as_float_vector(raw_profile)
    if float(np.linalg.norm(profile)) <= 1e-12:
        return None
    return normalize_vector(profile)


def _mean_vector(vectors: list[FloatArray]) -> FloatArray:
    return as_float_vector(np.mean(np.vstack(vectors), axis=0))
