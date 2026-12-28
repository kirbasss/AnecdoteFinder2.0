from __future__ import annotations

import numpy as np

from ml.vectors import FloatArray, as_float_vector, normalize_vector


def build_recommendation_profile_vector(
    *,
    liked_vectors: list[FloatArray],
    disliked_vectors: list[FloatArray],
    negative_weight: float,
) -> FloatArray | None:
    if not liked_vectors and not disliked_vectors:
        return None

    positive_profile = _mean_vector(liked_vectors) if liked_vectors else None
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
