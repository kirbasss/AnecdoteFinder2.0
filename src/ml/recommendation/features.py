from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ml.recommendation.interests import Interest, cluster_likes
from ml.recommendation.profile import build_recommendation_profile_vector
from ml.vectors import FloatArray, as_float_vector, normalize_vector

LEGACY_FEATURE_NAMES: tuple[str, ...] = (
    "user_joke_cosine_similarity",
    "max_liked_similarity",
    "mean_liked_similarity",
    "max_disliked_similarity",
    "mean_disliked_similarity",
)
FEATURE_NAMES = (
    *LEGACY_FEATURE_NAMES,
    "closest_interest_similarity",
    "interest_similarity_gap",
    "closest_interest_share",
)


@dataclass(frozen=True)
class RecommendationFeatureContext:
    liked_vectors: tuple[FloatArray, ...]
    disliked_vectors: tuple[FloatArray, ...]
    profile_vector: FloatArray | None
    interests: tuple[Interest, ...]


def build_recommendation_feature_context(
    *,
    liked_vectors: list[FloatArray],
    disliked_vectors: list[FloatArray],
    negative_weight: float,
    interests: tuple[Interest, ...] | None = None,
) -> RecommendationFeatureContext:
    return RecommendationFeatureContext(
        interests=cluster_likes(liked_vectors) if interests is None else interests,
        liked_vectors=tuple(normalize_vector(vector) for vector in liked_vectors),
        disliked_vectors=tuple(normalize_vector(vector) for vector in disliked_vectors),
        profile_vector=build_recommendation_profile_vector(
            liked_vectors=liked_vectors,
            disliked_vectors=disliked_vectors,
            negative_weight=negative_weight,
        ),
    )


def build_recommendation_feature_vector(
    *,
    joke_vector: FloatArray,
    context: RecommendationFeatureContext,
) -> FloatArray:
    normalized_joke_vector = normalize_vector(joke_vector)
    liked_similarities = _similarities(normalized_joke_vector, context.liked_vectors)
    disliked_similarities = _similarities(normalized_joke_vector, context.disliked_vectors)
    matches = sorted(
        ((_similarity(normalized_joke_vector, i.center), i.share) for i in context.interests),
        reverse=True,
    )
    best, share = matches[0] if matches else (0.0, 0.0)
    gap = best - matches[1][0] if len(matches) > 1 else 0.0

    return as_float_vector(
        [
            _similarity(normalized_joke_vector, context.profile_vector),
            max(liked_similarities, default=0.0),
            _mean(liked_similarities),
            max(disliked_similarities, default=0.0),
            _mean(disliked_similarities),
            best,
            gap,
            share,
        ],
    )


def _similarities(vector: FloatArray, candidates: tuple[FloatArray, ...]) -> list[float]:
    return [_similarity(vector, candidate) for candidate in candidates]


def _similarity(left: FloatArray, right: FloatArray | None) -> float:
    if right is None:
        return 0.0
    return float(np.dot(left, right))


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.mean(values))
