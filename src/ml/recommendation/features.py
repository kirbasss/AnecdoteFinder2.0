from __future__ import annotations

import re
from collections.abc import Iterable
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
INTEREST_FEATURE_NAMES = (
    *LEGACY_FEATURE_NAMES,
    "closest_interest_similarity",
    "interest_similarity_gap",
    "closest_interest_share",
)
FEATURE_NAMES = (
    *INTEREST_FEATURE_NAMES,
    "character_count",
    "word_count",
    "has_dialogue",
    "has_profanity",
    "liked_length_deviation",
)

_WORD = re.compile(r"\w+")
_TURN = re.compile(r"(?:^|\s)[—–-]\s+(?=\S)")
# Conservative signals for Russian text, not a moderation filter.
_PROFANITY = re.compile(
    r"\b(?:бля(?:д[ьи]\w*|ть)?|ху(?:й\w*|[яеёю](?:ми?)?)|пизд\w*|"
    r"(?:за|на|вы|про|по|разъ|подъ|отъ|до)?[её]б(?:а|у|ё|е|и|л|н|уч)\w*)\b",
    re.IGNORECASE,
)


def mean_liked_length(texts: Iterable[str]) -> float | None:
    lengths = [len(text.strip()) for text in texts if text.strip()]
    return sum(lengths) / len(lengths) if lengths else None


def _text_features(text: str, liked_length: float | None) -> tuple[float, ...]:
    text = text.strip()
    return (
        len(text),
        len(_WORD.findall(text)),
        float(len(_TURN.findall(text)) >= 2),
        float(bool(_PROFANITY.search(text))),
        abs(len(text) - liked_length) if liked_length is not None else 0.0,
    )


@dataclass(frozen=True)
class RecommendationFeatureContext:
    liked_vectors: tuple[FloatArray, ...]
    disliked_vectors: tuple[FloatArray, ...]
    profile_vector: FloatArray | None
    interests: tuple[Interest, ...]
    liked_length: float | None = None


def build_recommendation_feature_context(
    *,
    liked_vectors: list[FloatArray],
    disliked_vectors: list[FloatArray],
    negative_weight: float,
    liked_length: float | None = None,
    interests: tuple[Interest, ...] | None = None,
) -> RecommendationFeatureContext:
    return RecommendationFeatureContext(
        liked_length=liked_length,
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
    joke_text: str = "",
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
            *_text_features(joke_text, context.liked_length),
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
