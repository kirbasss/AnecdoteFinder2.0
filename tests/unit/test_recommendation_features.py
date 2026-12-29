from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np

from ml.recommendation.features import (
    FEATURE_NAMES,
    INTEREST_FEATURE_NAMES,
    LEGACY_FEATURE_NAMES,
    build_recommendation_feature_context,
    build_recommendation_feature_vector,
)
from ml.recommendation.interests import cluster_likes
from ml.recommendation.profile import (
    adaptive_negative_weight,
    build_recommendation_profile_vector,
    recent_like_weights,
)
from ml.recommendation.ranker import LightGbmRecommendationRanker
from ml.vectors import as_float_matrix, as_float_vector


def test_legacy_booster_receives_only_its_original_columns() -> None:
    class Booster:
        def predict(self, matrix: np.ndarray) -> np.ndarray:
            assert matrix.shape == (1, 5)
            return matrix[:, -1]

    model = LightGbmRecommendationRanker(
        model=Booster(), feature_names=LEGACY_FEATURE_NAMES, params={}
    )
    np.testing.assert_allclose(model.predict(as_float_matrix([range(8)])), [4])


def test_recommendation_feature_vector_includes_profile_similarities() -> None:
    context = build_recommendation_feature_context(
        liked_vectors=[as_float_vector([1.0, 0.0])],
        disliked_vectors=[as_float_vector([0.0, 1.0])],
        negative_weight=0.5,
    )

    features = build_recommendation_feature_vector(
        joke_vector=as_float_vector([1.0, 0.0]),
        context=context,
    )
    assert FEATURE_NAMES[:8] == INTEREST_FEATURE_NAMES
    assert not features[5:].any()
    values = dict(zip(FEATURE_NAMES, features, strict=True))

    assert np.isclose(values["user_joke_cosine_similarity"], 0.8944272)
    assert np.isclose(values["max_liked_similarity"], 1.0)
    assert np.isclose(values["mean_liked_similarity"], 1.0)
    assert np.isclose(values["max_disliked_similarity"], 0.0)
    assert np.isclose(values["mean_disliked_similarity"], 0.0)


def test_interest_features_use_nearest_center_and_its_support() -> None:
    vectors = [as_float_vector(row) for row in [[1, 0]] * 4 + [[0, 1], [-1, 0]]]
    for history in (vectors, vectors[::-1]):
        context = build_recommendation_feature_context(
            interests=cluster_likes(history, fixed_three=True),
            liked_vectors=history,
            disliked_vectors=[],
            negative_weight=0.35,
        )
        features = build_recommendation_feature_vector(joke_vector=vectors[0], context=context)
        np.testing.assert_allclose(features[5:8], [1.0, 1.0, 4 / 6])


def test_text_features_and_previous_ranker_schema() -> None:
    context = build_recommendation_feature_context(
        liked_vectors=[as_float_vector([1, 0])],
        disliked_vectors=[],
        negative_weight=0.35,
        liked_length=10.0,
    )
    text = "— Привет!\n— Блядь!"
    row = build_recommendation_feature_vector(
        joke_vector=as_float_vector([1, 0]), context=context, joke_text=text,
    )
    np.testing.assert_allclose(row[8:], [len(text), 2, 1, 1, abs(len(text) - 10)])
    plain = build_recommendation_feature_vector(
        joke_vector=as_float_vector([1, 0]), context=context, joke_text="Хлеб — еда.",
    )
    assert not plain[10:12].any()

    class Booster:
        def predict(self, matrix: np.ndarray) -> np.ndarray:
            assert matrix.shape == (1, 8)
            return matrix[:, 0]

    ranker = LightGbmRecommendationRanker(
        model=Booster(), feature_names=INTEREST_FEATURE_NAMES, params={},
    )
    np.testing.assert_allclose(ranker.predict(as_float_matrix([row])), [1.0])


def test_dynamic_interests_recover_distinct_tastes_independently_of_input_order() -> None:
    for k in (2, 4):
        examples = [as_float_vector(row) for row in np.eye(k)] * 6
        clusters = cluster_likes(examples)
        assert len(clusters) == k
        assert cluster_likes(examples[:4]) == ()
        np.testing.assert_allclose([i.share for i in clusters], [1 / k] * k)
        np.testing.assert_allclose(
            [i.center for i in clusters],
            [i.center for i in cluster_likes(examples[::-1])],
        )


def test_profile_controls_weight_likes_by_age_and_dislikes_by_count() -> None:
    now = datetime.now(UTC)
    recent = [now - timedelta(minutes=i) for i in range(30)]
    weights = recent_like_weights([now - timedelta(days=2), *recent])
    assert weights[0] == 0.5
    assert weights[1] == 1.0
    assert recent_like_weights([now] * 10) == [1.0] * 10
    assert adaptive_negative_weight(0) == 0
    assert adaptive_negative_weight(10) == 0.175
    assert adaptive_negative_weight(100) < 0.35
    vector = build_recommendation_profile_vector(
        liked_vectors=[as_float_vector([1, 0]), as_float_vector([0, 1])],
        disliked_vectors=[],
        negative_weight=0.35,
        liked_weights=weights[:2],
    )
    assert vector is not None
    np.testing.assert_allclose(vector, np.array([1, 2]) / np.sqrt(5), rtol=1e-6)
