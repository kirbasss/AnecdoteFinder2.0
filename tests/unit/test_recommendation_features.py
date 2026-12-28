from __future__ import annotations

import numpy as np

from ml.recommendation.features import (
    FEATURE_NAMES,
    LEGACY_FEATURE_NAMES,
    build_recommendation_feature_context,
    build_recommendation_feature_vector,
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
    assert len(FEATURE_NAMES) == 8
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
            liked_vectors=history,
            disliked_vectors=[],
            negative_weight=0.35,
        )
        features = build_recommendation_feature_vector(joke_vector=vectors[0], context=context)
        np.testing.assert_allclose(features[5:], [1.0, 1.0, 4 / 6])
