from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import numpy as np

from db.models import InteractionEventType
from ml.embeddings import TextEmbedder
from ml.recommendation.dataset import build_feedback_ranking_dataset
from ml.recommendation.feedback import FeedbackLabel, chronological_split, split_feedback_user_ids
from ml.retrieval import NumpyVectorIndex
from ml.vectors import FloatArray, as_float_matrix
from services.search import SearchService


class StaticEmbedder:
    @property
    def model_name(self) -> str:
        return "static"

    def encode(self, texts: Sequence[str], *, batch_size: int = 32) -> FloatArray:
        del batch_size
        return as_float_matrix([[1.0, 0.0] for _ in texts])


def test_build_feedback_ranking_dataset_groups_trainable_user_feedback() -> None:
    now = datetime(2026, 9, 3, 12, 0, tzinfo=UTC)
    labels = [
        FeedbackLabel(1, 30, InteractionEventType.LIKE, now - timedelta(days=1), text="12345"),
        FeedbackLabel(
            user_id=1,
            joke_id=10,
            text="123456789",
            event_type=InteractionEventType.LIKE,
            created_at=now,
        ),
        FeedbackLabel(
            user_id=1,
            joke_id=20,
            text="123",
            event_type=InteractionEventType.DISLIKE,
            created_at=now - timedelta(seconds=1),
        ),
        FeedbackLabel(
            user_id=2,
            joke_id=30,
            event_type=InteractionEventType.LIKE,
            created_at=now,
        ),
    ]

    dataset = build_feedback_ranking_dataset(
        labels,
        search_service=_search_service(
            joke_ids=[10, 20, 30],
            embeddings=[[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
        ),
        negative_weight=0.35,
    )

    assert {row.joke_id for row in dataset.examples} == {10, 20}
    assert np.allclose(dataset.feature_matrix()[:, 0], [0.7071068, 0.7071068])
    # Both targets share the same historical length, before either rating was available.
    np.testing.assert_allclose(dataset.feature_matrix()[:, -1], [2, 4])
    assert dataset.group_sizes == [2]
    assert dataset.users_included == 1
    assert dataset.users_skipped == 1
    assert np.array_equal(dataset.labels(), np.array([0.0, 1.0]))
    assert dataset.feature_matrix().shape == (2, len(dataset.feature_names))


def test_temporal_split_does_not_leak_future_ratings() -> None:
    now = datetime.now(UTC)
    labels = [
        FeedbackLabel(1, i, InteractionEventType.LIKE, now + timedelta(minutes=i))
        for i in range(200)
    ]
    history, future = chronological_split(labels, 0.2)
    assert len(history) == 160
    assert len(future) == 40
    assert max(row.created_at for row in history) < min(row.created_at for row in future)


def test_split_feedback_user_ids_keeps_train_and_eval_disjoint_when_possible() -> None:
    now = datetime(2026, 9, 3, 12, 0, tzinfo=UTC)
    labels = [
        FeedbackLabel(
            user_id=user_id,
            joke_id=user_id,
            event_type=InteractionEventType.LIKE,
            created_at=now,
        )
        for user_id in [1, 2, 3, 4]
    ]

    split = split_feedback_user_ids(
        labels,
        test_fraction=0.25,
        random_seed=7,
    )

    assert split.train_user_ids
    assert split.evaluation_user_ids
    assert not split.has_user_overlap
    assert len(split.train_user_ids | split.evaluation_user_ids) == 4


def _search_service(*, joke_ids: list[int], embeddings: list[list[float]]) -> SearchService:
    embedder: TextEmbedder = StaticEmbedder()
    index = NumpyVectorIndex(
        embeddings=as_float_matrix(embeddings),
        joke_ids=joke_ids,
    )
    return SearchService(embedder=embedder, index=index)
