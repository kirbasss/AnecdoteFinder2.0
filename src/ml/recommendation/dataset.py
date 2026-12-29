from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from db.models import InteractionEventType
from ml.recommendation.features import (
    FEATURE_NAMES,
    build_recommendation_feature_context,
    build_recommendation_feature_vector,
    mean_liked_length,
)
from ml.recommendation.feedback import FeedbackLabel, group_feedback_labels_by_user
from ml.retrieval import JokeVectorNotFoundError
from ml.vectors import FloatArray, as_float_matrix, as_float_vector
from services.search import SearchService


@dataclass(frozen=True)
class RankingExample:
    user_id: int
    joke_id: int
    label: float
    features: tuple[float, ...]


@dataclass(frozen=True)
class RankingDataset:
    examples: list[RankingExample]
    group_sizes: list[int]
    feature_names: tuple[str, ...]
    users_included: int
    users_skipped: int

    def feature_matrix(self) -> FloatArray:
        if not self.examples:
            return as_float_matrix(np.empty((0, len(self.feature_names)), dtype=np.float32))
        return as_float_matrix([example.features for example in self.examples])

    def labels(self) -> FloatArray:
        return as_float_vector([example.label for example in self.examples])

    def group_array(self) -> NDArray[np.int32]:
        return np.asarray(self.group_sizes, dtype=np.int32)

    def to_report(self) -> dict[str, object]:
        return {
            "rows": len(self.examples),
            "groups": len(self.group_sizes),
            "group_sizes": self.group_sizes,
            "feature_names": list(self.feature_names),
            "users_included": self.users_included,
            "users_skipped": self.users_skipped,
            "positive_rows": sum(1 for example in self.examples if example.label > 0),
            "negative_rows": sum(1 for example in self.examples if example.label <= 0),
        }


def build_feedback_ranking_dataset(
    labels: list[FeedbackLabel],
    *,
    search_service: SearchService,
    negative_weight: float,
    user_ids: set[int] | None = None,
) -> RankingDataset:
    examples: list[RankingExample] = []
    group_sizes: list[int] = []
    users_included = 0
    users_skipped = 0

    labels_by_user = group_feedback_labels_by_user(labels, user_ids=user_ids)
    for user_id in sorted(labels_by_user):
        history = list(reversed(labels_by_user[user_id]))
        before = len(group_sizes)
        # Freeze one profile per group; no target in this block can affect its features.
        for start in range(1, len(history), 10):
            group_examples = _examples_for_user(
                [item for item in history[:start] if item.created_at < history[start].created_at],
                history[start : start + 10],
                search_service=search_service,
                negative_weight=negative_weight,
            )
            if _is_trainable_group(group_examples):
                examples.extend(group_examples)
                group_sizes.append(len(group_examples))

        if len(group_sizes) == before:
            users_skipped += 1
        else:
            users_included += 1

    return RankingDataset(
        examples=examples,
        group_sizes=group_sizes,
        feature_names=FEATURE_NAMES,
        users_included=users_included,
        users_skipped=users_skipped,
    )


def _examples_for_user(
    history: list[FeedbackLabel],
    targets: list[FeedbackLabel],
    *,
    search_service: SearchService,
    negative_weight: float,
) -> list[RankingExample]:
    examples: list[RankingExample] = []
    context = build_recommendation_feature_context(
        liked_length=mean_liked_length(
            item.text for item in history if item.event_type == InteractionEventType.LIKE
        ),
        liked_vectors=_vectors_for_labels(
            history, search_service=search_service, event_type=InteractionEventType.LIKE,
        ),
        disliked_vectors=_vectors_for_labels(
            history, search_service=search_service, event_type=InteractionEventType.DISLIKE,
        ),
        negative_weight=negative_weight,
    )
    if context.profile_vector is None:
        return []
    for target_label in targets:
        try:
            joke_vector = search_service.get_joke_vector(target_label.joke_id)
        except JokeVectorNotFoundError:
            continue

        features = build_recommendation_feature_vector(
            joke_vector=joke_vector,
            joke_text=target_label.text,
            context=context,
        )
        examples.append(
            RankingExample(
                user_id=target_label.user_id,
                joke_id=target_label.joke_id,
                label=_label_value(target_label.event_type),
                features=tuple(float(value) for value in features),
            ),
        )

    return examples


def _vectors_for_labels(
    labels: list[FeedbackLabel],
    *,
    search_service: SearchService,
    event_type: InteractionEventType,
) -> list[FloatArray]:
    vectors: list[FloatArray] = []
    for label in labels:
        if label.event_type != event_type:
            continue
        try:
            vectors.append(search_service.get_joke_vector(label.joke_id))
        except JokeVectorNotFoundError:
            continue
    return vectors


def _label_value(event_type: InteractionEventType) -> float:
    return 1.0 if event_type == InteractionEventType.LIKE else 0.0


def _is_trainable_group(examples: list[RankingExample]) -> bool:
    if len(examples) < 2:
        return False
    labels = {example.label for example in examples}
    return 0.0 in labels and 1.0 in labels
