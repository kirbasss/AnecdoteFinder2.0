from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from db.models import Interaction, InteractionEventType, Joke


@dataclass(frozen=True)
class FeedbackLabel:
    user_id: int
    joke_id: int
    event_type: InteractionEventType
    created_at: datetime
    text: str = ""


@dataclass(frozen=True)
class FeedbackUserSplit:
    train_user_ids: set[int]
    evaluation_user_ids: set[int]

    @property
    def has_user_overlap(self) -> bool:
        return bool(self.train_user_ids & self.evaluation_user_ids)


async def load_latest_feedback_labels(
    session: AsyncSession, *, only_user: int | None = None,
) -> list[FeedbackLabel]:
    statement = (
        select(
            Interaction.user_id,
            Interaction.joke_id,
            Interaction.event_type,
            Interaction.created_at,
            Joke.text,
        )
        .join(Joke, Joke.id == Interaction.joke_id)
        .where(
            Interaction.event_type.in_(
                [InteractionEventType.LIKE, InteractionEventType.DISLIKE],
            ),
        )
        .order_by(
            Interaction.user_id,
            Interaction.created_at.desc(),
            Interaction.id.desc(),
        )
    )
    if only_user is not None:
        statement = statement.where(Interaction.user_id == only_user, Joke.is_active)
    result = await session.execute(statement)

    labels: list[FeedbackLabel] = []
    seen_pairs: set[tuple[int, int]] = set()
    for user_id, joke_id, event_type, created_at, text in result:
        pair = (user_id, joke_id)
        if pair in seen_pairs:
            continue

        seen_pairs.add(pair)
        labels.append(
            FeedbackLabel(
                user_id=user_id,
                joke_id=joke_id,
                event_type=event_type,
                created_at=created_at,
                text=text,
            ),
        )

    return labels


def group_feedback_labels_by_user(
    labels: Iterable[FeedbackLabel],
    *,
    user_ids: set[int] | None = None,
) -> dict[int, list[FeedbackLabel]]:
    labels_by_user: dict[int, list[FeedbackLabel]] = defaultdict(list)
    for label in labels:
        if user_ids is not None and label.user_id not in user_ids:
            continue
        labels_by_user[label.user_id].append(label)

    return {
        user_id: sorted(user_labels, key=lambda label: label.created_at, reverse=True)
        for user_id, user_labels in labels_by_user.items()
    }


def feedback_user_ids(
    labels: Iterable[FeedbackLabel],
    *,
    limit_users: int | None = None,
) -> list[int]:
    user_ids = sorted({label.user_id for label in labels})
    if limit_users is not None:
        return user_ids[:limit_users]
    return user_ids


def count_feedback_users(
    labels: Iterable[FeedbackLabel],
    *,
    user_ids: set[int] | None = None,
) -> int:
    return len(group_feedback_labels_by_user(labels, user_ids=user_ids))


def split_feedback_user_ids(
    labels: Iterable[FeedbackLabel],
    *,
    test_fraction: float,
    random_seed: int,
    limit_users: int | None = None,
) -> FeedbackUserSplit:
    if test_fraction < 0 or test_fraction >= 1:
        msg = "test_fraction must be in the [0, 1) range"
        raise ValueError(msg)

    user_ids = feedback_user_ids(labels, limit_users=limit_users)
    if not user_ids:
        return FeedbackUserSplit(train_user_ids=set(), evaluation_user_ids=set())
    if len(user_ids) == 1 or test_fraction == 0:
        shared_ids = set(user_ids)
        return FeedbackUserSplit(train_user_ids=shared_ids, evaluation_user_ids=shared_ids)

    shuffled_user_ids = list(user_ids)
    random.Random(random_seed).shuffle(shuffled_user_ids)
    evaluation_count = min(
        len(shuffled_user_ids) - 1,
        max(1, round(len(shuffled_user_ids) * test_fraction)),
    )
    evaluation_user_ids = set(shuffled_user_ids[:evaluation_count])
    train_user_ids = set(shuffled_user_ids[evaluation_count:])
    return FeedbackUserSplit(
        train_user_ids=train_user_ids,
        evaluation_user_ids=evaluation_user_ids,
    )


def chronological_split(
    labels: list[FeedbackLabel], fraction: float,
) -> tuple[list[FeedbackLabel], list[FeedbackLabel]]:
    """Keep equal timestamps together. Both returned slices are newest first."""
    if not 0 < fraction < 1:
        raise ValueError("A chronological holdout needs 0 < test_fraction < 1")
    ordered = sorted(labels, key=lambda label: label.created_at, reverse=True)
    if not ordered:
        return [], []
    cutoff = ordered[max(1, round(len(ordered) * fraction)) - 1].created_at
    return (
        [label for label in ordered if label.created_at < cutoff],
        [label for label in ordered if label.created_at >= cutoff],
    )
