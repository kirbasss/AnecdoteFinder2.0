from __future__ import annotations

import random
from typing import TYPE_CHECKING

from sqlalchemy import select

from db.models import (
    BlindTrial,
    ContextType,
    FeedItem,
    FeedSession,
    Interaction,
    InteractionEventType,
    User,
)
from db.repositories.feeds import FeedRepository
from ml.evaluation.metrics import evaluate_ranking
from services.recommendation import RecommendationService, RecommendationServiceError

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from ml.recommendation.ranker import RecommendationRanker
    from services.search import SearchService


INTEREST_EXPERIMENT = "interests-v1:"


async def open_trial(session: AsyncSession, telegram_id: int) -> BlindTrial | None:
    # Serialize concurrent /blind commands, including the first one.
    user_id = await session.scalar(
        select(User.id).where(User.telegram_user_id == telegram_id).with_for_update()
    )
    if user_id is None:
        raise RecommendationServiceError("Сначала оцени несколько анекдотов в обычной ленте.")
    return await session.scalar(
        select(BlindTrial)
        .where(BlindTrial.user_id == user_id, ~BlindTrial.completed)
        .with_for_update()
    )


async def create_trial(
    session: AsyncSession,
    telegram_id: int,
    search: SearchService,
    ranker: RecommendationRanker,
    version: str,
) -> BlindTrial:
    user_id = await session.scalar(select(User.id).where(User.telegram_user_id == telegram_id))
    if user_id is None:
        raise RecommendationServiceError("Пользователь не найден.")
    seen = select(Interaction.joke_id).where(Interaction.user_id == user_id)
    reserved = select(FeedItem.joke_id).join(FeedSession).where(FeedSession.user_id == user_id)
    previous = await FeedRepository(session).last_recommendation_ids(user_id, limit=10)
    baseline, ranked = await RecommendationService(session, ranker=ranker).comparison_lists(
        user_id,
        search_service=search,
        excluded=set(await session.scalars(seen.union(reserved))),
        previous_ids=tuple(previous),
    )
    # Shuffle the union independently of both rankings, including shared items only once.
    presentation = sorted(set(baseline) | set(ranked))
    random.SystemRandom().shuffle(presentation)
    trial = BlindTrial(
        user_id=user_id,
        version=INTEREST_EXPERIMENT + version,
        baseline=baseline,
        ranked=ranked,
        presentation=presentation,
        votes=[],
    )
    session.add(trial)
    await session.flush()
    return trial


def vote(session: AsyncSession, trial: BlindTrial, liked: bool) -> None:
    trial.votes = [*trial.votes, liked]
    if len(trial.votes) < len(trial.presentation):
        return
    trial.completed = True
    for joke_id, positive in zip(trial.presentation, trial.votes, strict=True):
        session.add(
            Interaction(
                user_id=trial.user_id,
                joke_id=joke_id,
                event_type=InteractionEventType.LIKE if positive else InteractionEventType.DISLIKE,
                context_type=ContextType.RECOMMENDATION,
                context_id=f"blind:{trial.id}",
            )
        )


def result(trial: BlindTrial) -> str:
    if not trial.completed:
        raise ValueError("Раунд ещё не завершён.")
    liked = {j for j, v in zip(trial.presentation, trial.votes, strict=True) if v}
    lines = ["Итоги слепого теста"]
    names = ("USER + MMR", "USER + LightGBM + MMR")
    if trial.version.startswith(INTEREST_EXPERIMENT):
        lines.append("Обе подборки: USER + LightGBM + MMR")
        names = ("Общий профиль", "Профиль + кластеры")
    for name, ids in zip(names, (trial.baseline, trial.ranked), strict=True):
        metrics = evaluate_ranking(ids, liked.intersection(ids), k=10)
        lines.append(
            f"{name}: {len(liked.intersection(ids))}/10 лайков, NDCG@10: {metrics.ndcg_at_k:.3f}"
        )
    lines.append(f"Совпадений: {len(set(trial.baseline) & set(trial.ranked))} из 10.")
    lines.append(f"В историю добавлено оценок: {len(trial.votes)}.")
    return "\n\n".join(lines)
