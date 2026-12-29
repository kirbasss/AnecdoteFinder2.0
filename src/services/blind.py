from __future__ import annotations

import asyncio
import random
from dataclasses import replace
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
from ml.recommendation.dataset import build_feedback_ranking_dataset
from ml.recommendation.features import FEATURE_NAMES, INTEREST_FEATURE_NAMES, LEGACY_FEATURE_NAMES
from ml.recommendation.feedback import FeedbackLabel, load_latest_feedback_labels
from ml.recommendation.ranker import (
    LightGbmRankerConfig,
    LightGbmRecommendationRanker,
    LightGbmUnavailableError,
    LogisticRecommendationRanker,
)
from services.recommendation import (
    DEFAULT_NEGATIVE_PROFILE_WEIGHT,
    DEFAULT_RECOMMENDATION_CANDIDATE_POOL_SIZE,
    RecommendationService,
    RecommendationServiceError,
)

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


def _fit_comparisons(
    labels: list[FeedbackLabel], search: SearchService,
) -> dict[str, RecommendationRanker]:
    if len({item.event_type for item in labels}) < 2:
        return {}
    dataset = build_feedback_ranking_dataset(
        labels, search_service=search, negative_weight=DEFAULT_NEGATIVE_PROFILE_WEIGHT,
    )
    if not dataset.group_sizes:
        return {}
    models: dict[str, RecommendationRanker] = {
        "LogReg": LogisticRecommendationRanker.train(dataset),
    }
    if len(dataset.group_sizes) < 3:
        return models
    # Hold the training examples and hyperparameters fixed, varying only the columns.
    config = LightGbmRankerConfig(n_estimators=50, num_leaves=5, min_child_samples=5)
    for columns in (LEGACY_FEATURE_NAMES, INTEREST_FEATURE_NAMES, FEATURE_NAMES):
        subset = replace(
            dataset,
            feature_names=columns,
            examples=[replace(x, features=x.features[:len(columns)]) for x in dataset.examples],
        )
        try:
            model = LightGbmRecommendationRanker.train(subset, config=config)
        except LightGbmUnavailableError:
            break
        models[f"LGB-{len(columns)}"] = model
    return models


async def create_trial(
    session: AsyncSession,
    telegram_id: int,
    search: SearchService,
    ranker: RecommendationRanker | None,
    version: str,
) -> BlindTrial:
    user_id = await session.scalar(select(User.id).where(User.telegram_user_id == telegram_id))
    if user_id is None:
        raise RecommendationServiceError("Пользователь не найден.")
    seen = select(Interaction.joke_id).where(Interaction.user_id == user_id)
    reserved = select(FeedItem.joke_id).join(FeedSession).where(FeedSession.user_id == user_id)
    previous = await FeedRepository(session).last_recommendation_ids(user_id, limit=10)
    labels = await load_latest_feedback_labels(session, only_user=user_id)
    models = await asyncio.to_thread(_fit_comparisons, labels, search)
    variants = await RecommendationService(session, ranker=ranker).comparison_lists(
        user_id,
        search_service=search,
        excluded=set(await session.scalars(seen.union(reserved))),
        previous_ids=tuple(previous),
        experiments=models,
        history=labels,
    )
    # Retain the previous experiment's reference lists for historical queries.
    size = DEFAULT_RECOMMENDATION_CANDIDATE_POOL_SIZE
    method = "LightGBM" if ranker is not None else "Без модели"
    baseline = variants.get(f"Общий профиль · {size} · {method}", next(iter(variants.values())))
    ranked = variants.get(f"Профиль + кластеры · {size} · {method}", baseline)
    presentation = sorted({item for ids in variants.values() for item in ids})
    random.SystemRandom().shuffle(presentation)
    trial = BlindTrial(
        user_id=user_id,
        version="multi-v2:" + version,
        variants=variants,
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
    if trial.variants:
        rows = []
        for name, ids in trial.variants.items():
            positives = liked.intersection(ids)
            metric = evaluate_ranking(ids, positives, k=10)
            rows.append((len(positives), metric.ndcg_at_k, name))
        lines.append("LIKES@10 и NDCG@10 · во всех вариантах MMR")
        for count, ndcg, name in sorted(rows, key=lambda row: (-row[0], -row[1], row[2])):
            lines.append(f"{name} — {count}/10 · {ndcg:.3f}")
        if trial.version.startswith("multi-v2:"):
            lines.append("Свежесть и вес дизлайков сравнивай с общим профилем 400 без модели.")
        if any("LGB-" in name for name in trial.variants):
            lines.append("LGB-5/8/13 — одна история, разное число признаков.")
            if any("LightGBM" in name for name in trial.variants):
                lines.append("LightGBM — сохранённая версия модели.")
        if not any("LogReg" in name for name in trial.variants):
            lines.append("Для LogReg нужны группы с лайками и дизлайками в истории.")
        if not any("кластеры" in name for name in trial.variants):
            lines.append("Для кластеров нужны 6 лайков и разные тексты.")
        if not any("LightGBM" in name for name in trial.variants):
            lines.append("Модель LightGBM недоступна.")
        distinct = len({tuple(ids) for ids in trial.variants.values()})
        lines.append(f"Разных десяток с учётом порядка: {distinct} из {len(rows)}.")
        lines.append(f"Оценено анекдотов: {len(trial.votes)}.")
        return "\n".join(lines)

    names = ("USER + MMR", "USER + LightGBM + MMR")
    if trial.version.startswith(INTEREST_EXPERIMENT):
        lines.append("Обе подборки: USER + LightGBM + MMR")
        names = ("Общий профиль", "Профиль + кластеры")
    for name, ids in zip(names, (trial.baseline, trial.ranked), strict=True):
        metrics = evaluate_ranking(ids, liked.intersection(ids), k=10)
        lines.append(
            f"{name} · LIKES@10: {len(liked.intersection(ids))}/10, "
            f"NDCG@10: {metrics.ndcg_at_k:.3f}"
        )
    lines.append(f"Совпадений: {len(set(trial.baseline) & set(trial.ranked))} из 10.")
    lines.append(f"В историю добавлено оценок: {len(trial.votes)}.")
    return "\n\n".join(lines)
