from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from db.models import InteractionEventType
from db.repositories.jokes import JokeRepository
from ml.evaluation.metrics import RankingMetrics, aggregate_ranking_metrics, evaluate_ranking
from ml.recommendation.features import (
    build_recommendation_feature_context,
    build_recommendation_feature_vector,
    mean_liked_length,
)
from ml.recommendation.feedback import (
    FeedbackLabel,
    chronological_split,
    count_feedback_users,
    group_feedback_labels_by_user,
    load_latest_feedback_labels,
)
from ml.recommendation.profile import build_recommendation_profile_vector
from ml.recommendation.ranker import RecommendationRanker
from ml.retrieval import JokeVectorNotFoundError, SearchHit
from ml.vectors import FloatArray, as_float_matrix
from services.search import SearchService


@dataclass(frozen=True)
class UserEvaluationCase:
    user_id: int
    train_liked_ids: list[int]
    train_disliked_ids: list[int]
    relevant_joke_ids: list[int]


@dataclass(frozen=True)
class UserEvaluationResult:
    user_id: int
    recommended_joke_ids: list[int]
    relevant_joke_ids: list[int]
    metrics: RankingMetrics
    candidate_recall: float = 0.0


@dataclass(frozen=True)
class RecommendationEvaluationResult:
    k: int
    candidate_count: int
    negative_weight: float
    catalog_size: int
    users_evaluated: int
    users_skipped: int
    metrics: RankingMetrics
    user_results: list[UserEvaluationResult]

    @property
    def candidate_recall(self) -> float:
        if not self.user_results:
            return 0.0
        return sum(row.candidate_recall for row in self.user_results) / len(self.user_results)

    def to_report(self) -> dict[str, object]:
        return {
            "k": self.k,
            "candidate_count": self.candidate_count,
            "candidate_recall": self.candidate_recall,
            "negative_weight": self.negative_weight,
            "catalog_size": self.catalog_size,
            "users_evaluated": self.users_evaluated,
            "users_skipped": self.users_skipped,
            "metrics": self.metrics.as_dict(k=self.k),
            "user_results": [
                {
                    "user_id": result.user_id,
                    "recommended_joke_ids": result.recommended_joke_ids,
                    "relevant_joke_ids": result.relevant_joke_ids,
                    "metrics": result.metrics.as_dict(k=self.k),
                }
                for result in self.user_results
            ],
        }


async def evaluate_recommendation_baseline(
    *,
    session: AsyncSession,
    search_service: SearchService,
    k: int = 10,
    candidate_count: int = 200,
    negative_weight: float = 0.35,
    limit_users: int | None = None,
    user_ids: set[int] | None = None,
    holdout_fraction: float | None = None,
    multi_interest: bool = False,
) -> RecommendationEvaluationResult:
    if k <= 0:
        msg = "k must be positive"
        raise ValueError(msg)
    if candidate_count <= 0:
        msg = "candidate_count must be positive"
        raise ValueError(msg)

    joke_repository = JokeRepository(session)
    labels = await load_latest_feedback_labels(session)
    cases = build_leave_one_like_out_cases(
        labels,
        limit_users=limit_users,
        user_ids=user_ids,
        holdout_fraction=holdout_fraction,
    )
    catalog_size = await joke_repository.count_active()

    user_results: list[UserEvaluationResult] = []
    recommended_lists: list[list[int]] = []

    for case in cases:
        candidate_hits = await recommend_candidate_hits_for_case(
            case,
            search_service=search_service,
            joke_repository=joke_repository,
            candidate_count=candidate_count,
            negative_weight=negative_weight,
            multi_interest=multi_interest,
        )
        recommended_ids = [hit.joke_id for hit in candidate_hits]
        metrics = evaluate_ranking(
            recommended_ids,
            case.relevant_joke_ids,
            k=k,
        )
        user_results.append(
            UserEvaluationResult(
                user_id=case.user_id,
                recommended_joke_ids=recommended_ids[:k],
                relevant_joke_ids=case.relevant_joke_ids,
                candidate_recall=evaluate_ranking(
                    [hit.joke_id for hit in candidate_hits],
                    case.relevant_joke_ids,
                    k=candidate_count,
                ).recall_at_k,
                metrics=metrics,
            ),
        )
        recommended_lists.append(recommended_ids)

    aggregate_metrics = aggregate_ranking_metrics(
        [result.metrics for result in user_results],
        recommended_lists=recommended_lists,
        catalog_size=catalog_size,
        k=k,
    )

    return RecommendationEvaluationResult(
        k=k,
        candidate_count=candidate_count,
        negative_weight=negative_weight,
        catalog_size=catalog_size,
        users_evaluated=len(user_results),
        users_skipped=count_feedback_users(labels, user_ids=user_ids) - len(user_results),
        metrics=aggregate_metrics,
        user_results=user_results,
    )


async def evaluate_recommendation_ranker(
    *,
    session: AsyncSession,
    search_service: SearchService,
    ranker: RecommendationRanker,
    k: int = 10,
    candidate_count: int = 200,
    negative_weight: float = 0.35,
    limit_users: int | None = None,
    user_ids: set[int] | None = None,
    holdout_fraction: float | None = None,
) -> RecommendationEvaluationResult:
    if k <= 0:
        msg = "k must be positive"
        raise ValueError(msg)
    if candidate_count <= 0:
        msg = "candidate_count must be positive"
        raise ValueError(msg)

    joke_repository = JokeRepository(session)
    labels = await load_latest_feedback_labels(session)
    cases = build_leave_one_like_out_cases(
        labels,
        limit_users=limit_users,
        user_ids=user_ids,
        holdout_fraction=holdout_fraction,
    )
    catalog_size = await joke_repository.count_active()

    user_results: list[UserEvaluationResult] = []
    recommended_lists: list[list[int]] = []

    for case in cases:
        candidate_hits = await recommend_candidate_hits_for_case(
            case,
            search_service=search_service,
            joke_repository=joke_repository,
            candidate_count=candidate_count,
            negative_weight=negative_weight,
        )
        recommended_ids = await _rank_candidate_hits(
            case,
            joke_repository=joke_repository,
            candidate_hits=candidate_hits,
            search_service=search_service,
            ranker=ranker,
            negative_weight=negative_weight,
        )
        metrics = evaluate_ranking(
            recommended_ids,
            case.relevant_joke_ids,
            k=k,
        )
        user_results.append(
            UserEvaluationResult(
                user_id=case.user_id,
                recommended_joke_ids=recommended_ids[:k],
                relevant_joke_ids=case.relevant_joke_ids,
                candidate_recall=evaluate_ranking(
                    [hit.joke_id for hit in candidate_hits],
                    case.relevant_joke_ids,
                    k=candidate_count,
                ).recall_at_k,
                metrics=metrics,
            ),
        )
        recommended_lists.append(recommended_ids)

    aggregate_metrics = aggregate_ranking_metrics(
        [result.metrics for result in user_results],
        recommended_lists=recommended_lists,
        catalog_size=catalog_size,
        k=k,
    )

    return RecommendationEvaluationResult(
        k=k,
        candidate_count=candidate_count,
        negative_weight=negative_weight,
        catalog_size=catalog_size,
        users_evaluated=len(user_results),
        users_skipped=count_feedback_users(labels, user_ids=user_ids) - len(user_results),
        metrics=aggregate_metrics,
        user_results=user_results,
    )


def build_leave_one_like_out_cases(
    labels: list[FeedbackLabel],
    *,
    limit_users: int | None,
    user_ids: set[int] | None = None,
    holdout_fraction: float | None = None,
) -> list[UserEvaluationCase]:
    labels_by_user = group_feedback_labels_by_user(labels, user_ids=user_ids)

    cases: list[UserEvaluationCase] = []
    for user_id in sorted(labels_by_user):
        user_labels = labels_by_user[user_id]
        if holdout_fraction is None:
            latest_like = next(
                (item for item in user_labels if item.event_type == InteractionEventType.LIKE),
                None,
            )
            if latest_like is None:
                continue
            history = [item for item in user_labels if item.created_at < latest_like.created_at]
            future = [latest_like]
        else:
            history, future = chronological_split(user_labels, holdout_fraction)
        relevant = [item.joke_id for item in future if item.event_type == InteractionEventType.LIKE]
        if not relevant:
            continue
        train_liked_ids = [
            item.joke_id for item in history if item.event_type == InteractionEventType.LIKE
        ]
        train_disliked_ids = [
            item.joke_id for item in history if item.event_type == InteractionEventType.DISLIKE
        ]
        cases.append(
            UserEvaluationCase(
                user_id=user_id,
                train_liked_ids=train_liked_ids,
                train_disliked_ids=train_disliked_ids,
                relevant_joke_ids=relevant,
            ),
        )

        if limit_users is not None and len(cases) >= limit_users:
            break

    return cases


async def recommend_candidate_hits_for_case(
    case: UserEvaluationCase,
    *,
    search_service: SearchService,
    joke_repository: JokeRepository,
    candidate_count: int,
    negative_weight: float,
    multi_interest: bool = False,
) -> list[SearchHit]:
    excluded_joke_ids = set(case.train_liked_ids) | set(case.train_disliked_ids)
    likes = _vectors_for_jokes(case.train_liked_ids, search_service=search_service)
    vector = build_recommendation_profile_vector(
        liked_vectors=likes,
        disliked_vectors=_vectors_for_jokes(case.train_disliked_ids, search_service=search_service),
        negative_weight=negative_weight,
    )
    if vector is None:
        return await _cold_start_candidates(
            joke_repository,
            excluded_joke_ids=excluded_joke_ids,
            candidate_count=candidate_count,
        )

    hits = await search_service.search_vector_hits(
        vector,
        limit=candidate_count + len(excluded_joke_ids),
    )
    baseline = await _filter_active_candidate_hits(
        hits,
        joke_repository=joke_repository,
        excluded_joke_ids=excluded_joke_ids,
        candidate_count=candidate_count,
    )
    if not multi_interest or len(likes) < 2:
        return baseline
    seeds = _diverse_seeds(likes, 4)
    if len(seeds) < 2:
        return baseline
    lists: list[list[SearchHit]] = []
    for seed in seeds:
        neighbors = await search_service.search_vector_hits(
            seed, limit=candidate_count + len(excluded_joke_ids),
        )
        lists.append(await _filter_active_candidate_hits(
            neighbors,
            joke_repository=joke_repository,
            excluded_joke_ids=excluded_joke_ids,
            candidate_count=candidate_count,
        ))
    return _merge_candidates(baseline, lists, candidate_count)


def _diverse_seeds(likes: list[FloatArray], count: int) -> list[FloatArray]:
    if not likes or count <= 0:
        return []
    # Most recent like first, then maximize distance to the nearest selected seed.
    matrix = as_float_matrix(likes)
    selected = [0]
    closest = matrix @ matrix[0]
    while len(selected) < min(count, len(likes)):
        closest[selected] = np.inf
        index = int(np.argmin(closest))
        if closest[index] >= 0.99999:
            break
        selected.append(index)
        closest = np.maximum(closest, matrix @ matrix[index])
    return [likes[i] for i in selected]


def _merge_candidates(
    baseline: list[SearchHit], neighbors: list[list[SearchHit]], limit: int,
) -> list[SearchHit]:
    unique: dict[int, SearchHit] = {}
    for hit in baseline[:limit // 2]:
        unique[hit.joke_id] = hit
    for position in range(max(map(len, neighbors), default=0)):
        for hits in neighbors:
            if position < len(hits) and len(unique) < limit:
                hit = hits[position]
                unique.setdefault(hit.joke_id, hit)
        if len(unique) >= limit:
            break
    for hit in baseline:
        if len(unique) >= limit:
            break
        unique.setdefault(hit.joke_id, hit)
    return [
        SearchHit(joke_id=hit.joke_id, score=hit.score, rank=rank)
        for rank, hit in enumerate(unique.values(), start=1)
    ]


async def _rank_candidate_hits(
    case: UserEvaluationCase,
    *,
    candidate_hits: list[SearchHit],
    joke_repository: JokeRepository,
    search_service: SearchService,
    ranker: RecommendationRanker,
    negative_weight: float,
) -> list[int]:
    jokes = await joke_repository.get_many_by_ids(
        [*case.train_liked_ids, *(hit.joke_id for hit in candidate_hits)]
    )
    texts = {j.id: j.text for j in jokes}
    context = build_recommendation_feature_context(
        liked_length=mean_liked_length(texts[j] for j in case.train_liked_ids if j in texts),
        liked_vectors=_vectors_for_jokes(case.train_liked_ids, search_service=search_service),
        disliked_vectors=_vectors_for_jokes(case.train_disliked_ids, search_service=search_service),
        negative_weight=negative_weight,
    )
    rows: list[tuple[int, int, tuple[float, ...]]] = []
    for baseline_position, hit in enumerate(candidate_hits, start=1):
        try:
            joke_vector = search_service.get_joke_vector(hit.joke_id)
        except JokeVectorNotFoundError:
            continue

        feature_vector = build_recommendation_feature_vector(
            joke_vector=joke_vector,
            context=context,
            joke_text=texts[hit.joke_id],
        )
        rows.append(
            (
                hit.joke_id,
                baseline_position,
                tuple(float(value) for value in feature_vector),
            ),
        )

    if not rows:
        return []

    scores = ranker.predict(as_float_matrix([row[2] for row in rows]))
    if len(scores) != len(rows):
        msg = "Ranker returned a different number of scores than feature rows"
        raise ValueError(msg)

    scored_rows = [
        (joke_id, float(scores[index]), baseline_position)
        for index, (joke_id, baseline_position, _) in enumerate(rows)
    ]
    return [
        joke_id
        for joke_id, _, _ in sorted(
            scored_rows,
            key=lambda item: (-item[1], item[2], item[0]),
        )
    ]


def _vectors_for_jokes(
    joke_ids: list[int],
    *,
    search_service: SearchService,
) -> list[FloatArray]:
    vectors: list[FloatArray] = []
    for joke_id in joke_ids:
        try:
            vectors.append(search_service.get_joke_vector(joke_id))
        except JokeVectorNotFoundError:
            continue
    return vectors


async def _filter_active_candidate_hits(
    hits: list[SearchHit],
    *,
    joke_repository: JokeRepository,
    excluded_joke_ids: set[int],
    candidate_count: int,
) -> list[SearchHit]:
    candidate_ids = [hit.joke_id for hit in hits if hit.joke_id not in excluded_joke_ids]
    jokes = await joke_repository.get_many_by_ids(candidate_ids)
    active_joke_ids = {joke.id for joke in jokes if joke.is_active}
    filtered_hits = [
        hit
        for hit in hits
        if hit.joke_id not in excluded_joke_ids and hit.joke_id in active_joke_ids
    ][:candidate_count]
    return [
        SearchHit(joke_id=hit.joke_id, score=hit.score, rank=rank)
        for rank, hit in enumerate(filtered_hits, start=1)
    ]


async def _cold_start_candidates(
    joke_repository: JokeRepository,
    *,
    excluded_joke_ids: set[int],
    candidate_count: int,
) -> list[SearchHit]:
    candidate_ids: list[int] = []
    offset = 0
    batch_size = max(candidate_count, 100)
    while len(candidate_ids) < candidate_count:
        jokes = await joke_repository.list_active(limit=batch_size, offset=offset)
        if not jokes:
            break
        candidate_ids.extend(
            joke.id for joke in jokes if joke.id not in excluded_joke_ids
        )
        offset += len(jokes)
    return [
        SearchHit(joke_id=joke_id, score=0.0, rank=rank)
        for rank, joke_id in enumerate(candidate_ids[:candidate_count], start=1)
    ]
