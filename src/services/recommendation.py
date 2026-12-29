from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import zip_longest
from typing import TYPE_CHECKING

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from db.models import InteractionEventType, RecommendationMode, UserSettings
from db.repositories.interactions import InteractionRepository
from db.repositories.jokes import JokeRepository
from db.repositories.settings import UserSettingsRepository
from db.repositories.users import UserRepository
from ml.recommendation.diversity import diversify_hits
from ml.recommendation.features import (
    build_recommendation_feature_context,
    build_recommendation_feature_vector,
    mean_liked_length,
)
from ml.recommendation.feedback import FeedbackLabel
from ml.recommendation.interests import Interest, cluster_likes
from ml.recommendation.profile import (
    adaptive_negative_weight,
    recent_like_weights,
)
from ml.recommendation.profile import (
    build_recommendation_profile_vector as build_recommendation_profile_vector,
)
from ml.retrieval import JokeVectorNotFoundError, SearchHit
from ml.vectors import FloatArray, as_float_matrix
from services.preferences import PreferencesService
from services.search import SearchService

if TYPE_CHECKING:
    from ml.recommendation.ranker import RecommendationRanker

DEFAULT_NEGATIVE_PROFILE_WEIGHT = 0.35
DEFAULT_RECOMMENDATION_CANDIDATE_POOL_SIZE = 200
MAX_RECOMMENDATION_CANDIDATE_POOL_SIZE = 500
MIXED_PERSONALIZED_INTERVAL = 2


class RecommendationServiceError(ValueError):
    """Base error for recommendation operations."""


class RecommendationUserNotFoundError(RecommendationServiceError):
    """Raised when a user does not exist."""


@dataclass(frozen=True)
class UserRecommendationProfile:
    user_id: int
    liked_count: int
    disliked_count: int
    vector: FloatArray | None
    liked_ids: tuple[int, ...] = ()
    liked_vectors: tuple[FloatArray, ...] = ()
    disliked_vectors: tuple[FloatArray, ...] = ()

    @property
    def is_personalized(self) -> bool:
        return self.vector is not None


class RecommendationService:
    def __init__(
        self,
        session: AsyncSession,
        *,
        ranker: RecommendationRanker | None = None,
        negative_weight: float = DEFAULT_NEGATIVE_PROFILE_WEIGHT,
        candidate_pool_size: int = DEFAULT_RECOMMENDATION_CANDIDATE_POOL_SIZE,
    ) -> None:
        self._interactions = InteractionRepository(session)
        self._jokes = JokeRepository(session)
        self._preferences = PreferencesService(session)
        self._settings = UserSettingsRepository(session)
        self._users = UserRepository(session)
        self._ranker = ranker
        self._negative_weight = negative_weight
        self._candidate_pool_size = candidate_pool_size

    async def build_user_profile(
        self,
        *,
        user_id: int,
        search_service: SearchService,
    ) -> UserRecommendationProfile:
        await self._require_user(user_id)
        return await self._build_user_profile(user_id=user_id, search_service=search_service)

    async def _build_user_profile(
        self,
        *,
        user_id: int,
        search_service: SearchService,
    ) -> UserRecommendationProfile:
        liked_ids = await self._preferences.list_liked(user_id)
        disliked_ids = await self._preferences.list_disliked(user_id)

        liked_vectors = _vectors_for_jokes(liked_ids, search_service=search_service)
        disliked_vectors = _vectors_for_jokes(disliked_ids, search_service=search_service)
        vector = build_recommendation_profile_vector(
            liked_vectors=liked_vectors,
            disliked_vectors=disliked_vectors,
            negative_weight=self._negative_weight,
        )
        return UserRecommendationProfile(
            user_id=user_id,
            liked_ids=tuple(liked_ids),
            liked_count=len(liked_ids),
            disliked_count=len(disliked_ids),
            vector=vector,
            liked_vectors=tuple(liked_vectors),
            disliked_vectors=tuple(disliked_vectors),
        )

    async def recommend_hits(
        self,
        *,
        user_id: int,
        search_service: SearchService,
        limit: int = 10,
        offset: int = 0,
        previous_ids: tuple[int, ...] = (),
    ) -> list[SearchHit]:
        if limit <= 0:
            return []
        if offset < 0:
            msg = "Recommendation offset must be non-negative"
            raise ValueError(msg)

        await self._require_user(user_id)
        settings = await self._settings.get_or_create_by_user_id(user_id)
        excluded_joke_ids = await self._excluded_joke_ids(user_id, settings=settings)

        if settings.recommendation_mode == RecommendationMode.RANDOM:
            return await self._random_hits(
                excluded_joke_ids=excluded_joke_ids,
                limit=limit,
                offset=offset,
            )

        profile = await self._build_user_profile(
            user_id=user_id,
            search_service=search_service,
        )
        if profile.vector is None:
            if settings.recommendation_mode == RecommendationMode.PERSONALIZED:
                return []
            return await self._cold_start_hits(
                search_service=search_service,
                previous_ids=previous_ids,
                excluded_joke_ids=excluded_joke_ids,
                limit=limit,
                offset=offset,
            )

        if settings.recommendation_mode == RecommendationMode.PERSONALIZED:
            return await self._personalized_hits(
                previous_ids=previous_ids,
                profile=profile,
                search_service=search_service,
                excluded_joke_ids=excluded_joke_ids,
                limit=limit,
                offset=offset,
            )

        target_count = limit + offset
        personalized_hits = await self._personalized_hits(
            previous_ids=previous_ids,
            profile=profile,
            search_service=search_service,
            excluded_joke_ids=excluded_joke_ids,
            limit=target_count,
            offset=0,
        )
        random_hits = await self._random_hits(
            excluded_joke_ids=excluded_joke_ids | {hit.joke_id for hit in personalized_hits},
            limit=target_count,
            offset=0,
        )
        mixed_hits = _mix_personalized_and_random_hits(
            personalized_hits=personalized_hits,
            random_hits=random_hits,
            limit=target_count,
        )
        return _rank_hits(mixed_hits[offset : offset + limit], offset=offset)

    async def _personalized_hits(
        self,
        *,
        profile: UserRecommendationProfile,
        search_service: SearchService,
        excluded_joke_ids: set[int],
        limit: int,
        offset: int,
        previous_ids: tuple[int, ...],
    ) -> list[SearchHit]:
        if profile.vector is None:
            return []

        candidate_limit = _candidate_limit(
            limit=limit,
            offset=offset,
            candidate_pool_size=self._candidate_pool_size,
        )
        candidate_hits = await search_service.search_vector_hits(
            profile.vector,
            limit=candidate_limit,
        )
        filtered_hits = await self._filter_hits(
            candidate_hits,
            excluded_joke_ids=excluded_joke_ids,
            candidate_count=candidate_limit,
        )
        interests = cluster_likes(profile.liked_vectors)
        candidates = await self._with_interests(
            filtered_hits,
            interests=interests,
            search_service=search_service,
            excluded=excluded_joke_ids,
            candidate_limit=candidate_limit,
        )
        vectors = _candidate_vectors([hit.joke_id for hit in candidates], search_service)
        scores = None
        if self._ranker is not None:
            predictions = await self._candidate_scores(
                profile, interests, vectors, {"LightGBM": self._ranker}
            )
            scores = predictions.get("LightGBM")
        ordered = _order_candidates(
            candidates,
            vectors=vectors,
            previous=_vectors_for_jokes(list(previous_ids), search_service=search_service),
            limit=offset + limit,
            scores=scores,
        )
        return _rank_hits(ordered[offset:], offset=offset)

    async def _with_interests(
        self,
        candidates: list[SearchHit],
        *,
        interests: tuple[Interest, ...],
        search_service: SearchService,
        excluded: set[int],
        candidate_limit: int,
    ) -> list[SearchHit]:
        if not interests:
            return candidates
        sources = []
        for interest in interests:
            neighbors = await search_service.search_vector_hits(
                interest.center, limit=candidate_limit
            )
            sources.append(
                await self._filter_hits(
                    neighbors,
                    excluded_joke_ids=excluded,
                    candidate_count=candidate_limit,
                )
            )
        return _blend_interests(candidates, sources)

    async def comparison_lists(
        self,
        user_id: int,
        *,
        search_service: SearchService,
        excluded: set[int],
        previous_ids: tuple[int, ...],
        history: list[FeedbackLabel],
        experiments: dict[str, RecommendationRanker],
        limit: int = 10,
    ) -> dict[str, list[int]]:
        profile = await self.build_user_profile(user_id=user_id, search_service=search_service)
        if profile.vector is None:
            raise RecommendationServiceError("Сначала оцени несколько анекдотов в обычной ленте.")

        interests = cluster_likes(profile.liked_vectors)
        sizes = (self._candidate_pool_size, 2 * self._candidate_pool_size)
        # Search each center once. Truncate before filtering to match normal pagination.
        sources = [
            await search_service.search_vector_hits(vector, limit=max(sizes))
            for vector in (profile.vector, *(i.center for i in interests))
        ]
        ids = {hit.joke_id for source in sources for hit in source} - excluded
        active = await self._jokes.get_active_ids(list(ids))
        pools: dict[str, list[SearchHit]] = {}
        for size in sizes:
            filtered = [
                [hit for hit in source[:size] if hit.joke_id in active]
                for source in sources
            ]
            global_hits = filtered[0]
            if len(global_hits) < limit:
                continue
            pools[f"Общий профиль · {size}"] = global_hits
            if interests:
                pools[f"Профиль + кластеры · {size}"] = _blend_interests(
                    global_hits, filtered[1:]
                )
        # Additional controls vary only retrieval; using the same MMR avoids a
        # separate feature matrix (and different training distribution) per query.
        controls: dict[str, list[SearchHit]] = {}
        largest = pools.get(f"Общий профиль · {max(sizes)}")
        if largest:
            controls = await self._retrieval_controls(
                profile=profile, history=history, interests=interests,
                search_service=search_service,
                global_hits=largest, excluded=excluded, size=max(sizes),
            )
            pools.update(controls)
        if not pools:
            raise RecommendationServiceError("В подборке не хватает новых анекдотов.")

        models: dict[str, RecommendationRanker] = {}
        if self._ranker is not None:
            models["LightGBM"] = self._ranker
        models.update(experiments)
        # One feature matrix and one prediction per model for the entire round.
        candidates = dict.fromkeys(hit.joke_id for pool in pools.values() for hit in pool)
        vectors = _candidate_vectors(list(candidates), search_service)
        scores = await self._candidate_scores(profile, interests, vectors, models)
        previous = _vectors_for_jokes(list(previous_ids), search_service=search_service)
        variants: dict[str, list[int]] = {}
        for name, pool in pools.items():
            for method, predictions in scores.items():
                if name in controls and predictions is not None:
                    continue
                # Compare feature subsets on one identical pool to limit the round length.
                if method.startswith("LGB-") and name != f"Общий профиль · {max(sizes)}":
                    continue
                top = _order_candidates(
                    pool, vectors=vectors, previous=previous, scores=predictions, limit=limit,
                )
                if len(top) == limit:
                    variants[f"{name} · {method}"] = [hit.joke_id for hit in top]
        if len(variants) < 2:
            raise RecommendationServiceError("В подборках не хватает новых анекдотов.")
        return variants

    async def _retrieval_controls(
        self,
        *,
        profile: UserRecommendationProfile,
        history: list[FeedbackLabel],
        interests: tuple[Interest, ...],
        search_service: SearchService,
        global_hits: list[SearchHit],
        excluded: set[int],
        size: int,
    ) -> dict[str, list[SearchHit]]:
        controls: dict[str, list[SearchHit]] = {}
        if interests and len(interests) != 3:
            controls[f"Профиль + 3 кластера · {size}"] = await self._with_interests(
                global_hits, interests=cluster_likes(profile.liked_vectors, fixed_three=True),
                search_service=search_service, excluded=excluded, candidate_limit=size,
            )

        # Keep timestamps aligned with their vectors even if an ID left the index.
        likes = []
        times = []
        for label in history:
            if label.event_type != InteractionEventType.LIKE:
                continue
            try:
                likes.append(search_service.get_joke_vector(label.joke_id))
            except JokeVectorNotFoundError:
                continue
            times.append(label.created_at)
        if not likes:
            return controls
        weights = recent_like_weights(times)
        adaptive = adaptive_negative_weight(len(profile.disliked_vectors), self._negative_weight)
        options: list[tuple[str, list[float] | None, float]] = []
        has_recency = len(set(weights)) > 1
        if has_recency:
            options.append(("Свежесть", weights, self._negative_weight))
        if profile.disliked_vectors:
            options.append(("Вес дизлайков", None, adaptive))
            if has_recency:
                options.append(("Свежесть + вес дизлайков", weights, adaptive))
        for name, liked_weights, negative_weight in options:
            vector = build_recommendation_profile_vector(
                liked_vectors=likes,
                disliked_vectors=list(profile.disliked_vectors),
                negative_weight=negative_weight,
                liked_weights=liked_weights,
            )
            if vector is None:
                continue
            hits = await search_service.search_vector_hits(vector, limit=size)
            controls[f"{name} · {size}"] = await self._filter_hits(
                hits, excluded_joke_ids=excluded, candidate_count=size,
            )
        return controls

    async def _candidate_scores(
        self,
        profile: UserRecommendationProfile,
        interests: tuple[Interest, ...],
        vectors: dict[int, FloatArray],
        models: dict[str, RecommendationRanker],
    ) -> dict[str, dict[int, float] | None]:
        scores: dict[str, dict[int, float] | None] = {"Без модели": None}
        if not models or not vectors:
            return scores
        jokes = await self._jokes.get_many_by_ids([*vectors, *profile.liked_ids])
        texts = {j.id: j.text for j in jokes}
        context = build_recommendation_feature_context(
            interests=interests,
            liked_vectors=list(profile.liked_vectors),
            disliked_vectors=list(profile.disliked_vectors),
            liked_length=mean_liked_length(texts[i] for i in profile.liked_ids if i in texts),
            negative_weight=self._negative_weight,
        )
        features = as_float_matrix([
            build_recommendation_feature_vector(
                joke_vector=vector, joke_text=texts[joke_id], context=context,
            )
            for joke_id, vector in vectors.items()
        ])
        for name, model in models.items():
            values = model.predict(features)
            if len(values) != len(vectors) or not np.isfinite(values).all():
                raise ValueError("Invalid ranker predictions")
            scores[name] = dict(zip(vectors, map(float, values), strict=True))
        return scores

    async def recommend(
        self,
        user_id: int,
        *,
        search_service: SearchService,
        limit: int = 10,
        offset: int = 0,
    ) -> list[int]:
        return [
            hit.joke_id
            for hit in await self.recommend_hits(
                user_id=user_id,
                search_service=search_service,
                limit=limit,
                offset=offset,
            )
        ]

    async def _filter_hits(
        self,
        hits: list[SearchHit],
        *,
        excluded_joke_ids: set[int],
        candidate_count: int,
    ) -> list[SearchHit]:
        candidate_ids = [hit.joke_id for hit in hits if hit.joke_id not in excluded_joke_ids]
        candidate_jokes = await self._jokes.get_many_by_ids(candidate_ids)
        active_joke_ids = {joke.id for joke in candidate_jokes if joke.is_active}

        return [
            hit
            for hit in hits
            if hit.joke_id not in excluded_joke_ids and hit.joke_id in active_joke_ids
        ][:candidate_count]

    async def _cold_start_hits(
        self,
        *,
        search_service: SearchService,
        previous_ids: tuple[int, ...],
        excluded_joke_ids: set[int],
        limit: int,
        offset: int,
    ) -> list[SearchHit]:
        target_count = offset + limit
        joke_ids: list[int] = []
        db_offset = 0
        # Use a stable window so adjacent pages don't shuffle the same items back in.
        pool_size = max(target_count, 100)
        while len(joke_ids) < pool_size:
            jokes = await self._jokes.list_active(limit=pool_size, offset=db_offset)
            if not jokes:
                break

            joke_ids.extend(joke.id for joke in jokes if joke.id not in excluded_joke_ids)
            db_offset += len(jokes)
            if len(jokes) < pool_size:
                break

        joke_ids = joke_ids[:pool_size]
        vectors = _candidate_vectors(joke_ids, search_service)
        candidates = [
            SearchHit(joke_id=joke_id, score=0.0, rank=rank)
            for rank, joke_id in enumerate(vectors, start=1)
        ]
        ordered = diversify_hits(
            candidates,
            vectors=list(vectors.values()),
            previous=_vectors_for_jokes(list(previous_ids), search_service=search_service),
            limit=target_count,
            penalty=1.0,
        )
        # New catalog entries may still be waiting for the next index build.
        order = [hit.joke_id for hit in ordered]
        order.extend(joke_id for joke_id in joke_ids if joke_id not in vectors)
        selected_ids = order[offset : offset + limit]
        return [
            SearchHit(joke_id=joke_id, score=0.0, rank=offset + rank)
            for rank, joke_id in enumerate(selected_ids, start=1)
        ]

    async def _random_hits(
        self,
        *,
        excluded_joke_ids: set[int],
        limit: int,
        offset: int,
    ) -> list[SearchHit]:
        target_count = limit + offset
        jokes = await self._jokes.list_random_active(
            limit=target_count,
            excluded_ids=list(excluded_joke_ids),
        )
        selected_jokes = jokes[offset : offset + limit]
        return [
            SearchHit(joke_id=joke.id, score=0.0, rank=offset + rank)
            for rank, joke in enumerate(selected_jokes, start=1)
        ]

    async def _require_user(self, user_id: int) -> None:
        user = await self._users.get(user_id)
        if user is None:
            msg = f"User not found: {user_id}"
            raise RecommendationUserNotFoundError(msg)

    async def _excluded_joke_ids(
        self,
        user_id: int,
        *,
        settings: UserSettings,
    ) -> set[int]:
        seen_joke_ids = await self._list_excluded_by_event_policy(
            user_id=user_id,
            event_types=[InteractionEventType.VIEW, InteractionEventType.LIKE],
            repeat_days=settings.view_repeat_days,
        )
        disliked_joke_ids = await self._list_excluded_by_latest_feedback_policy(
            user_id=user_id,
            feedback=InteractionEventType.DISLIKE,
            repeat_days=settings.dislike_repeat_days,
        )
        return set(seen_joke_ids) | set(disliked_joke_ids)

    async def _list_excluded_by_event_policy(
        self,
        *,
        user_id: int,
        event_types: list[InteractionEventType],
        repeat_days: int | None,
    ) -> list[int]:
        if repeat_days == 0:
            return []
        return await self._interactions.list_joke_ids_by_events(
            user_id=user_id,
            event_types=event_types,
            created_after=_created_after_for_policy(repeat_days),
        )

    async def _list_excluded_by_latest_feedback_policy(
        self,
        *,
        user_id: int,
        feedback: InteractionEventType,
        repeat_days: int | None,
    ) -> list[int]:
        if repeat_days == 0:
            return []
        return await self._interactions.list_joke_ids_by_latest_feedback(
            user_id=user_id,
            feedback=feedback,
            created_after=_created_after_for_policy(repeat_days),
        )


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


def _candidate_limit(
    *,
    limit: int,
    offset: int,
    candidate_pool_size: int,
) -> int:
    requested_window = (limit + offset) * 5
    return min(
        MAX_RECOMMENDATION_CANDIDATE_POOL_SIZE,
        max(candidate_pool_size, requested_window),
    )


def _mix_personalized_and_random_hits(
    *,
    personalized_hits: list[SearchHit],
    random_hits: list[SearchHit],
    limit: int,
) -> list[SearchHit]:
    mixed_hits: list[SearchHit] = []
    personalized_index = 0
    random_index = 0
    seen_joke_ids: set[int] = set()

    while len(mixed_hits) < limit and (
        personalized_index < len(personalized_hits) or random_index < len(random_hits)
    ):
        for _ in range(MIXED_PERSONALIZED_INTERVAL):
            if personalized_index >= len(personalized_hits) or len(mixed_hits) >= limit:
                break
            hit = personalized_hits[personalized_index]
            personalized_index += 1
            if hit.joke_id in seen_joke_ids:
                continue
            seen_joke_ids.add(hit.joke_id)
            mixed_hits.append(hit)

        while random_index < len(random_hits) and len(mixed_hits) < limit:
            hit = random_hits[random_index]
            random_index += 1
            if hit.joke_id in seen_joke_ids:
                continue
            seen_joke_ids.add(hit.joke_id)
            mixed_hits.append(hit)
            break

    return mixed_hits


def _blend_interests(
    global_hits: list[SearchHit], sources: list[list[SearchHit]]
) -> list[SearchHit]:
    """Keep the same filtered budget, assigning half to distinct local neighbors."""
    size = len(global_hits)
    keep = (size + 1) // 2
    selected = {hit.joke_id: hit for hit in global_hits[:keep]}
    for group in zip_longest(*sources):
        for hit in group:
            if len(selected) == size:
                break
            if hit is not None:
                selected.setdefault(hit.joke_id, hit)
        if len(selected) == size:
            break
    for hit in global_hits[keep:]:
        if len(selected) == size:
            break
        selected.setdefault(hit.joke_id, hit)
    return _rank_hits(list(selected.values()), offset=0)


def _candidate_vectors(ids: list[int], search_service: SearchService) -> dict[int, FloatArray]:
    vectors = {}
    for joke_id in ids:
        try:
            vectors[joke_id] = search_service.get_joke_vector(joke_id)
        except JokeVectorNotFoundError:
            continue
    return vectors


def _order_candidates(
    hits: list[SearchHit],
    *,
    vectors: dict[int, FloatArray],
    previous: list[FloatArray],
    scores: dict[int, float] | None,
    limit: int,
) -> list[SearchHit]:
    ranked = [hit for hit in hits if hit.joke_id in vectors]
    if scores is not None:
        # Preserve retrieval order for tied predictions.
        ranked = [
            SearchHit(joke_id=hit.joke_id, score=scores[hit.joke_id], rank=hit.rank)
            for hit in ranked
        ]
        ranked.sort(key=lambda hit: -hit.score)
    return diversify_hits(
        ranked,
        vectors=[vectors[hit.joke_id] for hit in ranked],
        previous=previous,
        limit=limit,
    )


def _rank_hits(hits: list[SearchHit], *, offset: int) -> list[SearchHit]:
    return [
        SearchHit(joke_id=hit.joke_id, score=hit.score, rank=offset + rank)
        for rank, hit in enumerate(hits, start=1)
    ]


def _created_after_for_policy(repeat_days: int | None) -> datetime | None:
    if repeat_days is None:
        return None
    return datetime.now(UTC) - timedelta(days=repeat_days)
