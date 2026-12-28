from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import zip_longest
from typing import TYPE_CHECKING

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
)
from ml.recommendation.interests import Interest, cluster_likes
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
        return self._order_candidates(
            candidates,
            profile=profile,
            search_service=search_service,
            previous_ids=previous_ids,
            limit=limit,
            offset=offset,
            ranker=self._ranker,
            interests=interests,
        )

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
        limit: int = 10,
    ) -> tuple[list[int], list[int]]:
        if self._ranker is None:
            raise RecommendationServiceError("Для сравнения нужен LightGBM.")
        profile = await self.build_user_profile(user_id=user_id, search_service=search_service)
        if profile.vector is None:
            raise RecommendationServiceError("Сначала оцени несколько анекдотов в обычной ленте.")
        pool = await search_service.search_vector_hits(
            profile.vector, limit=self._candidate_pool_size
        )
        candidates = await self._filter_hits(
            pool,
            excluded_joke_ids=excluded,
            candidate_count=self._candidate_pool_size,
        )

        interests = cluster_likes(profile.liked_vectors)
        if not interests:
            raise RecommendationServiceError(
                "Для сравнения нужны минимум 6 лайков и 3 разных вектора."
            )
        mixed = await self._with_interests(
            candidates,
            interests=interests,
            search_service=search_service,
            excluded=excluded,
            candidate_limit=self._candidate_pool_size,
        )
        if {h.joke_id for h in mixed} == {h.joke_id for h in candidates}:
            raise RecommendationServiceError("В кластерах пока нет новых кандидатов.")

        def top(pool_hits: list[SearchHit]) -> list[int]:
            hits = self._order_candidates(
                pool_hits,
                profile=profile,
                search_service=search_service,
                previous_ids=previous_ids,
                limit=limit,
                offset=0,
                ranker=self._ranker,
                interests=interests,
            )
            if len(hits) != limit:
                raise RecommendationServiceError("В подборке не хватает новых анекдотов.")
            return [hit.joke_id for hit in hits]

        return top(candidates), top(mixed)

    def _order_candidates(
        self,
        filtered_hits: list[SearchHit],
        *,
        profile: UserRecommendationProfile,
        search_service: SearchService,
        previous_ids: tuple[int, ...],
        limit: int,
        offset: int,
        ranker: RecommendationRanker | None,
        interests: tuple[Interest, ...] | None = None,
    ) -> list[SearchHit]:
        vectors: dict[int, FloatArray] = {}
        for hit in filtered_hits:
            try:
                vectors[hit.joke_id] = search_service.get_joke_vector(hit.joke_id)
            except JokeVectorNotFoundError:
                continue
        ranked = [hit for hit in filtered_hits if hit.joke_id in vectors]
        if ranker is not None and ranked:
            ranked = _rerank_hits_with_ranker(
                ranked,
                profile=profile,
                vectors=vectors,
                ranker=ranker,
                interests=interests,
                negative_weight=self._negative_weight,
            )
        ordered = diversify_hits(
            ranked,
            vectors=[vectors[hit.joke_id] for hit in ranked],
            previous=_vectors_for_jokes(list(previous_ids), search_service=search_service),
            limit=offset + limit,
        )
        return _rank_hits(ordered[offset:], offset=offset)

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
        excluded_joke_ids: set[int],
        limit: int,
        offset: int,
    ) -> list[SearchHit]:
        target_count = offset + limit
        joke_ids: list[int] = []
        db_offset = 0
        batch_size = max(target_count, 100)

        while len(joke_ids) < target_count:
            jokes = await self._jokes.list_active(limit=batch_size, offset=db_offset)
            if not jokes:
                break

            joke_ids.extend(joke.id for joke in jokes if joke.id not in excluded_joke_ids)
            db_offset += len(jokes)

        selected_ids = joke_ids[offset : offset + limit]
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


def _rerank_hits_with_ranker(
    hits: list[SearchHit],
    *,
    profile: UserRecommendationProfile,
    vectors: dict[int, FloatArray],
    ranker: RecommendationRanker,
    interests: tuple[Interest, ...] | None,
    negative_weight: float,
) -> list[SearchHit]:
    context = build_recommendation_feature_context(
        interests=interests,
        liked_vectors=list(profile.liked_vectors),
        disliked_vectors=list(profile.disliked_vectors),
        negative_weight=negative_weight,
    )
    features = [
        build_recommendation_feature_vector(joke_vector=vectors[hit.joke_id], context=context)
        for hit in hits
    ]
    scores = ranker.predict(as_float_matrix(features))
    if len(scores) != len(hits):
        raise ValueError("Ranker returned a different number of scores than feature rows")

    # Stable sort keeps retrieval order for tied LightGBM predictions.
    return [
        SearchHit(joke_id=hits[i].joke_id, score=float(scores[i]), rank=rank)
        for rank, i in enumerate(sorted(range(len(hits)), key=lambda i: -scores[i]), start=1)
    ]


def _rank_hits(hits: list[SearchHit], *, offset: int) -> list[SearchHit]:
    return [
        SearchHit(joke_id=hit.joke_id, score=hit.score, rank=offset + rank)
        for rank, hit in enumerate(hits, start=1)
    ]


def _created_after_for_policy(repeat_days: int | None) -> datetime | None:
    if repeat_days is None:
        return None
    return datetime.now(UTC) - timedelta(days=repeat_days)
