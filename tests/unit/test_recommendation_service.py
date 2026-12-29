from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from db.base import Base
from db.models import (
    BlindTrial,
    ContextType,
    Interaction,
    InteractionEventType,
    Joke,
    RecommendationMode,
    User,
)
from db.repositories.interactions import InteractionCreate, InteractionRepository
from ml.embeddings import TextEmbedder
from ml.retrieval import NumpyVectorIndex
from ml.vectors import FloatArray, as_float_matrix, as_float_vector
from services.blind import create_trial, open_trial, result, vote
from services.recommendation import RecommendationService, RecommendationUserNotFoundError
from services.search import SearchService
from services.settings import SettingsService


class StaticEmbedder:
    @property
    def model_name(self) -> str:
        return "static"

    def encode(self, texts: Sequence[str], *, batch_size: int = 32) -> FloatArray:
        del batch_size
        return as_float_matrix([[1.0, 0.0] for _ in texts])


class ReverseCandidateScoreRanker:
    def predict(self, features: FloatArray) -> FloatArray:
        return as_float_vector([-float(value) for value in features[:, 0]])


async def test_blind_trial_freezes_all_lists_and_publishes_only_complete_votes() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        maker = async_sessionmaker(engine, expire_on_commit=False)
        async with maker() as session:
            user = User(telegram_user_id=123)
            jokes = [Joke(text=str(i)) for i in range(226)]
            session.add_all([user, *jokes])
            await session.flush()
            started = datetime.now(UTC) - timedelta(days=1)
            session.add_all(
                Interaction(
                    created_at=started + timedelta(minutes=joke.id),
                    user_id=user.id,
                    joke_id=joke.id,
                    event_type=InteractionEventType.LIKE,
                    context_type=ContextType.SEARCH,
                )
                for joke in jokes[:6]
            )
            await session.commit()
            search = _search_service(
                joke_ids=[j.id for j in jokes],
                embeddings=[
                    [1.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [0.0, 1.0],
                    [0.0, -1.0],
                    [0.0, -1.0],
                ]
                + [[1.0, i / 500] for i in range(200)]
                + [[0.0, 1.0]] * 20,
            )
            assert await open_trial(session, 123) is None
            trial = await create_trial(session, 123, search, ReverseCandidateScoreRanker(), "test")
            assert len(trial.baseline) == len(trial.ranked) == 10
            assert trial.baseline != trial.ranked
            await SettingsService(session).update_settings(
                user_id=user.id, fields={"recommendation_mode": RecommendationMode.PERSONALIZED}
            )
            regular = await RecommendationService(
                session,
                ranker=ReverseCandidateScoreRanker(),
            ).recommend(user.id, search_service=search)
            assert regular == trial.ranked
            assert set(trial.ranked) & {j.id for j in jokes[-20:]}
            assert not set(trial.baseline) & {j.id for j in jokes[-20:]}
            assert jokes[0].id not in trial.presentation
            assert trial.variants
            assert sum("LightGBM" in name for name in trial.variants) == 4
            assert not any("LogReg" in name for name in trial.variants)
            assert not any("дизлайков" in name for name in trial.variants)
            assert all(len(set(ids)) == 10 for ids in trial.variants.values())
            union = {j for ids in trial.variants.values() for j in ids}
            assert sorted(trial.presentation) == sorted(union)
            vote(session, trial, False)
            await session.commit()
        async with maker() as session:
            resumed = await open_trial(session, 123)
            assert resumed and resumed.votes == [False]
            assert resumed.variants == trial.variants
            assert len(list(await session.scalars(select(Interaction)))) == 6
            resumed.votes = resumed.votes[:-1]
            for joke_id in resumed.presentation:
                vote(session, resumed, joke_id == resumed.baseline[0])
            await session.commit()
            assert await open_trial(session, 123) is None
            assert "LIKES@10 и NDCG@10" in result(resumed)
            assert "1/10" in result(resumed)
            assert "1.000" in result(resumed)
            assert "Профиль + кластеры" in result(resumed)
            assert len(list(await session.scalars(select(Interaction)))) == 6 + len(resumed.votes)
            # The next round has both classes, so all three rankers are available.
            second = await create_trial(session, 123, search, ReverseCandidateScoreRanker(), "v2")
            assert second.variants and len(second.variants) >= 12
            assert any("Свежесть" in name for name in second.variants)
            assert any("Вес дизлайков" in name for name in second.variants)
            assert sum("LogReg" in name for name in second.variants) == 4
            assert set(second.presentation).isdisjoint(resumed.presentation)
            for _ in second.presentation:
                vote(session, second, False)
            assert result(second).count("0/10") == len(second.variants)
            await SettingsService(session).reset_history(user.id)
            assert await session.get(type(resumed), resumed.id) is None
    finally:
        await engine.dispose()


async def test_recommendation_service_uses_profile_and_filters_known_jokes() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        async with session_maker() as session:
            user = User(telegram_user_id=123)
            liked = Joke(text="liked")
            disliked = Joke(text="disliked")
            candidate = Joke(text="candidate")
            viewed = Joke(text="viewed")
            inactive = Joke(text="inactive", is_active=False)
            session.add_all([user, liked, disliked, candidate, viewed, inactive])
            await session.flush()

            interactions = InteractionRepository(session)
            await interactions.create(
                InteractionCreate(
                    user_id=user.id,
                    joke_id=liked.id,
                    event_type=InteractionEventType.LIKE,
                    context_type=ContextType.SEARCH,
                ),
            )
            await interactions.create(
                InteractionCreate(
                    user_id=user.id,
                    joke_id=disliked.id,
                    event_type=InteractionEventType.DISLIKE,
                    context_type=ContextType.SEARCH,
                ),
            )
            await interactions.create(
                InteractionCreate(
                    user_id=user.id,
                    joke_id=viewed.id,
                    event_type=InteractionEventType.VIEW,
                    context_type=ContextType.SEARCH,
                ),
            )

            search_service = _search_service(
                joke_ids=[liked.id, disliked.id, candidate.id, viewed.id, inactive.id],
                embeddings=[
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [0.95, 0.05],
                    [0.99, 0.01],
                    [1.0, 0.0],
                ],
            )
            service = RecommendationService(session, candidate_pool_size=10)

            hits = await service.recommend_hits(
                user_id=user.id,
                search_service=search_service,
                limit=3,
            )

            assert hits[0].joke_id == candidate.id
            assert liked.id not in {hit.joke_id for hit in hits}
            assert disliked.id not in {hit.joke_id for hit in hits}
            assert viewed.id not in {hit.joke_id for hit in hits}
            assert inactive.id not in {hit.joke_id for hit in hits}
    finally:
        await engine.dispose()


async def test_recommendation_service_reranks_personalized_candidates_with_ranker() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        async with session_maker() as session:
            user = User(telegram_user_id=123)
            liked = Joke(text="liked")
            baseline_first = Joke(text="baseline-first")
            baseline_second = Joke(text="baseline-second")
            session.add_all([user, liked, baseline_first, baseline_second])
            await session.flush()

            interactions = InteractionRepository(session)
            await interactions.create(
                InteractionCreate(
                    user_id=user.id,
                    joke_id=liked.id,
                    event_type=InteractionEventType.LIKE,
                    context_type=ContextType.SEARCH,
                ),
            )

            search_service = _search_service(
                joke_ids=[liked.id, baseline_first.id, baseline_second.id],
                embeddings=[
                    [1.0, 0.0],
                    [0.95, 0.05],
                    [0.8, 0.2],
                ],
            )
            service = RecommendationService(
                session,
                candidate_pool_size=10,
                ranker=ReverseCandidateScoreRanker(),
            )

            hits = await service.recommend_hits(
                user_id=user.id,
                search_service=search_service,
                limit=2,
            )

            assert [hit.joke_id for hit in hits] == [baseline_second.id, baseline_first.id]
            assert [hit.rank for hit in hits] == [1, 2]
    finally:
        await engine.dispose()


async def test_recommendation_service_uses_cold_start_for_user_without_feedback() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        async with session_maker() as session:
            user = User(telegram_user_id=123)
            first = Joke(text="first")
            inactive = Joke(text="inactive", is_active=False)
            second = Joke(text="second")
            session.add_all([user, first, inactive, second])
            await session.flush()

            service = RecommendationService(session)
            hits = await service.recommend_hits(
                user_id=user.id,
                search_service=_search_service(joke_ids=[first.id], embeddings=[[1.0, 0.0]]),
                limit=10,
            )

            assert [hit.joke_id for hit in hits] == [first.id, second.id]
            assert [hit.score for hit in hits] == [0.0, 0.0]
    finally:
        await engine.dispose()


async def test_first_page_separates_near_duplicates_and_preserves_pagination() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            user = User(telegram_user_id=321)
            jokes = [Joke(text=str(i)) for i in range(4)]
            session.add_all([user, *jokes])
            await session.flush()
            search = _search_service(
                joke_ids=[j.id for j in jokes],
                embeddings=[[1, 0], [1, 0], [0, 1], [0, 1]],
            )
            service = RecommendationService(session)
            first = await service.recommend(user.id, search_service=search, limit=2)
            second = await service.recommend(user.id, search_service=search, limit=2, offset=2)
            assert first == [jokes[0].id, jokes[2].id]
            assert sorted(first + second) == sorted(j.id for j in jokes)
    finally:
        await engine.dispose()


async def test_recommendation_service_personalized_mode_requires_feedback() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        async with session_maker() as session:
            user = User(telegram_user_id=123)
            joke = Joke(text="candidate")
            session.add_all([user, joke])
            await session.flush()

            settings_service = SettingsService(session)
            await settings_service.update_settings(
                user_id=user.id,
                fields={"recommendation_mode": RecommendationMode.PERSONALIZED},
            )

            service = RecommendationService(session)
            hits = await service.recommend_hits(
                user_id=user.id,
                search_service=_search_service(joke_ids=[joke.id], embeddings=[[1.0, 0.0]]),
                limit=10,
            )

            assert hits == []
    finally:
        await engine.dispose()


async def test_recommendation_service_random_mode_excludes_seen_and_inactive_jokes() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        async with session_maker() as session:
            user = User(telegram_user_id=123)
            first = Joke(text="first")
            seen = Joke(text="seen")
            inactive = Joke(text="inactive", is_active=False)
            second = Joke(text="second")
            session.add_all([user, first, seen, inactive, second])
            await session.flush()

            settings_service = SettingsService(session)
            await settings_service.update_settings(
                user_id=user.id,
                fields={"recommendation_mode": RecommendationMode.RANDOM},
            )
            interactions = InteractionRepository(session)
            await interactions.create(
                InteractionCreate(
                    user_id=user.id,
                    joke_id=seen.id,
                    event_type=InteractionEventType.VIEW,
                    context_type=ContextType.RECOMMENDATION,
                ),
            )

            service = RecommendationService(session)
            hits = await service.recommend_hits(
                user_id=user.id,
                search_service=_search_service(joke_ids=[first.id], embeddings=[[1.0, 0.0]]),
                limit=10,
            )

            assert {hit.joke_id for hit in hits} == {first.id, second.id}
            assert seen.id not in {hit.joke_id for hit in hits}
            assert inactive.id not in {hit.joke_id for hit in hits}
    finally:
        await engine.dispose()


async def test_recommendation_service_respects_disabled_view_repeat_policy() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        async with session_maker() as session:
            user = User(telegram_user_id=123)
            viewed = Joke(text="viewed")
            fresh = Joke(text="fresh")
            session.add_all([user, viewed, fresh])
            await session.flush()

            interactions = InteractionRepository(session)
            await interactions.create(
                InteractionCreate(
                    user_id=user.id,
                    joke_id=viewed.id,
                    event_type=InteractionEventType.VIEW,
                    context_type=ContextType.SEARCH,
                ),
            )
            settings_service = SettingsService(session)
            await settings_service.update_settings(
                user_id=user.id,
                fields={"view_repeat_days": 0},
            )

            service = RecommendationService(session)
            hits = await service.recommend_hits(
                user_id=user.id,
                search_service=_search_service(
                    joke_ids=[viewed.id, fresh.id],
                    embeddings=[[1.0, 0.0], [0.0, 1.0]],
                ),
                limit=2,
            )

            assert [hit.joke_id for hit in hits] == [viewed.id, fresh.id]
    finally:
        await engine.dispose()


async def test_recommendation_service_rejects_unknown_user() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        async with session_maker() as session:
            service = RecommendationService(session)

            with pytest.raises(RecommendationUserNotFoundError):
                await service.recommend_hits(
                    user_id=999,
                    search_service=_search_service(joke_ids=[1], embeddings=[[1.0, 0.0]]),
                )
    finally:
        await engine.dispose()


def _search_service(*, joke_ids: list[int], embeddings: list[list[float]]) -> SearchService:
    embedder: TextEmbedder = StaticEmbedder()
    index = NumpyVectorIndex(
        embeddings=as_float_matrix(embeddings),
        joke_ids=joke_ids,
    )
    return SearchService(embedder=embedder, index=index)


def test_pre_migration_blind_result_uses_saved_lists() -> None:
    trial = BlindTrial(
        user_id=1, baseline=list(range(10)), ranked=list(reversed(range(10))),
        version="legacy", presentation=list(range(10)), votes=[True] + [False] * 9,
        completed=True,
    )
    assert result(trial).count("LIKES@10: 1/10") == 2
    assert result(trial).count("1.000") == 1
