from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from db.base import Base
from db.models import (
    ContextType,
    FeedItem,
    FeedSession,
    FeedSessionType,
    Interaction,
    InteractionEventType,
    Joke,
    RecommendationMode,
    User,
)
from db.repositories.feeds import FeedItemCreate, FeedRepository
from db.repositories.interactions import InteractionCreate, InteractionRepository
from services.settings import SettingsService


async def test_settings_service_creates_defaults_and_updates_fields() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        async with session_maker() as session:
            user = User(telegram_user_id=123)
            session.add(user)
            await session.flush()

            service = SettingsService(session)
            settings = await service.get_settings(user.id)

            assert settings.view_repeat_days == 90
            assert settings.dislike_repeat_days is None
            assert settings.last_mailing_sent_at is None
            assert settings.recommendation_mode == RecommendationMode.MIXED
            assert settings.notifications_enabled is True

            updated = await service.update_settings(
                user_id=user.id,
                fields={
                    "recommendation_mode": RecommendationMode.RANDOM,
                    "view_repeat_days": 7,
                    "dislike_repeat_days": 30,
                    "notifications_enabled": False,
                },
            )

            assert updated.recommendation_mode == RecommendationMode.RANDOM
            assert updated.view_repeat_days == 7
            assert updated.dislike_repeat_days == 30
            assert updated.notifications_enabled is False
    finally:
        await engine.dispose()


async def test_settings_service_resets_history_without_removing_settings() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        async with session_maker() as session:
            user = User(telegram_user_id=123)
            joke = Joke(text="history joke")
            session.add_all([user, joke])
            await session.flush()

            settings_service = SettingsService(session)
            await settings_service.update_settings(
                user_id=user.id,
                fields={"notifications_enabled": False},
            )

            interactions = InteractionRepository(session)
            await interactions.create(
                InteractionCreate(
                    user_id=user.id,
                    joke_id=joke.id,
                    event_type=InteractionEventType.VIEW,
                    context_type=ContextType.SEARCH,
                ),
            )
            feeds = FeedRepository(session)
            await feeds.create_session(
                user_id=user.id,
                session_type=FeedSessionType.SEARCH,
                items=[FeedItemCreate(joke_id=joke.id, position=1)],
            )

            result = await settings_service.reset_history(user.id)
            settings = await settings_service.get_settings(user.id)

            assert result.deleted_interactions_count == 1
            assert result.deleted_feed_sessions_count == 1
            assert settings.notifications_enabled is False
            assert await _count(session, Interaction) == 0
            assert await _count(session, FeedSession) == 0
            assert await _count(session, FeedItem) == 0
    finally:
        await engine.dispose()


async def _count(session: AsyncSession, model: type[object]) -> int:
    value = await session.scalar(select(func.count()).select_from(model))
    return int(value or 0)
