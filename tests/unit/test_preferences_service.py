from __future__ import annotations

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from db.base import Base
from db.models import ContextType, InteractionEventType, Joke, User
from db.repositories.interactions import InteractionCreate, InteractionRepository
from services.preferences import PreferencesService


async def test_preferences_service_uses_latest_feedback_per_joke() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        async with session_maker() as session:
            user = User(telegram_user_id=123)
            first_joke = Joke(text="A joke about work")
            second_joke = Joke(text="A joke about coffee")
            session.add_all([user, first_joke, second_joke])
            await session.flush()

            interactions = InteractionRepository(session)
            await interactions.create(
                InteractionCreate(
                    user_id=user.id,
                    joke_id=first_joke.id,
                    event_type=InteractionEventType.LIKE,
                    context_type=ContextType.SEARCH,
                ),
            )
            await interactions.create(
                InteractionCreate(
                    user_id=user.id,
                    joke_id=first_joke.id,
                    event_type=InteractionEventType.DISLIKE,
                    context_type=ContextType.SEARCH,
                ),
            )
            await interactions.create(
                InteractionCreate(
                    user_id=user.id,
                    joke_id=second_joke.id,
                    event_type=InteractionEventType.LIKE,
                    context_type=ContextType.SEARCH,
                ),
            )

            preferences = PreferencesService(session)

            assert await preferences.list_liked(user.id) == [second_joke.id]
            assert await preferences.list_disliked(user.id) == [first_joke.id]
    finally:
        await engine.dispose()
