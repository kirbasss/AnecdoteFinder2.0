from __future__ import annotations

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from db.base import Base
from db.models import ContextType, FeedSessionType, InteractionEventType, Joke, User
from db.repositories.interactions import InteractionCreate, InteractionRepository
from services.feed import FeedService


async def test_feed_service_creates_liked_collection_feed() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        async with session_maker() as session:
            user = User(telegram_user_id=123)
            joke = Joke(text="A joke about work")
            session.add_all([user, joke])
            await session.flush()

            interactions = InteractionRepository(session)
            await interactions.create(
                InteractionCreate(
                    user_id=user.id,
                    joke_id=joke.id,
                    event_type=InteractionEventType.LIKE,
                    context_type=ContextType.SEARCH,
                ),
            )

            feed_service = FeedService(session=session)
            page = await feed_service.create_preference_feed(
                telegram_user_id=user.telegram_user_id,
                feedback=InteractionEventType.LIKE,
            )

            assert page is not None
            assert page.session_type == FeedSessionType.LIKED
            assert page.joke_id == joke.id
            assert page.total_count == 1
            assert page.current_feedback == InteractionEventType.LIKE
    finally:
        await engine.dispose()
