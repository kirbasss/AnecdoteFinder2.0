from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from db.base import Base
from db.models import FeedSessionType, Interaction, InteractionEventType, Joke, User
from db.repositories.feeds import FeedItemCreate, FeedRepository
from services.feedback import FeedbackService


async def test_feedback_service_records_latest_feedback_for_feed_page() -> None:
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

            feed_repository = FeedRepository(session)
            feed_session = await feed_repository.create_session(
                user_id=user.id,
                session_type=FeedSessionType.SEARCH,
                query="work",
                items=[FeedItemCreate(joke_id=joke.id, position=1, score=0.9)],
            )

            feedback_service = FeedbackService(session)
            liked_page = await feedback_service.set_feedback_for_feed_item(
                telegram_user_id=user.telegram_user_id,
                feed_session_id=feed_session.id,
                item_index=0,
                feedback=InteractionEventType.LIKE,
            )
            disliked_page = await feedback_service.set_feedback_for_feed_item(
                telegram_user_id=user.telegram_user_id,
                feed_session_id=feed_session.id,
                item_index=0,
                feedback=InteractionEventType.DISLIKE,
            )

            interaction_count = await session.scalar(
                select(func.count()).select_from(Interaction),
            )

            assert liked_page.current_feedback == InteractionEventType.LIKE
            assert disliked_page.current_feedback == InteractionEventType.DISLIKE
            assert interaction_count == 2

            async def press(value: InteractionEventType) -> None:
                page = await feedback_service.set_feedback_for_feed_item(
                    telegram_user_id=user.telegram_user_id,
                    feed_session_id=feed_session.id,
                    item_index=0,
                    feedback=value,
                    clear=True,
                )
                assert page.current_feedback is None

            await press(InteractionEventType.DISLIKE)
            await feedback_service.set_feedback_for_feed_item(
                telegram_user_id=user.telegram_user_id,
                feed_session_id=feed_session.id,
                item_index=0,
                feedback=InteractionEventType.LIKE,
            )
            await press(InteractionEventType.LIKE)
            assert await session.scalar(select(func.count()).select_from(Interaction)) == 0
    finally:
        await engine.dispose()

