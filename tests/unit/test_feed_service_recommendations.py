from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from db.base import Base
from db.models import ContextType, FeedSessionType, InteractionEventType, Joke, User
from db.repositories.interactions import InteractionCreate, InteractionRepository
from ml.embeddings import TextEmbedder
from ml.retrieval import NumpyVectorIndex
from ml.vectors import FloatArray, as_float_matrix
from services.feed import FeedService
from services.search import SearchService


class StaticEmbedder:
    @property
    def model_name(self) -> str:
        return "static"

    def encode(self, texts: Sequence[str], *, batch_size: int = 32) -> FloatArray:
        del batch_size
        return as_float_matrix([[1.0, 0.0] for _ in texts])


async def test_feed_service_creates_recommendation_feed() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        async with session_maker() as session:
            user = User(telegram_user_id=123)
            liked = Joke(text="liked")
            candidate = Joke(text="candidate")
            session.add_all([user, liked, candidate])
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

            feed_service = FeedService(
                session=session,
                search_service=_search_service(
                    joke_ids=[liked.id, candidate.id],
                    embeddings=[[1.0, 0.0], [0.9, 0.1]],
                ),
            )
            page = await feed_service.create_recommendation_feed(
                telegram_user_id=user.telegram_user_id,
            )

            assert page is not None
            assert page.session_type == FeedSessionType.RECOMMENDATION
            assert page.title == "Рекомендации"
            assert page.joke_id == candidate.id
            assert await interactions.list_joke_ids_by_events(
                user_id=user.id,
                event_types=[InteractionEventType.VIEW],
            ) == [candidate.id]
    finally:
        await engine.dispose()


def _search_service(*, joke_ids: list[int], embeddings: list[list[float]]) -> SearchService:
    embedder: TextEmbedder = StaticEmbedder()
    index = NumpyVectorIndex(
        embeddings=as_float_matrix(embeddings),
        joke_ids=joke_ids,
    )
    return SearchService(embedder=embedder, index=index)
