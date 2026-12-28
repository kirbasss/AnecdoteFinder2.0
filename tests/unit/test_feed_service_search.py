from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from db.base import Base
from db.models import FeedSessionType, Joke, User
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


async def test_feed_service_filters_inactive_search_hits() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        async with session_maker() as session:
            user = User(telegram_user_id=123)
            inactive = Joke(text="inactive top hit", is_active=False)
            active = Joke(text="active second hit")
            session.add_all([user, inactive, active])
            await session.flush()

            feed_service = FeedService(
                session=session,
                search_service=_search_service(
                    joke_ids=[inactive.id, active.id],
                    embeddings=[[1.0, 0.0], [0.9, 0.1]],
                ),
                page_size=1,
            )

            page = await feed_service.create_search_feed(
                telegram_user_id=user.telegram_user_id,
                query="work joke",
            )

            assert page is not None
            assert page.session_type == FeedSessionType.SEARCH
            assert page.joke_id == active.id
            assert page.absolute_position == 2
    finally:
        await engine.dispose()


def _search_service(*, joke_ids: list[int], embeddings: list[list[float]]) -> SearchService:
    embedder: TextEmbedder = StaticEmbedder()
    index = NumpyVectorIndex(
        embeddings=as_float_matrix(embeddings),
        joke_ids=joke_ids,
    )
    return SearchService(embedder=embedder, index=index)
