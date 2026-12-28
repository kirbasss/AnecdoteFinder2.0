from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, time, timedelta

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from db.base import Base
from db.models import ContextType, InteractionEventType, Joke, MailingFrequency, User, UserSettings
from db.repositories.interactions import InteractionCreate, InteractionRepository
from ml.embeddings import TextEmbedder
from ml.retrieval import NumpyVectorIndex
from ml.vectors import FloatArray, as_float_matrix
from services.feed import FeedPage
from services.mailing import MailingService, is_mailing_due
from services.search import SearchService


class StaticEmbedder:
    @property
    def model_name(self) -> str:
        return "static"

    def encode(self, texts: Sequence[str], *, batch_size: int = 32) -> FloatArray:
        del batch_size
        return as_float_matrix([[1.0, 0.0] for _ in texts])


class FakeMailingSender:
    def __init__(self) -> None:
        self.sent: list[tuple[int, FeedPage]] = []

    async def send_recommendation(self, telegram_user_id: int, page: FeedPage) -> None:
        self.sent.append((telegram_user_id, page))


def test_mailing_due_for_daily_schedule() -> None:
    now = datetime(2026, 9, 3, 18, 30, tzinfo=UTC)
    settings = _settings(last_mailing_sent_at=None)

    assert is_mailing_due(settings, now=now)

    settings.last_mailing_sent_at = datetime(2026, 9, 3, 18, 5, tzinfo=UTC)

    assert not is_mailing_due(settings, now=now)


def test_mailing_due_for_twice_daily_schedule() -> None:
    now = datetime(2026, 9, 4, 6, 5, tzinfo=UTC)
    settings = _settings(
        mailing_frequency=MailingFrequency.TWICE_DAILY,
        mailing_time=time(18, 0),
        last_mailing_sent_at=datetime(2026, 9, 3, 18, 5, tzinfo=UTC),
    )

    assert is_mailing_due(settings, now=now)


def test_mailing_due_for_weekly_schedule() -> None:
    now = datetime(2026, 9, 10, 18, 30, tzinfo=UTC)
    settings = _settings(
        mailing_frequency=MailingFrequency.WEEKLY,
        last_mailing_sent_at=now - timedelta(days=6),
    )

    assert not is_mailing_due(settings, now=now)

    settings.last_mailing_sent_at = now - timedelta(days=7, minutes=1)

    assert is_mailing_due(settings, now=now)


async def test_mailing_service_sends_due_recommendation_and_marks_timestamp() -> None:
    now = datetime(2026, 9, 3, 18, 30, tzinfo=UTC)
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        async with session_maker() as session:
            user = User(telegram_user_id=123)
            liked = Joke(text="liked")
            candidate = Joke(text="candidate")
            user.settings = _settings(user_id=1)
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

            sender = FakeMailingSender()
            service = MailingService(
                session=session,
                search_service=_search_service(
                    joke_ids=[liked.id, candidate.id],
                    embeddings=[[1.0, 0.0], [0.9, 0.1]],
                ),
                sender=sender,
            )

            result = await service.send_due_recommendations(now=now)

            assert result.checked_count == 1
            assert result.due_count == 1
            assert result.sent_count == 1
            assert sender.sent[0][0] == user.telegram_user_id
            assert sender.sent[0][1].joke_id == candidate.id
            assert user.settings.last_mailing_sent_at == now
    finally:
        await engine.dispose()


def _settings(
    *,
    user_id: int = 1,
    mailing_enabled: bool = True,
    notifications_enabled: bool = True,
    mailing_frequency: MailingFrequency = MailingFrequency.DAILY,
    mailing_time: time = time(18, 0),
    last_mailing_sent_at: datetime | None = None,
) -> UserSettings:
    return UserSettings(
        user_id=user_id,
        mailing_enabled=mailing_enabled,
        notifications_enabled=notifications_enabled,
        mailing_frequency=mailing_frequency,
        mailing_time=mailing_time,
        last_mailing_sent_at=last_mailing_sent_at,
    )


def _search_service(*, joke_ids: list[int], embeddings: list[list[float]]) -> SearchService:
    embedder: TextEmbedder = StaticEmbedder()
    index = NumpyVectorIndex(
        embeddings=as_float_matrix(embeddings),
        joke_ids=joke_ids,
    )
    return SearchService(embedder=embedder, index=index)
