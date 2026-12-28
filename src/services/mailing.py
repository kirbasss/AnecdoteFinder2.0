from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from typing import TYPE_CHECKING, Protocol

from sqlalchemy.ext.asyncio import AsyncSession

from db.models import MailingFrequency, UserSettings
from db.repositories.settings import UserSettingsRepository
from ml.retrieval import VectorIndexError
from services.feed import FeedPage, FeedService, SearchServiceUnavailableError
from services.search import SearchService

if TYPE_CHECKING:
    from ml.recommendation.ranker import RecommendationRanker

DEFAULT_MAILING_BATCH_SIZE = 100


class MailingServiceError(RuntimeError):
    """Base error for automatic mailing operations."""


@dataclass(frozen=True)
class MailingRunResult:
    checked_count: int
    due_count: int
    sent_count: int
    skipped_count: int


class MailingSender(Protocol):
    async def send_recommendation(self, telegram_user_id: int, page: FeedPage) -> None:
        ...


class MailingService:
    def __init__(
        self,
        *,
        session: AsyncSession,
        search_service: SearchService,
        sender: MailingSender,
        recommendation_ranker: RecommendationRanker | None = None,
        batch_size: int = DEFAULT_MAILING_BATCH_SIZE,
    ) -> None:
        self._session = session
        self._search_service = search_service
        self._sender = sender
        self._recommendation_ranker = recommendation_ranker
        self._settings = UserSettingsRepository(session)
        self._batch_size = batch_size

    async def send_due_recommendations(
        self,
        *,
        now: datetime | None = None,
    ) -> MailingRunResult:
        checked_at = _aware_utc(now or datetime.now(UTC))
        candidates = await self._settings.list_mailing_candidates(limit=self._batch_size)

        due_count = 0
        sent_count = 0
        skipped_count = 0

        for settings in candidates:
            if not is_mailing_due(settings, now=checked_at):
                skipped_count += 1
                continue

            due_count += 1
            try:
                page = await FeedService(
                    session=self._session,
                    search_service=self._search_service,
                    recommendation_ranker=self._recommendation_ranker,
                ).create_recommendation_feed(
                    telegram_user_id=settings.user.telegram_user_id,
                )
            except (SearchServiceUnavailableError, ValueError, VectorIndexError):
                skipped_count += 1
                continue

            if page is None:
                skipped_count += 1
                continue

            await self._sender.send_recommendation(settings.user.telegram_user_id, page)
            await self._settings.mark_mailing_sent(settings, sent_at=checked_at)
            sent_count += 1

        return MailingRunResult(
            checked_count=len(candidates),
            due_count=due_count,
            sent_count=sent_count,
            skipped_count=skipped_count,
        )


def is_mailing_due(settings: UserSettings, *, now: datetime) -> bool:
    if not settings.mailing_enabled or not settings.notifications_enabled:
        return False

    checked_at = _aware_utc(now)
    last_sent_at = (
        _aware_utc(settings.last_mailing_sent_at)
        if settings.last_mailing_sent_at is not None
        else None
    )

    if settings.mailing_frequency == MailingFrequency.WEEKLY:
        return _is_weekly_due(settings.mailing_time, last_sent_at=last_sent_at, now=checked_at)

    slot = _latest_daily_slot(
        mailing_time=settings.mailing_time,
        frequency=settings.mailing_frequency,
        now=checked_at,
    )
    if slot is None:
        return False
    return last_sent_at is None or last_sent_at < slot


def _is_weekly_due(
    mailing_time: time,
    *,
    last_sent_at: datetime | None,
    now: datetime,
) -> bool:
    if now.time() < mailing_time:
        return False
    if last_sent_at is None:
        return True
    return now - last_sent_at >= timedelta(days=7)


def _latest_daily_slot(
    *,
    mailing_time: time,
    frequency: MailingFrequency,
    now: datetime,
) -> datetime | None:
    slots = [_combine(now, mailing_time)]
    if frequency == MailingFrequency.TWICE_DAILY:
        second_slot = slots[0] + timedelta(hours=12)
        if second_slot.date() == now.date():
            slots.append(second_slot)

        previous_day_second_slot = _combine(now - timedelta(days=1), mailing_time) + timedelta(
            hours=12,
        )
        if previous_day_second_slot.date() == now.date():
            slots.append(previous_day_second_slot)

    due_slots = [slot for slot in slots if slot <= now]
    if not due_slots:
        return None
    return max(due_slots)


def _combine(now: datetime, value: time) -> datetime:
    return datetime.combine(now.date(), value, tzinfo=UTC)


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
