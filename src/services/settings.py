from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, time

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from db.models import BlindTrial, MailingFrequency, RecommendationMode, UserSettings
from db.repositories.feeds import FeedRepository
from db.repositories.interactions import InteractionRepository
from db.repositories.settings import SettingsFieldValue, UserSettingsRepository
from db.repositories.users import UserRepository

MAX_REPEAT_DAYS = 3650

SETTINGS_FIELDS = {
    "mailing_enabled",
    "mailing_frequency",
    "mailing_time",
    "recommendation_mode",
    "view_repeat_days",
    "dislike_repeat_days",
    "notifications_enabled",
}


class SettingsServiceError(ValueError):
    """Base error for settings operations."""


class SettingsUserNotFoundError(SettingsServiceError):
    """Raised when a settings request points to an unknown user."""


class InvalidSettingsUpdateError(SettingsServiceError):
    """Raised when settings patch contains an invalid field or value."""


@dataclass(frozen=True)
class UserSettingsData:
    user_id: int
    mailing_enabled: bool
    mailing_frequency: MailingFrequency
    mailing_time: time
    last_mailing_sent_at: datetime | None
    recommendation_mode: RecommendationMode
    view_repeat_days: int | None
    dislike_repeat_days: int | None
    notifications_enabled: bool


@dataclass(frozen=True)
class HistoryResetResult:
    user_id: int
    deleted_interactions_count: int
    deleted_feed_sessions_count: int


class SettingsService:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self._feeds = FeedRepository(session)
        self._interactions = InteractionRepository(session)
        self._settings = UserSettingsRepository(session)
        self._users = UserRepository(session)

    async def get_settings(self, user_id: int) -> UserSettingsData:
        await self._require_user(user_id)
        settings = await self._settings.get_or_create_by_user_id(user_id)
        return _settings_to_data(settings)

    async def get_settings_for_telegram_user(self, telegram_user_id: int) -> UserSettingsData:
        user = await self._users.get_or_create_by_telegram_id(telegram_user_id)
        settings = await self._settings.get_or_create_by_user_id(user.id)
        return _settings_to_data(settings)

    async def update_settings(
        self,
        *,
        user_id: int,
        fields: Mapping[str, SettingsFieldValue],
    ) -> UserSettingsData:
        await self._require_user(user_id)
        checked_fields = _validate_update_fields(fields)
        settings = await self._settings.get_or_create_by_user_id(user_id)
        updated_settings = await self._settings.update_fields(settings, checked_fields)
        return _settings_to_data(updated_settings)

    async def update_settings_for_telegram_user(
        self,
        *,
        telegram_user_id: int,
        fields: Mapping[str, SettingsFieldValue],
    ) -> UserSettingsData:
        user = await self._users.get_or_create_by_telegram_id(telegram_user_id)
        return await self.update_settings(user_id=user.id, fields=fields)

    async def reset_history(self, user_id: int) -> HistoryResetResult:
        await self._require_user(user_id)
        deleted_interactions_count = await self._interactions.delete_by_user_id(user_id)
        await self._session.execute(delete(BlindTrial).where(BlindTrial.user_id == user_id))
        deleted_feed_sessions_count = await self._feeds.delete_sessions_by_user_id(user_id)
        return HistoryResetResult(
            user_id=user_id,
            deleted_interactions_count=deleted_interactions_count,
            deleted_feed_sessions_count=deleted_feed_sessions_count,
        )

    async def reset_history_for_telegram_user(self, telegram_user_id: int) -> HistoryResetResult:
        user = await self._users.get_or_create_by_telegram_id(telegram_user_id)
        return await self.reset_history(user.id)

    async def _require_user(self, user_id: int) -> None:
        user = await self._users.get(user_id)
        if user is None:
            msg = f"User not found: {user_id}"
            raise SettingsUserNotFoundError(msg)


def _validate_update_fields(
    fields: Mapping[str, SettingsFieldValue],
) -> dict[str, SettingsFieldValue]:
    checked_fields: dict[str, SettingsFieldValue] = {}
    for field_name, value in fields.items():
        if field_name not in SETTINGS_FIELDS:
            msg = f"Unsupported settings field: {field_name}"
            raise InvalidSettingsUpdateError(msg)

        if field_name in {"view_repeat_days", "dislike_repeat_days"}:
            _validate_repeat_days(field_name=field_name, value=value)
        elif field_name == "mailing_frequency":
            _validate_mailing_frequency(value)
        elif field_name == "recommendation_mode":
            _validate_recommendation_mode(value)
        elif field_name == "mailing_time":
            _validate_mailing_time(value)
        elif field_name in {"mailing_enabled", "notifications_enabled"}:
            _validate_bool(field_name=field_name, value=value)

        checked_fields[field_name] = value
    return checked_fields


def _validate_repeat_days(*, field_name: str, value: SettingsFieldValue) -> None:
    if value is None:
        return
    if not isinstance(value, int) or isinstance(value, bool):
        msg = f"{field_name} must be an integer number of days, 0, or null"
        raise InvalidSettingsUpdateError(msg)
    if value < 0 or value > MAX_REPEAT_DAYS:
        msg = f"{field_name} must be between 0 and {MAX_REPEAT_DAYS}, or null"
        raise InvalidSettingsUpdateError(msg)


def _validate_mailing_frequency(value: SettingsFieldValue) -> None:
    if not isinstance(value, MailingFrequency):
        msg = "mailing_frequency must be a valid MailingFrequency value"
        raise InvalidSettingsUpdateError(msg)


def _validate_recommendation_mode(value: SettingsFieldValue) -> None:
    if not isinstance(value, RecommendationMode):
        msg = "recommendation_mode must be a valid RecommendationMode value"
        raise InvalidSettingsUpdateError(msg)


def _validate_mailing_time(value: SettingsFieldValue) -> None:
    if not isinstance(value, time):
        msg = "mailing_time must be a time value"
        raise InvalidSettingsUpdateError(msg)


def _validate_bool(*, field_name: str, value: SettingsFieldValue) -> None:
    if not isinstance(value, bool):
        msg = f"{field_name} must be a boolean"
        raise InvalidSettingsUpdateError(msg)


def _settings_to_data(settings: UserSettings) -> UserSettingsData:
    return UserSettingsData(
        user_id=settings.user_id,
        mailing_enabled=settings.mailing_enabled,
        mailing_frequency=settings.mailing_frequency,
        mailing_time=settings.mailing_time,
        last_mailing_sent_at=settings.last_mailing_sent_at,
        recommendation_mode=settings.recommendation_mode,
        view_repeat_days=settings.view_repeat_days,
        dislike_repeat_days=settings.dislike_repeat_days,
        notifications_enabled=settings.notifications_enabled,
    )
