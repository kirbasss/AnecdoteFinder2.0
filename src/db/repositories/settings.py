from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, time

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from db.models import MailingFrequency, RecommendationMode, UserSettings

SettingsFieldValue = bool | int | time | MailingFrequency | RecommendationMode | None


class UserSettingsRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_user_id(self, user_id: int) -> UserSettings | None:
        result = await self._session.scalars(
            select(UserSettings).where(UserSettings.user_id == user_id),
        )
        return result.one_or_none()

    async def get_or_create_by_user_id(self, user_id: int) -> UserSettings:
        settings = await self.get_by_user_id(user_id)
        if settings is not None:
            return settings

        settings = UserSettings(user_id=user_id)
        self._session.add(settings)
        await self._session.flush()
        return settings

    async def update_fields(
        self,
        settings: UserSettings,
        fields: Mapping[str, SettingsFieldValue],
    ) -> UserSettings:
        for field_name, value in fields.items():
            setattr(settings, field_name, value)

        await self._session.flush()
        return settings

    async def list_mailing_candidates(self, limit: int = 100) -> list[UserSettings]:
        result = await self._session.scalars(
            select(UserSettings)
            .options(selectinload(UserSettings.user))
            .where(
                UserSettings.mailing_enabled.is_(True),
                UserSettings.notifications_enabled.is_(True),
            )
            .order_by(UserSettings.id)
            .limit(limit),
        )
        return list(result)

    async def mark_mailing_sent(
        self,
        settings: UserSettings,
        *,
        sent_at: datetime,
    ) -> UserSettings:
        settings.last_mailing_sent_at = sent_at
        await self._session.flush()
        return settings
