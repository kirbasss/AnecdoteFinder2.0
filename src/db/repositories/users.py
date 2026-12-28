from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from db.models import User, UserSettings


class UserRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get(self, user_id: int) -> User | None:
        return await self._session.get(User, user_id)

    async def get_by_telegram_id(self, telegram_user_id: int) -> User | None:
        result = await self._session.scalars(
            select(User).where(User.telegram_user_id == telegram_user_id),
        )
        return result.one_or_none()

    async def get_or_create_by_telegram_id(self, telegram_user_id: int) -> User:
        user = await self.get_by_telegram_id(telegram_user_id)
        if user is not None:
            return user

        user = User(telegram_user_id=telegram_user_id)
        user.settings = UserSettings()
        self._session.add(user)
        await self._session.flush()
        return user
