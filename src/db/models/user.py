from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import BigInteger
from sqlalchemy.orm import Mapped, mapped_column, relationship

from db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from db.models.feed import FeedSession
    from db.models.interaction import Interaction
    from db.models.settings import UserSettings


class User(Base, TimestampMixin):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    telegram_user_id: Mapped[int] = mapped_column(
        BigInteger,
        unique=True,
        index=True,
        nullable=False,
    )

    feed_sessions: Mapped[list[FeedSession]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
    )
    interactions: Mapped[list[Interaction]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
    )
    settings: Mapped[UserSettings] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        uselist=False,
    )
