from __future__ import annotations

from datetime import datetime, time
from enum import StrEnum
from typing import TYPE_CHECKING

from sqlalchemy import Boolean, DateTime, Enum, ForeignKey, Integer, Time
from sqlalchemy.orm import Mapped, mapped_column, relationship

from db.base import Base

if TYPE_CHECKING:
    from db.models.user import User


class MailingFrequency(StrEnum):
    DAILY = "DAILY"
    TWICE_DAILY = "TWICE_DAILY"
    WEEKLY = "WEEKLY"


class RecommendationMode(StrEnum):
    MIXED = "MIXED"
    PERSONALIZED = "PERSONALIZED"
    RANDOM = "RANDOM"


class UserSettings(Base):
    __tablename__ = "user_settings"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        unique=True,
        index=True,
    )
    mailing_enabled: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    mailing_frequency: Mapped[MailingFrequency] = mapped_column(
        Enum(MailingFrequency, name="mailing_frequency"),
        default=MailingFrequency.DAILY,
        nullable=False,
    )
    mailing_time: Mapped[time] = mapped_column(Time(timezone=False), default=time(18, 0))
    last_mailing_sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    recommendation_mode: Mapped[RecommendationMode] = mapped_column(
        Enum(RecommendationMode, name="recommendation_mode"),
        default=RecommendationMode.MIXED,
        server_default=RecommendationMode.MIXED.value,
        nullable=False,
    )
    view_repeat_days: Mapped[int | None] = mapped_column(Integer, default=90)
    dislike_repeat_days: Mapped[int | None] = mapped_column(Integer)
    notifications_enabled: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        server_default="true",
    )

    user: Mapped[User] = relationship(back_populates="settings")
