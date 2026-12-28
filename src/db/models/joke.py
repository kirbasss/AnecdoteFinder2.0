from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import Boolean, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from db.models.feed import FeedItem
    from db.models.interaction import Interaction


class Joke(Base, TimestampMixin):
    __tablename__ = "jokes"

    id: Mapped[int] = mapped_column(primary_key=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str | None] = mapped_column(String(255))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")

    interactions: Mapped[list[Interaction]] = relationship(back_populates="joke")
    feed_items: Mapped[list[FeedItem]] = relationship(back_populates="joke")

