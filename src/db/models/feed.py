from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

from sqlalchemy import Enum, Float, ForeignKey, Integer, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from db.base import Base, TimestampMixin
from db.models.interaction import InteractionEventType

if TYPE_CHECKING:
    from db.models.joke import Joke
    from db.models.user import User


class FeedSessionType(StrEnum):
    SEARCH = "SEARCH"
    SIMILAR = "SIMILAR"
    RECOMMENDATION = "RECOMMENDATION"
    LIKED = "LIKED"
    DISLIKED = "DISLIKED"
    COLLECTION_SEARCH = "COLLECTION_SEARCH"


class FeedSession(Base, TimestampMixin):
    __tablename__ = "feed_sessions"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    type: Mapped[FeedSessionType] = mapped_column(
        Enum(FeedSessionType, name="feed_session_type"),
        nullable=False,
    )
    query: Mapped[str | None] = mapped_column(Text)
    source_joke_id: Mapped[int | None] = mapped_column(ForeignKey("jokes.id"), index=True)
    collection_feedback: Mapped[InteractionEventType | None] = mapped_column(
        Enum(InteractionEventType, name="interaction_event_type"),
    )

    user: Mapped[User] = relationship(back_populates="feed_sessions")
    source_joke: Mapped[Joke | None] = relationship(foreign_keys=[source_joke_id])
    items: Mapped[list[FeedItem]] = relationship(
        back_populates="feed_session",
        cascade="all, delete-orphan",
        order_by="FeedItem.position",
    )


class FeedItem(Base):
    __tablename__ = "feed_items"
    __table_args__ = (UniqueConstraint("feed_session_id", "position"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    feed_session_id: Mapped[int] = mapped_column(
        ForeignKey("feed_sessions.id", ondelete="CASCADE"),
        index=True,
    )
    joke_id: Mapped[int] = mapped_column(ForeignKey("jokes.id"), index=True)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    score: Mapped[float | None] = mapped_column(Float)

    feed_session: Mapped[FeedSession] = relationship(back_populates="items")
    joke: Mapped[Joke] = relationship(back_populates="feed_items")
