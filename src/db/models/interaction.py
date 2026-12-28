from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

from sqlalchemy import Enum, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from db.models.joke import Joke
    from db.models.user import User


class InteractionEventType(StrEnum):
    VIEW = "VIEW"
    LIKE = "LIKE"
    DISLIKE = "DISLIKE"


class ContextType(StrEnum):
    SEARCH = "SEARCH"
    SIMILAR = "SIMILAR"
    RECOMMENDATION = "RECOMMENDATION"
    LIKED_COLLECTION = "LIKED_COLLECTION"
    DISLIKED_COLLECTION = "DISLIKED_COLLECTION"


class Interaction(Base, TimestampMixin):
    __tablename__ = "interactions"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    joke_id: Mapped[int] = mapped_column(ForeignKey("jokes.id"), index=True)
    event_type: Mapped[InteractionEventType] = mapped_column(
        Enum(InteractionEventType, name="interaction_event_type"),
        nullable=False,
    )
    context_type: Mapped[ContextType] = mapped_column(
        Enum(ContextType, name="interaction_context_type"),
        nullable=False,
    )
    context_id: Mapped[str | None] = mapped_column(String(64), index=True)

    user: Mapped[User] = relationship(back_populates="interactions")
    joke: Mapped[Joke] = relationship(back_populates="interactions")

