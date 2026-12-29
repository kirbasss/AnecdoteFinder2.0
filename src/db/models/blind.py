from sqlalchemy import JSON, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from db.base import Base, TimestampMixin


class BlindTrial(Base, TimestampMixin):
    __tablename__ = "blind_trials"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    version: Mapped[str]
    baseline: Mapped[list[int]] = mapped_column(JSON)
    ranked: Mapped[list[int]] = mapped_column(JSON)
    variants: Mapped[dict[str, list[int]] | None] = mapped_column(JSON)
    presentation: Mapped[list[int]] = mapped_column(JSON)
    votes: Mapped[list[bool]] = mapped_column(JSON, default=list)
    completed: Mapped[bool] = mapped_column(default=False)
