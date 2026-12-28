from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from db.models import ContextType, Interaction, InteractionEventType


@dataclass(frozen=True)
class InteractionCreate:
    user_id: int
    joke_id: int
    event_type: InteractionEventType
    context_type: ContextType
    context_id: str | None = None


class InteractionRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, interaction: InteractionCreate) -> Interaction:
        db_interaction = Interaction(
            user_id=interaction.user_id,
            joke_id=interaction.joke_id,
            event_type=interaction.event_type,
            context_type=interaction.context_type,
            context_id=interaction.context_id,
        )
        self._session.add(db_interaction)
        await self._session.flush()
        return db_interaction

    async def clear_feedback(self, *, user_id: int, joke_id: int) -> None:
        # Removing only the last vote would restore an earlier, opposite vote.
        await self._session.execute(
            delete(Interaction).where(
                Interaction.user_id == user_id,
                Interaction.joke_id == joke_id,
                Interaction.event_type.in_(
                    [InteractionEventType.LIKE, InteractionEventType.DISLIKE],
                ),
            ),
        )

    async def get_latest_feedback(
        self,
        *,
        user_id: int,
        joke_id: int,
    ) -> InteractionEventType | None:
        result = await self._session.scalar(
            select(Interaction.event_type)
            .where(
                Interaction.user_id == user_id,
                Interaction.joke_id == joke_id,
                Interaction.event_type.in_(
                    [InteractionEventType.LIKE, InteractionEventType.DISLIKE],
                ),
            )
            .order_by(Interaction.created_at.desc(), Interaction.id.desc())
            .limit(1),
        )
        return result

    async def list_joke_ids_by_events(
        self,
        *,
        user_id: int,
        event_types: list[InteractionEventType] | None = None,
        created_after: datetime | None = None,
    ) -> list[int]:
        statement = select(Interaction.joke_id).where(Interaction.user_id == user_id)
        if event_types is not None:
            statement = statement.where(Interaction.event_type.in_(event_types))
        if created_after is not None:
            statement = statement.where(Interaction.created_at >= created_after)

        result = await self._session.scalars(
            statement.order_by(Interaction.created_at.desc(), Interaction.id.desc()),
        )

        joke_ids: list[int] = []
        seen_joke_ids: set[int] = set()
        for joke_id in result:
            if joke_id in seen_joke_ids:
                continue
            seen_joke_ids.add(joke_id)
            joke_ids.append(joke_id)
        return joke_ids

    async def list_joke_ids_by_latest_feedback(
        self,
        *,
        user_id: int,
        feedback: InteractionEventType,
        created_after: datetime | None = None,
    ) -> list[int]:
        statement = select(Interaction.joke_id, Interaction.event_type).where(
            Interaction.user_id == user_id,
            Interaction.event_type.in_(
                [InteractionEventType.LIKE, InteractionEventType.DISLIKE],
            ),
        )
        if created_after is not None:
            statement = statement.where(Interaction.created_at >= created_after)

        result = await self._session.execute(
            statement.order_by(Interaction.created_at.desc(), Interaction.id.desc()),
        )

        joke_ids: list[int] = []
        seen_joke_ids: set[int] = set()
        for joke_id, event_type in result:
            if joke_id in seen_joke_ids:
                continue
            seen_joke_ids.add(joke_id)
            if event_type == feedback:
                joke_ids.append(joke_id)

        return joke_ids

    async def delete_by_user_id(self, user_id: int) -> int:
        interaction_ids = list(
            await self._session.scalars(
                select(Interaction.id).where(Interaction.user_id == user_id),
            ),
        )
        if not interaction_ids:
            return 0

        await self._session.execute(
            delete(Interaction).where(Interaction.id.in_(interaction_ids)),
        )
        await self._session.flush()
        return len(interaction_ids)
