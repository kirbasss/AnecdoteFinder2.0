from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from db.models import FeedItem, FeedSession, FeedSessionType, InteractionEventType


@dataclass(frozen=True)
class FeedItemCreate:
    joke_id: int
    position: int
    score: float | None = None


class FeedRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_session(
        self,
        *,
        user_id: int,
        session_type: FeedSessionType,
        items: Sequence[FeedItemCreate],
        query: str | None = None,
        source_joke_id: int | None = None,
        collection_feedback: InteractionEventType | None = None,
    ) -> FeedSession:
        feed_session = FeedSession(
            user_id=user_id,
            type=session_type,
            query=query,
            source_joke_id=source_joke_id,
            collection_feedback=collection_feedback,
        )
        feed_session.items = [
            FeedItem(
                joke_id=item.joke_id,
                position=item.position,
                score=item.score,
            )
            for item in items
        ]
        self._session.add(feed_session)
        await self._session.flush()
        return feed_session

    async def get_session(self, feed_session_id: int) -> FeedSession | None:
        return await self._session.get(FeedSession, feed_session_id)

    async def last_recommendation_ids(self, user_id: int, *, limit: int) -> list[int]:
        last_session = (
            select(FeedSession.id)
            .where(
                FeedSession.user_id == user_id,
                FeedSession.type == FeedSessionType.RECOMMENDATION,
            )
            .order_by(FeedSession.id.desc())
            .limit(1)
            .scalar_subquery()
        )
        rows = await self._session.scalars(
            select(FeedItem.joke_id)
            .where(FeedItem.feed_session_id == last_session)
            .order_by(FeedItem.position.desc())
            .limit(limit),
        )
        return list(rows)

    async def get_items(self, feed_session_id: int) -> list[FeedItem]:
        result = await self._session.scalars(
            select(FeedItem)
            .options(selectinload(FeedItem.joke))
            .where(FeedItem.feed_session_id == feed_session_id)
            .order_by(FeedItem.position),
        )
        return list(result)

    async def delete_sessions_by_user_id(self, user_id: int) -> int:
        session_ids = list(
            await self._session.scalars(
                select(FeedSession.id).where(FeedSession.user_id == user_id),
            ),
        )
        if not session_ids:
            return 0

        await self._session.execute(
            delete(FeedItem).where(FeedItem.feed_session_id.in_(session_ids)),
        )
        await self._session.execute(delete(FeedSession).where(FeedSession.id.in_(session_ids)))
        await self._session.flush()
        return len(session_ids)
