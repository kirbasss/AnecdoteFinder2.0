from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from db.models import InteractionEventType, Joke
from db.repositories.interactions import InteractionRepository
from db.repositories.jokes import JokeRepository
from db.repositories.users import UserRepository
from ml.retrieval import SearchHit
from services.search import SearchService


class PreferencesServiceError(ValueError):
    """Base error for preference collection operations."""


class PreferenceUserNotFoundError(PreferencesServiceError):
    """Raised when a user does not exist."""


class InvalidCollectionFeedbackError(PreferencesServiceError):
    """Raised when a collection feedback value is not LIKE or DISLIKE."""


@dataclass(frozen=True)
class PreferenceCollectionResult:
    user_id: int
    feedback: InteractionEventType
    total_count: int
    jokes: list[Joke]


class PreferencesService:
    def __init__(self, session: AsyncSession) -> None:
        self._interactions = InteractionRepository(session)
        self._jokes = JokeRepository(session)
        self._users = UserRepository(session)

    async def get_collection(
        self,
        *,
        user_id: int,
        feedback: InteractionEventType,
        limit: int = 100,
        offset: int = 0,
    ) -> PreferenceCollectionResult:
        await self._require_user(user_id)
        joke_ids = await self.list_joke_ids(user_id=user_id, feedback=feedback)
        selected_ids = joke_ids[offset : offset + limit] if limit > 0 else []
        jokes = await self._jokes.get_many_by_ids(selected_ids)
        return PreferenceCollectionResult(
            user_id=user_id,
            feedback=feedback,
            total_count=len(joke_ids),
            jokes=jokes,
        )

    async def list_joke_ids(
        self,
        *,
        user_id: int,
        feedback: InteractionEventType,
    ) -> list[int]:
        _ensure_collection_feedback(feedback)
        await self._require_user(user_id)
        return await self._interactions.list_joke_ids_by_latest_feedback(
            user_id=user_id,
            feedback=feedback,
        )

    async def list_liked(self, user_id: int) -> list[int]:
        return await self.list_joke_ids(user_id=user_id, feedback=InteractionEventType.LIKE)

    async def list_disliked(self, user_id: int) -> list[int]:
        return await self.list_joke_ids(user_id=user_id, feedback=InteractionEventType.DISLIKE)

    async def search_collection_hits(
        self,
        *,
        user_id: int,
        feedback: InteractionEventType,
        query: str,
        search_service: SearchService,
        limit: int = 10,
        offset: int = 0,
    ) -> list[SearchHit]:
        joke_ids = await self.list_joke_ids(user_id=user_id, feedback=feedback)
        if not joke_ids:
            return []
        return await search_service.search_within_hits(
            query,
            joke_ids=joke_ids,
            limit=limit,
            offset=offset,
        )

    async def _require_user(self, user_id: int) -> None:
        user = await self._users.get(user_id)
        if user is None:
            msg = f"User not found: {user_id}"
            raise PreferenceUserNotFoundError(msg)


def _ensure_collection_feedback(feedback: InteractionEventType) -> None:
    if feedback not in {InteractionEventType.LIKE, InteractionEventType.DISLIKE}:
        msg = f"Unsupported preference collection feedback: {feedback}"
        raise InvalidCollectionFeedbackError(msg)
