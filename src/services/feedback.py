from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from db.models import ContextType, FeedSessionType, InteractionEventType
from db.repositories.feeds import FeedRepository
from db.repositories.interactions import InteractionCreate, InteractionRepository
from db.repositories.jokes import JokeRepository
from db.repositories.users import UserRepository
from services.feed import FeedNotFoundError, FeedPage, FeedService


class FeedbackServiceError(ValueError):
    """Base error for feedback operations."""


class InvalidFeedbackError(FeedbackServiceError):
    """Raised when an unsupported feedback value is provided."""


class UserNotFoundError(FeedbackServiceError):
    """Raised when an API request points to an unknown user."""


class JokeNotFoundError(FeedbackServiceError):
    """Raised when feedback points to an unknown joke."""


class FeedbackAccessDeniedError(FeedbackServiceError):
    """Raised when a user tries to mutate somebody else's feed session."""


@dataclass(frozen=True)
class FeedbackResult:
    user_id: int
    joke_id: int
    feedback: InteractionEventType


class FeedbackService:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self._feeds = FeedRepository(session)
        self._interactions = InteractionRepository(session)
        self._jokes = JokeRepository(session)
        self._users = UserRepository(session)

    async def set_feedback(
        self,
        *,
        user_id: int,
        joke_id: int,
        feedback: str | InteractionEventType,
        context_type: ContextType = ContextType.SEARCH,
        context_id: str | None = None,
    ) -> FeedbackResult:
        event_type = _parse_feedback(feedback)

        user = await self._users.get(user_id)
        if user is None:
            msg = f"User not found: {user_id}"
            raise UserNotFoundError(msg)

        joke = await self._jokes.get(joke_id)
        if joke is None:
            msg = f"Joke not found: {joke_id}"
            raise JokeNotFoundError(msg)

        await self._interactions.create(
            InteractionCreate(
                user_id=user.id,
                joke_id=joke.id,
                event_type=event_type,
                context_type=context_type,
                context_id=context_id,
            ),
        )

        return FeedbackResult(user_id=user.id, joke_id=joke.id, feedback=event_type)

    async def set_feedback_for_feed_item(
        self,
        *,
        telegram_user_id: int,
        feed_session_id: int,
        item_index: int,
        feedback: str | InteractionEventType,
        clear: bool = False,
    ) -> FeedPage:
        event_type = _parse_feedback(feedback)
        user = await self._users.get_or_create_by_telegram_id(telegram_user_id)
        feed_session = await self._feeds.get_session(feed_session_id)
        if feed_session is None:
            msg = f"Feed session not found: {feed_session_id}"
            raise FeedNotFoundError(msg)
        if feed_session.user_id != user.id:
            msg = "This feed session belongs to another user"
            raise FeedbackAccessDeniedError(msg)

        items = await self._feeds.get_items(feed_session_id)
        if not items:
            msg = f"Feed session is empty: {feed_session_id}"
            raise FeedNotFoundError(msg)

        bounded_index = min(max(item_index, 0), len(items) - 1)
        item = items[bounded_index]
        if clear:
            previous = await self._interactions.get_latest_feedback(
                user_id=user.id, joke_id=item.joke_id,
            )
            if previous != event_type:
                raise InvalidFeedbackError("Оценка уже изменилась. Открой анекдот заново.")
            await self._interactions.clear_feedback(user_id=user.id, joke_id=item.joke_id)
        else:
            await self._interactions.create(
                InteractionCreate(
                    user_id=user.id,
                    joke_id=item.joke_id,
                    event_type=event_type,
                    context_type=_context_type_for_feed(feed_session.type),
                    context_id=str(feed_session.id),
                ),
            )

        return await FeedService(session=self._session).get_page(
            feed_session_id=feed_session_id,
            item_index=bounded_index,
            record_view=False,
        )


def _parse_feedback(feedback: str | InteractionEventType) -> InteractionEventType:
    if isinstance(feedback, InteractionEventType):
        event_type = feedback
    else:
        try:
            event_type = InteractionEventType(feedback)
        except ValueError as exc:
            msg = f"Unsupported feedback value: {feedback}"
            raise InvalidFeedbackError(msg) from exc

    if event_type not in {InteractionEventType.LIKE, InteractionEventType.DISLIKE}:
        msg = f"Unsupported feedback value: {event_type}"
        raise InvalidFeedbackError(msg)
    return event_type


def _context_type_for_feed(feed_session_type: FeedSessionType) -> ContextType:
    if feed_session_type == FeedSessionType.SIMILAR:
        return ContextType.SIMILAR
    if feed_session_type == FeedSessionType.RECOMMENDATION:
        return ContextType.RECOMMENDATION
    if feed_session_type == FeedSessionType.LIKED:
        return ContextType.LIKED_COLLECTION
    if feed_session_type == FeedSessionType.DISLIKED:
        return ContextType.DISLIKED_COLLECTION
    return ContextType.SEARCH
