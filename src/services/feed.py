from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy.ext.asyncio import AsyncSession

from db.models import ContextType, FeedItem, FeedSession, FeedSessionType, InteractionEventType
from db.repositories.feeds import FeedItemCreate, FeedRepository
from db.repositories.interactions import InteractionCreate, InteractionRepository
from db.repositories.users import UserRepository
from ml.retrieval import SearchHit
from services.preferences import PreferencesService
from services.recommendation import RecommendationService
from services.search import SearchService
from services.search_results import collect_active_hits, filter_active_hits

if TYPE_CHECKING:
    from ml.recommendation.ranker import RecommendationRanker

DEFAULT_FEED_PAGE_SIZE = 10


class FeedServiceError(ValueError):
    """Base error for feed operations."""


class FeedNotFoundError(FeedServiceError):
    """Raised when a feed session is missing."""


class SearchServiceUnavailableError(FeedServiceError):
    """Raised when a feed operation needs search but no search service was provided."""


@dataclass(frozen=True)
class FeedPage:
    session_id: int
    session_type: FeedSessionType
    title: str
    query: str | None
    source_joke_id: int | None
    joke_id: int
    joke_text: str
    score: float | None
    item_index: int
    item_count: int
    absolute_position: int
    can_go_previous: bool
    can_go_next: bool
    can_load_next: bool
    total_count: int | None = None
    collection_feedback: InteractionEventType | None = None
    current_feedback: InteractionEventType | None = None

    @property
    def display_position(self) -> int:
        if self.total_count is not None:
            return self.absolute_position
        return self.item_index + 1

    @property
    def display_count(self) -> int:
        if self.total_count is not None:
            return self.total_count
        return self.item_count


class FeedService:
    def __init__(
        self,
        *,
        session: AsyncSession,
        search_service: SearchService | None = None,
        recommendation_ranker: RecommendationRanker | None = None,
        page_size: int = DEFAULT_FEED_PAGE_SIZE,
    ) -> None:
        self._session = session
        self._search_service = search_service
        self._page_size = page_size
        self._feeds = FeedRepository(session)
        self._interactions = InteractionRepository(session)
        self._preferences = PreferencesService(session)
        self._recommendations = RecommendationService(
            session,
            ranker=recommendation_ranker,
        )
        self._users = UserRepository(session)

    async def create_search_feed(
        self,
        *,
        telegram_user_id: int,
        query: str,
        offset: int = 0,
    ) -> FeedPage | None:
        normalized_query = query.strip()
        if not normalized_query:
            msg = "Search query must not be blank"
            raise ValueError(msg)

        search_service = self._require_search_service()
        user = await self._users.get_or_create_by_telegram_id(telegram_user_id)

        async def fetch_hits(limit: int, offset: int) -> list[SearchHit]:
            return await search_service.search_hits(
                normalized_query,
                limit=limit,
                offset=offset,
            )

        hits = await collect_active_hits(
            session=self._session,
            fetch_hits=fetch_hits,
            limit=self._page_size,
            offset=offset,
        )
        return await self._create_feed_page(
            user_id=user.id,
            session_type=FeedSessionType.SEARCH,
            hits=hits,
            query=normalized_query,
        )

    async def create_similar_feed(
        self,
        *,
        telegram_user_id: int,
        source_joke_id: int,
        offset: int = 0,
    ) -> FeedPage | None:
        search_service = self._require_search_service()
        user = await self._users.get_or_create_by_telegram_id(telegram_user_id)

        async def fetch_hits(limit: int, offset: int) -> list[SearchHit]:
            return await search_service.similar_hits(
                source_joke_id,
                limit=limit,
                offset=offset,
            )

        hits = await collect_active_hits(
            session=self._session,
            fetch_hits=fetch_hits,
            limit=self._page_size,
            offset=offset,
        )
        return await self._create_feed_page(
            user_id=user.id,
            session_type=FeedSessionType.SIMILAR,
            hits=hits,
            source_joke_id=source_joke_id,
        )

    async def create_recommendation_feed(
        self,
        *,
        telegram_user_id: int,
        offset: int = 0,
        previous_ids: tuple[int, ...] | None = None,
    ) -> FeedPage | None:
        search_service = self._require_search_service()
        user = await self._users.get_or_create_by_telegram_id(telegram_user_id)
        if previous_ids is None:
            previous_ids = tuple(
                await self._feeds.last_recommendation_ids(user.id, limit=self._page_size),
            )
        hits = await self._recommendations.recommend_hits(
            previous_ids=previous_ids,
            user_id=user.id,
            search_service=search_service,
            limit=self._page_size,
            offset=offset,
        )
        return await self._create_feed_page(
            user_id=user.id,
            session_type=FeedSessionType.RECOMMENDATION,
            hits=hits,
        )

    async def create_preference_feed(
        self,
        *,
        telegram_user_id: int,
        feedback: InteractionEventType,
        offset: int = 0,
    ) -> FeedPage | None:
        user = await self._users.get_or_create_by_telegram_id(telegram_user_id)
        joke_ids = await self._preferences.list_joke_ids(
            user_id=user.id,
            feedback=feedback,
        )
        selected_ids = joke_ids[offset : offset + self._page_size]
        return await self._create_feed_page_from_items(
            user_id=user.id,
            session_type=_feed_session_type_for_feedback(feedback),
            items=[
                FeedItemCreate(
                    joke_id=joke_id,
                    position=offset + index,
                )
                for index, joke_id in enumerate(selected_ids, start=1)
            ],
            collection_feedback=feedback,
        )

    async def create_collection_search_feed(
        self,
        *,
        telegram_user_id: int,
        feedback: InteractionEventType,
        query: str,
        offset: int = 0,
    ) -> FeedPage | None:
        normalized_query = query.strip()
        if not normalized_query:
            msg = "Collection search query must not be blank"
            raise ValueError(msg)

        search_service = self._require_search_service()
        user = await self._users.get_or_create_by_telegram_id(telegram_user_id)
        hits = await self._preferences.search_collection_hits(
            user_id=user.id,
            feedback=feedback,
            query=normalized_query,
            search_service=search_service,
            limit=self._page_size,
            offset=offset,
        )
        return await self._create_feed_page(
            user_id=user.id,
            session_type=FeedSessionType.COLLECTION_SEARCH,
            hits=hits,
            query=normalized_query,
            collection_feedback=feedback,
        )

    async def create_next_feed(
        self,
        *,
        telegram_user_id: int,
        feed_session_id: int,
    ) -> FeedPage | None:
        feed_session = await self._feeds.get_session(feed_session_id)
        if feed_session is None:
            msg = f"Feed session not found: {feed_session_id}"
            raise FeedNotFoundError(msg)

        items = await self._feeds.get_items(feed_session_id)
        offset = max((item.position for item in items), default=0)

        if feed_session.type == FeedSessionType.SEARCH and feed_session.query:
            return await self.create_search_feed(
                telegram_user_id=telegram_user_id,
                query=feed_session.query,
                offset=offset,
            )

        if feed_session.type == FeedSessionType.SIMILAR and feed_session.source_joke_id:
            return await self.create_similar_feed(
                telegram_user_id=telegram_user_id,
                source_joke_id=feed_session.source_joke_id,
                offset=offset,
            )

        if feed_session.type == FeedSessionType.RECOMMENDATION:
            return await self.create_recommendation_feed(
                telegram_user_id=telegram_user_id,
                offset=offset,
                previous_ids=tuple(item.joke_id for item in items[-self._page_size :]),
            )

        if feed_session.type in {FeedSessionType.LIKED, FeedSessionType.DISLIKED}:
            feedback = _feedback_for_feed_session_type(feed_session.type)
            if feedback is None:
                return None
            return await self.create_preference_feed(
                telegram_user_id=telegram_user_id,
                feedback=feedback,
                offset=offset,
            )

        if (
            feed_session.type == FeedSessionType.COLLECTION_SEARCH
            and feed_session.query
            and feed_session.collection_feedback
        ):
            return await self.create_collection_search_feed(
                telegram_user_id=telegram_user_id,
                feedback=feed_session.collection_feedback,
                query=feed_session.query,
                offset=offset,
            )

        return None

    async def create_similar_feed_from_page(
        self,
        *,
        telegram_user_id: int,
        feed_session_id: int,
        item_index: int,
    ) -> FeedPage | None:
        page = await self.get_page(
            feed_session_id=feed_session_id,
            item_index=item_index,
            record_view=False,
        )
        return await self.create_similar_feed(
            telegram_user_id=telegram_user_id,
            source_joke_id=page.joke_id,
        )

    async def get_page(
        self,
        *,
        feed_session_id: int,
        item_index: int,
        record_view: bool = True,
    ) -> FeedPage:
        feed_session = await self._feeds.get_session(feed_session_id)
        if feed_session is None:
            msg = f"Feed session not found: {feed_session_id}"
            raise FeedNotFoundError(msg)

        items = await self._feeds.get_items(feed_session_id)
        if not items:
            msg = f"Feed session is empty: {feed_session_id}"
            raise FeedNotFoundError(msg)

        bounded_index = min(max(item_index, 0), len(items) - 1)
        item = items[bounded_index]
        total_count = await self._get_total_count(feed_session)
        return await self._build_page(
            feed_session_id=feed_session.id,
            user_id=feed_session.user_id,
            session_type=feed_session.type,
            query=feed_session.query,
            source_joke_id=feed_session.source_joke_id,
            collection_feedback=feed_session.collection_feedback,
            total_count=total_count,
            record_view=record_view,
            items=items,
            item=item,
            item_index=bounded_index,
        )

    async def _create_feed_page(
        self,
        *,
        user_id: int,
        session_type: FeedSessionType,
        hits: list[SearchHit],
        query: str | None = None,
        source_joke_id: int | None = None,
        collection_feedback: InteractionEventType | None = None,
    ) -> FeedPage | None:
        if not hits:
            return None

        hits = await filter_active_hits(session=self._session, hits=hits)
        if not hits:
            return None

        return await self._create_feed_page_from_items(
            user_id=user_id,
            session_type=session_type,
            query=query,
            source_joke_id=source_joke_id,
            collection_feedback=collection_feedback,
            items=[
                FeedItemCreate(
                    joke_id=hit.joke_id,
                    position=hit.rank,
                    score=hit.score,
                )
                for hit in hits
            ],
        )

    async def _create_feed_page_from_items(
        self,
        *,
        user_id: int,
        session_type: FeedSessionType,
        items: list[FeedItemCreate],
        query: str | None = None,
        source_joke_id: int | None = None,
        collection_feedback: InteractionEventType | None = None,
    ) -> FeedPage | None:
        if not items:
            return None

        feed_session = await self._feeds.create_session(
            user_id=user_id,
            session_type=session_type,
            query=query,
            source_joke_id=source_joke_id,
            collection_feedback=collection_feedback,
            items=items,
        )
        return await self.get_page(feed_session_id=feed_session.id, item_index=0)

    async def _build_page(
        self,
        *,
        feed_session_id: int,
        user_id: int,
        session_type: FeedSessionType,
        query: str | None,
        source_joke_id: int | None,
        collection_feedback: InteractionEventType | None,
        total_count: int | None,
        record_view: bool,
        items: list[FeedItem],
        item: FeedItem,
        item_index: int,
    ) -> FeedPage:
        if record_view:
            await self._record_view(
                user_id=user_id,
                joke_id=item.joke_id,
                session_type=session_type,
                feed_session_id=feed_session_id,
            )

        current_feedback = await self._interactions.get_latest_feedback(
            user_id=user_id,
            joke_id=item.joke_id,
        )
        can_load_next = item_index == len(items) - 1 and len(items) == self._page_size
        if total_count is not None:
            can_load_next = can_load_next and item.position < total_count

        return FeedPage(
            session_id=feed_session_id,
            session_type=session_type,
            title=_title_for_session_type(session_type, collection_feedback),
            query=query,
            source_joke_id=source_joke_id,
            joke_id=item.joke_id,
            joke_text=item.joke.text,
            score=item.score,
            item_index=item_index,
            item_count=len(items),
            absolute_position=item.position,
            total_count=total_count,
            can_go_previous=item_index > 0,
            can_go_next=item_index < len(items) - 1,
            can_load_next=can_load_next,
            collection_feedback=collection_feedback,
            current_feedback=current_feedback,
        )

    def _require_search_service(self) -> SearchService:
        if self._search_service is None:
            msg = "Search service is required for this feed operation"
            raise SearchServiceUnavailableError(msg)
        return self._search_service

    async def _record_view(
        self,
        *,
        user_id: int,
        joke_id: int,
        session_type: FeedSessionType,
        feed_session_id: int,
    ) -> None:
        await self._interactions.create(
            InteractionCreate(
                user_id=user_id,
                joke_id=joke_id,
                event_type=InteractionEventType.VIEW,
                context_type=_context_type_for_feed(session_type),
                context_id=str(feed_session_id),
            ),
        )

    async def _get_total_count(self, feed_session: FeedSession) -> int | None:
        feedback = _feedback_for_feed_session_type(feed_session.type)
        if feedback is None and feed_session.type == FeedSessionType.COLLECTION_SEARCH:
            feedback = feed_session.collection_feedback
        if feedback is None:
            return None

        joke_ids = await self._preferences.list_joke_ids(
            user_id=feed_session.user_id,
            feedback=feedback,
        )
        return len(joke_ids)


def _title_for_session_type(
    session_type: FeedSessionType,
    collection_feedback: InteractionEventType | None = None,
) -> str:
    if session_type == FeedSessionType.SEARCH:
        return "Результаты поиска"
    if session_type == FeedSessionType.SIMILAR:
        return "Похожие анекдоты"
    if session_type == FeedSessionType.RECOMMENDATION:
        return "Рекомендации"
    if session_type == FeedSessionType.LIKED:
        return "Понравившиеся"
    if session_type == FeedSessionType.DISLIKED:
        return "Не понравившиеся"
    if session_type == FeedSessionType.COLLECTION_SEARCH:
        if collection_feedback == InteractionEventType.LIKE:
            return "Среди понравившихся"
        if collection_feedback == InteractionEventType.DISLIKE:
            return "Среди не понравившихся"
        return "Поиск в коллекции"
    return "Анекдоты"


def _feed_session_type_for_feedback(feedback: InteractionEventType) -> FeedSessionType:
    if feedback == InteractionEventType.DISLIKE:
        return FeedSessionType.DISLIKED
    return FeedSessionType.LIKED


def _feedback_for_feed_session_type(
    session_type: FeedSessionType,
) -> InteractionEventType | None:
    if session_type == FeedSessionType.LIKED:
        return InteractionEventType.LIKE
    if session_type == FeedSessionType.DISLIKED:
        return InteractionEventType.DISLIKE
    return None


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
