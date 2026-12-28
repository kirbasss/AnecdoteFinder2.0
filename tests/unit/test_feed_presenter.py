from __future__ import annotations

from bot.presenters.feed import format_feed_page
from db.models import FeedSessionType
from services.feed import FeedPage


def test_format_feed_page_includes_query_and_position() -> None:
    page = FeedPage(
        session_id=1,
        session_type=FeedSessionType.SEARCH,
        title="Результаты поиска",
        query="work joke",
        source_joke_id=None,
        joke_id=10,
        joke_text="A joke about work",
        score=0.99,
        item_index=0,
        item_count=10,
        absolute_position=1,
        can_go_previous=False,
        can_go_next=True,
        can_load_next=False,
    )

    text = format_feed_page(page)

    assert "Результаты поиска" in text
    assert "«work joke»" in text
    assert "1 / 10" in text
    assert "A joke about work" in text
