from __future__ import annotations

from services.feed import FeedPage

MAX_JOKE_TEXT_LENGTH = 3400


def format_feed_page(page: FeedPage) -> str:
    parts = [
        page.title,
        "",
    ]

    if page.query:
        parts.extend(
            [
                _query_label(page),
                f"«{page.query}»",
                "",
            ],
        )

    parts.extend(
        [
            f"{page.display_position} / {page.display_count}",
            "",
            _truncate_joke_text(page.joke_text),
        ],
    )
    return "\n".join(parts)


def _truncate_joke_text(text: str) -> str:
    if len(text) <= MAX_JOKE_TEXT_LENGTH:
        return text
    return f"{text[:MAX_JOKE_TEXT_LENGTH].rstrip()}..."


def _query_label(page: FeedPage) -> str:
    return "Запрос:"
