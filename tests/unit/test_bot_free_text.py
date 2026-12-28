from unittest.mock import AsyncMock

import pytest

from bot.handlers import fallback


async def test_free_text_goes_to_search(monkeypatch: pytest.MonkeyPatch) -> None:
    search = AsyncMock()
    monkeypatch.setattr(fallback, "handle_search_query", search)
    message = AsyncMock(text="про работу")
    state = AsyncMock()
    await fallback.handle_unknown_text(message, state)
    search.assert_awaited_once_with(message, state)
    message.text = "/unknown"
    await fallback.handle_unknown_text(message, state)
    assert search.await_count == 1
    message.answer.assert_awaited_once()
