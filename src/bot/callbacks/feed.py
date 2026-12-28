from __future__ import annotations

from aiogram.filters.callback_data import CallbackData


class FeedCallback(CallbackData, prefix="f"):
    action: str
    session_id: int
    item_index: int

