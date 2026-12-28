from __future__ import annotations

from aiogram.filters.callback_data import CallbackData


class FeedbackCallback(CallbackData, prefix="fb"):
    value: str
    session_id: int
    item_index: int

