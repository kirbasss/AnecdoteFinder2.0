from __future__ import annotations

from aiogram.fsm.state import State, StatesGroup


class PreferenceSearchStates(StatesGroup):
    waiting_for_query = State()

