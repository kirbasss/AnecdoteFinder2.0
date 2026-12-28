from __future__ import annotations

from aiogram.types import KeyboardButton, ReplyKeyboardMarkup

SEARCH_BUTTON_TEXT = "Поиск"
RECOMMEND_BUTTON_TEXT = "Рекомендации"
PREFERENCES_BUTTON_TEXT = "Мои анекдоты"
SETTINGS_BUTTON_TEXT = "Настройки"

SEARCH_BUTTON_ALIASES = (
    SEARCH_BUTTON_TEXT,
    "🔎 Поиск",
    "🔍 Поиск",
    "Найти",
    "Найти анекдот",
)
RECOMMEND_BUTTON_ALIASES = (
    RECOMMEND_BUTTON_TEXT,
    "✨ Подобрать",
    "Подобрать",
    "Подборка",
)
PREFERENCES_BUTTON_ALIASES = (
    PREFERENCES_BUTTON_TEXT,
    "❤️ Моё",
    "Моё",
    "Мои предпочтения",
    "Избранное",
    "❤️ Избранное",
)
SETTINGS_BUTTON_ALIASES = (
    SETTINGS_BUTTON_TEXT,
    "⚙️ Настройки",
    "⚙ Настройки",
)


def build_main_menu() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[
            [
                KeyboardButton(text=SEARCH_BUTTON_TEXT),
                KeyboardButton(text=RECOMMEND_BUTTON_TEXT),
            ],
            [
                KeyboardButton(text=PREFERENCES_BUTTON_TEXT),
                KeyboardButton(text=SETTINGS_BUTTON_TEXT),
            ],
        ],
        resize_keyboard=True,
        input_field_placeholder="Напиши, какой анекдот найти",
    )
