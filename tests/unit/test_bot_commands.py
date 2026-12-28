from __future__ import annotations

from bot.commands import BOT_COMMANDS
from bot.keyboards.main_menu import (
    PREFERENCES_BUTTON_ALIASES,
    PREFERENCES_BUTTON_TEXT,
    RECOMMEND_BUTTON_ALIASES,
    RECOMMEND_BUTTON_TEXT,
    SEARCH_BUTTON_ALIASES,
    SEARCH_BUTTON_TEXT,
    SETTINGS_BUTTON_ALIASES,
    SETTINGS_BUTTON_TEXT,
    build_main_menu,
)


def test_bot_commands_match_supported_handlers() -> None:
    assert [command.command for command in BOT_COMMANDS] == [
        "start",
        "help",
        "search",
        "recommend",
        "blind",
        "my",
        "settings",
    ]
    assert all(command.description for command in BOT_COMMANDS)


def test_main_menu_uses_declared_button_texts() -> None:
    keyboard = build_main_menu()
    button_texts = [
        button.text
        for row in keyboard.keyboard
        for button in row
    ]

    assert button_texts == [
        SEARCH_BUTTON_TEXT,
        RECOMMEND_BUTTON_TEXT,
        PREFERENCES_BUTTON_TEXT,
        SETTINGS_BUTTON_TEXT,
    ]


def test_button_aliases_include_current_menu_labels() -> None:
    assert SEARCH_BUTTON_TEXT in SEARCH_BUTTON_ALIASES
    assert RECOMMEND_BUTTON_TEXT in RECOMMEND_BUTTON_ALIASES
    assert PREFERENCES_BUTTON_TEXT in PREFERENCES_BUTTON_ALIASES
    assert SETTINGS_BUTTON_TEXT in SETTINGS_BUTTON_ALIASES
