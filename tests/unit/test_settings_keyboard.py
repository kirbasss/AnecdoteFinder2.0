from __future__ import annotations

from datetime import time

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from bot.callbacks.settings import SettingsCallback
from bot.keyboards.settings import (
    ACTION_DISLIKE_REPEAT,
    ACTION_DISLIKE_REPEAT_MENU,
    ACTION_MAILING_TOGGLE,
    ACTION_NOTIFICATIONS,
    ACTION_RECOMMENDATION_MODE,
    ACTION_RECOMMENDATION_MODE_MENU,
    ACTION_VIEW_REPEAT,
    ACTION_VIEW_REPEAT_MENU,
    build_dislike_repeat_keyboard,
    build_mailing_keyboard,
    build_recommendation_mode_keyboard,
    build_repeat_policy_keyboard,
    build_settings_keyboard,
    build_view_repeat_keyboard,
)
from db.models import MailingFrequency, RecommendationMode
from services.settings import UserSettingsData


def test_settings_keyboard_toggles_notifications() -> None:
    keyboard = build_settings_keyboard(_settings(notifications_enabled=False))
    button = _find_button_by_action(keyboard, ACTION_NOTIFICATIONS)
    callback = SettingsCallback.unpack(button.callback_data or "")

    assert button.text == "Уведомления ❌"
    assert callback.action == ACTION_NOTIFICATIONS


def test_settings_keyboard_opens_repeat_submenus() -> None:
    keyboard = build_settings_keyboard(_settings())

    assert _find_button_by_action(keyboard, ACTION_VIEW_REPEAT_MENU).text == "Просмотренные"
    assert _find_button_by_action(keyboard, ACTION_DISLIKE_REPEAT_MENU).text == "Не понравились"


def test_settings_keyboard_opens_recommendation_mode_menu() -> None:
    keyboard = build_settings_keyboard(
        _settings(recommendation_mode=RecommendationMode.PERSONALIZED),
    )
    button = _find_button_by_action(keyboard, ACTION_RECOMMENDATION_MODE_MENU)

    assert button.text == "Рекомендации: по лайкам"


def test_recommendation_mode_keyboard_marks_current_value() -> None:
    keyboard = build_recommendation_mode_keyboard(
        _settings(recommendation_mode=RecommendationMode.RANDOM),
    )
    button_texts = _button_texts(keyboard)
    callback = SettingsCallback.unpack(keyboard.inline_keyboard[0][2].callback_data or "")

    assert "● Случайно" in button_texts
    assert callback.action == ACTION_RECOMMENDATION_MODE
    assert callback.value == RecommendationMode.RANDOM.value
    assert len(keyboard.inline_keyboard[0]) == 3


def test_repeat_policy_keyboard_links_to_separate_submenus() -> None:
    keyboard = build_repeat_policy_keyboard(
        _settings(view_repeat_days=30, dislike_repeat_days=None),
    )

    assert _find_button_by_action(keyboard, ACTION_VIEW_REPEAT_MENU).text.endswith("30 дней")
    assert _find_button_by_action(keyboard, ACTION_DISLIKE_REPEAT_MENU).text.endswith("Никогда")


def test_view_repeat_keyboard_marks_current_values_in_compact_rows() -> None:
    keyboard = build_view_repeat_keyboard(_settings(view_repeat_days=30))
    button_texts = _button_texts(keyboard)
    callback = SettingsCallback.unpack(keyboard.inline_keyboard[1][0].callback_data or "")

    assert "● 30 дней" in button_texts
    assert callback.action == ACTION_VIEW_REPEAT
    assert len(keyboard.inline_keyboard[0]) == 2


def test_dislike_repeat_keyboard_marks_current_values_in_compact_rows() -> None:
    keyboard = build_dislike_repeat_keyboard(_settings(dislike_repeat_days=None))
    button_texts = _button_texts(keyboard)
    callback = SettingsCallback.unpack(keyboard.inline_keyboard[1][0].callback_data or "")

    assert "● Никогда" in button_texts
    assert callback.action == ACTION_DISLIKE_REPEAT
    assert len(keyboard.inline_keyboard[0]) == 2


def test_mailing_keyboard_marks_current_values() -> None:
    keyboard = build_mailing_keyboard(_settings(mailing_enabled=True, mailing_time=time(12, 0)))
    button_texts = _button_texts(keyboard)
    callback = SettingsCallback.unpack(keyboard.inline_keyboard[0][0].callback_data or "")

    assert callback.action == ACTION_MAILING_TOGGLE
    assert "Рассылка ✅" in button_texts
    assert "● Раз в день" in button_texts
    assert "● 12:00" in button_texts
    assert len(keyboard.inline_keyboard[1]) == 3
    assert len(keyboard.inline_keyboard[2]) == 2


def _button_texts(keyboard: InlineKeyboardMarkup) -> list[str]:
    return [
        button.text
        for row in keyboard.inline_keyboard
        for button in row
    ]


def _find_button_by_action(
    keyboard: InlineKeyboardMarkup,
    action: str,
) -> InlineKeyboardButton:
    for row in keyboard.inline_keyboard:
        for button in row:
            callback = SettingsCallback.unpack(button.callback_data or "")
            if callback.action == action:
                return button
    msg = f"Button with action {action!r} was not found"
    raise AssertionError(msg)


def _settings(
    *,
    mailing_enabled: bool = False,
    mailing_time: time = time(18, 0),
    recommendation_mode: RecommendationMode = RecommendationMode.MIXED,
    view_repeat_days: int | None = 90,
    dislike_repeat_days: int | None = None,
    notifications_enabled: bool = True,
) -> UserSettingsData:
    return UserSettingsData(
        user_id=1,
        mailing_enabled=mailing_enabled,
        mailing_frequency=MailingFrequency.DAILY,
        mailing_time=mailing_time,
        last_mailing_sent_at=None,
        recommendation_mode=recommendation_mode,
        view_repeat_days=view_repeat_days,
        dislike_repeat_days=dislike_repeat_days,
        notifications_enabled=notifications_enabled,
    )
