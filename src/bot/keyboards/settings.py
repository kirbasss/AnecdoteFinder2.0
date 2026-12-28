from __future__ import annotations

from datetime import time

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from bot.callbacks.settings import SettingsCallback
from db.models import MailingFrequency, RecommendationMode
from services.settings import UserSettingsData

ACTION_MAILING = "mailing"
ACTION_MAILING_FREQUENCY = "mailfreq"
ACTION_MAILING_TIME = "mailtime"
ACTION_MAILING_TOGGLE = "mailtoggle"
ACTION_MENU = "menu"
ACTION_NOOP = "noop"
ACTION_NOTIFICATIONS = "notif"
ACTION_RECOMMENDATION_MODE_MENU = "recmenu"
ACTION_RECOMMENDATION_MODE = "recmode"
ACTION_REPEAT = "repeat"
ACTION_RESET = "reset"
ACTION_RESET_CONFIRM = "confirm"
ACTION_VIEW_REPEAT_MENU = "viewmenu"
ACTION_DISLIKE_REPEAT_MENU = "dislikemenu"
ACTION_VIEW_REPEAT = "view"
ACTION_DISLIKE_REPEAT = "dislike"

REPEAT_NEVER = "never"
REPEAT_DISABLED = "0"

MAILING_TIME_OPTIONS = [time(9, 0), time(12, 0), time(18, 0), time(21, 0)]
VIEW_REPEAT_OPTIONS = [7, 30, 90, None, 0]
DISLIKE_REPEAT_OPTIONS = [30, 90, None, 0]
RECOMMENDATION_MODE_OPTIONS = [
    RecommendationMode.MIXED,
    RecommendationMode.PERSONALIZED,
    RecommendationMode.RANDOM,
]


def build_settings_keyboard(settings: UserSettingsData) -> InlineKeyboardMarkup:
    notification_text = (
        "Уведомления ✅"
        if settings.notifications_enabled
        else "Уведомления ❌"
    )
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Рассылка",
                    callback_data=SettingsCallback(action=ACTION_MAILING).pack(),
                ),
                InlineKeyboardButton(
                    text=notification_text,
                    callback_data=SettingsCallback(action=ACTION_NOTIFICATIONS).pack(),
                ),
            ],
            [
                InlineKeyboardButton(
                    text="Просмотренные",
                    callback_data=SettingsCallback(action=ACTION_VIEW_REPEAT_MENU).pack(),
                ),
                InlineKeyboardButton(
                    text="Не понравились",
                    callback_data=SettingsCallback(action=ACTION_DISLIKE_REPEAT_MENU).pack(),
                ),
            ],
            [
                InlineKeyboardButton(
                    text=(
                        "Рекомендации: "
                        f"{_recommendation_mode_label(settings.recommendation_mode)}"
                    ),
                    callback_data=SettingsCallback(
                        action=ACTION_RECOMMENDATION_MODE_MENU,
                    ).pack(),
                ),
            ],
            [
                InlineKeyboardButton(
                    text="Сбросить историю",
                    callback_data=SettingsCallback(action=ACTION_RESET).pack(),
                ),
            ],
        ],
    )


def build_mailing_keyboard(settings: UserSettingsData) -> InlineKeyboardMarkup:
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text=_mailing_toggle_text(settings.mailing_enabled),
                callback_data=SettingsCallback(action=ACTION_MAILING_TOGGLE).pack(),
            ),
        ],
    ]

    rows.append(
        [
            InlineKeyboardButton(
                text=_mailing_frequency_text(frequency, current=settings.mailing_frequency),
                callback_data=SettingsCallback(
                    action=ACTION_MAILING_FREQUENCY,
                    value=frequency.value,
                ).pack(),
            )
            for frequency in MailingFrequency
        ],
    )

    rows.extend(
        _button_rows(
            [
                InlineKeyboardButton(
                    text=_mailing_time_text(value, current=settings.mailing_time),
                    callback_data=SettingsCallback(
                        action=ACTION_MAILING_TIME,
                        value=_mailing_time_callback_value(value),
                    ).pack(),
                )
                for value in MAILING_TIME_OPTIONS
            ],
            size=2,
        ),
    )
    rows.append(
        [
            InlineKeyboardButton(
                text="Назад",
                callback_data=SettingsCallback(action=ACTION_MENU).pack(),
            ),
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def build_recommendation_mode_keyboard(settings: UserSettingsData) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=_recommendation_mode_option_text(
                        value=value,
                        current=settings.recommendation_mode,
                    ),
                    callback_data=SettingsCallback(
                        action=ACTION_RECOMMENDATION_MODE,
                        value=value.value,
                    ).pack(),
                )
                for value in RECOMMENDATION_MODE_OPTIONS
            ],
            [
                InlineKeyboardButton(
                    text="Назад",
                    callback_data=SettingsCallback(action=ACTION_MENU).pack(),
                ),
            ],
        ],
    )


def build_repeat_policy_keyboard(settings: UserSettingsData) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=f"Просмотренные: {_repeat_label(settings.view_repeat_days)}",
                    callback_data=SettingsCallback(action=ACTION_VIEW_REPEAT_MENU).pack(),
                ),
            ],
            [
                InlineKeyboardButton(
                    text=f"Не понравились: {_repeat_label(settings.dislike_repeat_days)}",
                    callback_data=SettingsCallback(action=ACTION_DISLIKE_REPEAT_MENU).pack(),
                ),
            ],
            [
                InlineKeyboardButton(
                    text="Назад",
                    callback_data=SettingsCallback(action=ACTION_MENU).pack(),
                ),
            ],
        ],
    )


def build_view_repeat_keyboard(settings: UserSettingsData) -> InlineKeyboardMarkup:
    return _build_repeat_options_keyboard(
        action=ACTION_VIEW_REPEAT,
        options=VIEW_REPEAT_OPTIONS,
        current=settings.view_repeat_days,
    )


def build_dislike_repeat_keyboard(settings: UserSettingsData) -> InlineKeyboardMarkup:
    return _build_repeat_options_keyboard(
        action=ACTION_DISLIKE_REPEAT,
        options=DISLIKE_REPEAT_OPTIONS,
        current=settings.dislike_repeat_days,
    )


def _build_repeat_options_keyboard(
    *,
    action: str,
    options: list[int | None],
    current: int | None,
) -> InlineKeyboardMarkup:
    rows = _button_rows(
        [
            InlineKeyboardButton(
                text=_repeat_option_text(value, current=current),
                callback_data=SettingsCallback(
                    action=action,
                    value=_repeat_callback_value(value),
                ).pack(),
            )
            for value in options
        ],
        size=2,
    )
    rows.append(
        [
            InlineKeyboardButton(
                text="Назад",
                callback_data=SettingsCallback(action=ACTION_REPEAT).pack(),
            ),
        ],
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def build_reset_history_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Да, сбросить",
                    callback_data=SettingsCallback(action=ACTION_RESET_CONFIRM).pack(),
                ),
            ],
            [
                InlineKeyboardButton(
                    text="Назад",
                    callback_data=SettingsCallback(action=ACTION_MENU).pack(),
                ),
            ],
        ],
    )


def _repeat_option_text(value: int | None, *, current: int | None) -> str:
    marker = "●" if value == current else "○"
    return f"{marker} {_repeat_label(value)}"


def _repeat_label(value: int | None) -> str:
    if value is None:
        return "Никогда"
    if value == 0:
        return "Не исключать"
    return f"{value} дней"


def _repeat_callback_value(value: int | None) -> str:
    if value is None:
        return REPEAT_NEVER
    return str(value)


def _mailing_toggle_text(enabled: bool) -> str:
    return "Рассылка ✅" if enabled else "Рассылка ❌"


def _mailing_frequency_text(
    frequency: MailingFrequency,
    *,
    current: MailingFrequency,
) -> str:
    marker = "●" if frequency == current else "○"
    return f"{marker} {_mailing_frequency_button_label(frequency)}"


def _mailing_frequency_button_label(frequency: MailingFrequency) -> str:
    if frequency == MailingFrequency.TWICE_DAILY:
        return "2 раза"
    if frequency == MailingFrequency.WEEKLY:
        return "Раз в неделю"
    return "Раз в день"


def _mailing_time_text(value: time, *, current: time) -> str:
    marker = "●" if value == current else "○"
    return f"{marker} {value:%H:%M}"


def _mailing_time_callback_value(value: time) -> str:
    return f"{value:%H%M}"


def _recommendation_mode_option_text(
    *,
    value: RecommendationMode,
    current: RecommendationMode,
) -> str:
    marker = "●" if value == current else "○"
    return f"{marker} {_recommendation_mode_button_label(value)}"


def _recommendation_mode_button_label(mode: RecommendationMode) -> str:
    if mode == RecommendationMode.PERSONALIZED:
        return "Лайки"
    if mode == RecommendationMode.RANDOM:
        return "Случайно"
    return "Микс"


def _recommendation_mode_label(mode: RecommendationMode) -> str:
    if mode == RecommendationMode.PERSONALIZED:
        return "по лайкам"
    if mode == RecommendationMode.RANDOM:
        return "случайно"
    return "микс"


def _button_rows(
    buttons: list[InlineKeyboardButton],
    *,
    size: int,
) -> list[list[InlineKeyboardButton]]:
    return [buttons[index : index + size] for index in range(0, len(buttons), size)]
