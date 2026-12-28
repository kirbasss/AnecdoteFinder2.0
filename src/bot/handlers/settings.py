from __future__ import annotations

from datetime import time

from aiogram import F, Router
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, InlineKeyboardMarkup, Message

from bot.callbacks.settings import SettingsCallback
from bot.keyboards.main_menu import SETTINGS_BUTTON_ALIASES
from bot.keyboards.settings import (
    ACTION_DISLIKE_REPEAT,
    ACTION_DISLIKE_REPEAT_MENU,
    ACTION_MAILING,
    ACTION_MAILING_FREQUENCY,
    ACTION_MAILING_TIME,
    ACTION_MAILING_TOGGLE,
    ACTION_MENU,
    ACTION_NOOP,
    ACTION_NOTIFICATIONS,
    ACTION_RECOMMENDATION_MODE,
    ACTION_RECOMMENDATION_MODE_MENU,
    ACTION_REPEAT,
    ACTION_RESET,
    ACTION_RESET_CONFIRM,
    ACTION_VIEW_REPEAT,
    ACTION_VIEW_REPEAT_MENU,
    REPEAT_NEVER,
    build_dislike_repeat_keyboard,
    build_mailing_keyboard,
    build_recommendation_mode_keyboard,
    build_repeat_policy_keyboard,
    build_reset_history_keyboard,
    build_settings_keyboard,
    build_view_repeat_keyboard,
)
from bot.presenters.settings import (
    format_dislike_repeat_policy,
    format_history_reset_result,
    format_mailing,
    format_recommendation_mode,
    format_repeat_policy,
    format_reset_confirmation,
    format_settings,
    format_view_repeat_policy,
)
from db.models import MailingFrequency, RecommendationMode
from db.repositories.settings import SettingsFieldValue
from db.session import async_session_maker
from services.settings import (
    InvalidSettingsUpdateError,
    SettingsService,
    UserSettingsData,
)

router = Router()


@router.message(Command("settings"))
@router.message(F.text.in_(SETTINGS_BUTTON_ALIASES))
async def show_settings(message: Message, state: FSMContext) -> None:
    await state.clear()
    if message.from_user is None:
        await message.answer("Не смог определить Telegram-пользователя для настроек.")
        return

    settings = await _get_settings_for_telegram_user(message.from_user.id)
    await message.answer(
        format_settings(settings),
        reply_markup=build_settings_keyboard(settings),
    )


@router.callback_query(SettingsCallback.filter(F.action == ACTION_NOOP))
async def handle_settings_noop(callback: CallbackQuery) -> None:
    await callback.answer("Выбери одну из опций.", show_alert=False)


@router.callback_query(SettingsCallback.filter(F.action == ACTION_MENU))
async def handle_settings_menu(callback: CallbackQuery) -> None:
    settings = await _get_settings_for_telegram_user(callback.from_user.id)
    await _edit_settings_message(
        callback,
        text=format_settings(settings),
        reply_markup=build_settings_keyboard(settings),
    )


@router.callback_query(SettingsCallback.filter(F.action == ACTION_REPEAT))
async def handle_repeat_policy_menu(callback: CallbackQuery) -> None:
    settings = await _get_settings_for_telegram_user(callback.from_user.id)
    await _edit_settings_message(
        callback,
        text=format_repeat_policy(settings),
        reply_markup=build_repeat_policy_keyboard(settings),
    )


@router.callback_query(SettingsCallback.filter(F.action == ACTION_VIEW_REPEAT_MENU))
async def handle_view_repeat_menu(callback: CallbackQuery) -> None:
    settings = await _get_settings_for_telegram_user(callback.from_user.id)
    await _edit_settings_message(
        callback,
        text=format_view_repeat_policy(settings),
        reply_markup=build_view_repeat_keyboard(settings),
    )


@router.callback_query(SettingsCallback.filter(F.action == ACTION_DISLIKE_REPEAT_MENU))
async def handle_dislike_repeat_menu(callback: CallbackQuery) -> None:
    settings = await _get_settings_for_telegram_user(callback.from_user.id)
    await _edit_settings_message(
        callback,
        text=format_dislike_repeat_policy(settings),
        reply_markup=build_dislike_repeat_keyboard(settings),
    )


@router.callback_query(SettingsCallback.filter(F.action == ACTION_MAILING))
async def handle_mailing_menu(callback: CallbackQuery) -> None:
    settings = await _get_settings_for_telegram_user(callback.from_user.id)
    await _edit_settings_message(
        callback,
        text=format_mailing(settings),
        reply_markup=build_mailing_keyboard(settings),
    )


@router.callback_query(SettingsCallback.filter(F.action == ACTION_RECOMMENDATION_MODE_MENU))
async def handle_recommendation_mode_menu(callback: CallbackQuery) -> None:
    settings = await _get_settings_for_telegram_user(callback.from_user.id)
    await _edit_settings_message(
        callback,
        text=format_recommendation_mode(settings),
        reply_markup=build_recommendation_mode_keyboard(settings),
    )


@router.callback_query(SettingsCallback.filter(F.action == ACTION_RECOMMENDATION_MODE))
async def handle_recommendation_mode_update(
    callback: CallbackQuery,
    callback_data: SettingsCallback,
) -> None:
    try:
        recommendation_mode = RecommendationMode(callback_data.value)
    except ValueError:
        await callback.answer("Неизвестный режим рекомендаций.", show_alert=True)
        return

    current_settings = await _get_settings_for_telegram_user(callback.from_user.id)
    if current_settings.recommendation_mode == recommendation_mode:
        await callback.answer(
            f"Уже выбрано: {_recommendation_mode_label(recommendation_mode)}.",
            show_alert=False,
        )
        return

    try:
        settings = await _update_settings_for_telegram_user(
            callback.from_user.id,
            fields={"recommendation_mode": recommendation_mode},
        )
    except InvalidSettingsUpdateError as exc:
        await callback.answer(str(exc), show_alert=True)
        return

    await _edit_settings_message(
        callback,
        text=format_recommendation_mode(settings),
        reply_markup=build_recommendation_mode_keyboard(settings),
        answer_text=f"Сохранено: {_recommendation_mode_label(recommendation_mode)}.",
    )


@router.callback_query(SettingsCallback.filter(F.action == ACTION_MAILING_TOGGLE))
async def handle_mailing_toggle(callback: CallbackQuery) -> None:
    current_settings = await _get_settings_for_telegram_user(callback.from_user.id)
    enabled = not current_settings.mailing_enabled
    await _handle_mailing_update(
        callback,
        fields={"mailing_enabled": enabled},
        answer_text="Рассылка включена." if enabled else "Рассылка выключена.",
    )


@router.callback_query(SettingsCallback.filter(F.action == ACTION_MAILING_FREQUENCY))
async def handle_mailing_frequency_update(
    callback: CallbackQuery,
    callback_data: SettingsCallback,
) -> None:
    try:
        frequency = MailingFrequency(callback_data.value)
    except ValueError:
        await callback.answer("Неизвестная частота рассылки.", show_alert=True)
        return

    current_settings = await _get_settings_for_telegram_user(callback.from_user.id)
    if current_settings.mailing_frequency == frequency:
        await callback.answer(
            f"Уже выбрано: {_mailing_frequency_label(frequency)}.",
            show_alert=False,
        )
        return

    await _handle_mailing_update(
        callback,
        fields={"mailing_frequency": frequency},
        answer_text=f"Сохранено: {_mailing_frequency_label(frequency)}.",
    )


@router.callback_query(SettingsCallback.filter(F.action == ACTION_MAILING_TIME))
async def handle_mailing_time_update(
    callback: CallbackQuery,
    callback_data: SettingsCallback,
) -> None:
    try:
        mailing_time = _parse_mailing_time(callback_data.value)
    except ValueError:
        await callback.answer("Неизвестное время рассылки.", show_alert=True)
        return

    current_settings = await _get_settings_for_telegram_user(callback.from_user.id)
    if current_settings.mailing_time == mailing_time:
        await callback.answer(f"Уже выбрано: {mailing_time:%H:%M}.", show_alert=False)
        return

    await _handle_mailing_update(
        callback,
        fields={"mailing_time": mailing_time},
        answer_text=f"Сохранено: {mailing_time:%H:%M}.",
    )


@router.callback_query(SettingsCallback.filter(F.action == ACTION_NOTIFICATIONS))
async def handle_notifications_toggle(callback: CallbackQuery) -> None:
    current_settings = await _get_settings_for_telegram_user(callback.from_user.id)
    enabled = not current_settings.notifications_enabled
    try:
        settings = await _update_settings_for_telegram_user(
            callback.from_user.id,
            fields={"notifications_enabled": enabled},
        )
    except InvalidSettingsUpdateError as exc:
        await callback.answer(str(exc), show_alert=True)
        return

    await _edit_settings_message(
        callback,
        text=format_settings(settings),
        reply_markup=build_settings_keyboard(settings),
        answer_text="Уведомления включены." if enabled else "Уведомления выключены.",
    )


@router.callback_query(SettingsCallback.filter(F.action == ACTION_VIEW_REPEAT))
async def handle_view_repeat_update(
    callback: CallbackQuery,
    callback_data: SettingsCallback,
) -> None:
    await _handle_repeat_update(
        callback,
        field_name="view_repeat_days",
        raw_value=callback_data.value,
    )


@router.callback_query(SettingsCallback.filter(F.action == ACTION_DISLIKE_REPEAT))
async def handle_dislike_repeat_update(
    callback: CallbackQuery,
    callback_data: SettingsCallback,
) -> None:
    await _handle_repeat_update(
        callback,
        field_name="dislike_repeat_days",
        raw_value=callback_data.value,
    )


@router.callback_query(SettingsCallback.filter(F.action == ACTION_RESET))
async def handle_reset_history_prompt(callback: CallbackQuery) -> None:
    await _edit_settings_message(
        callback,
        text=format_reset_confirmation(),
        reply_markup=build_reset_history_keyboard(),
    )


@router.callback_query(SettingsCallback.filter(F.action == ACTION_RESET_CONFIRM))
async def handle_reset_history_confirm(callback: CallbackQuery) -> None:
    async with async_session_maker() as session:
        service = SettingsService(session)
        result = await service.reset_history_for_telegram_user(callback.from_user.id)
        settings = await service.get_settings(result.user_id)
        await session.commit()

    await _edit_settings_message(
        callback,
        text=format_history_reset_result(result, settings),
        reply_markup=build_settings_keyboard(settings),
    )


async def _handle_mailing_update(
    callback: CallbackQuery,
    *,
    fields: dict[str, SettingsFieldValue],
    answer_text: str,
) -> None:
    try:
        settings = await _update_settings_for_telegram_user(
            callback.from_user.id,
            fields=fields,
        )
    except InvalidSettingsUpdateError as exc:
        await callback.answer(str(exc), show_alert=True)
        return

    await _edit_settings_message(
        callback,
        text=format_mailing(settings),
        reply_markup=build_mailing_keyboard(settings),
        answer_text=answer_text,
    )


async def _handle_repeat_update(
    callback: CallbackQuery,
    *,
    field_name: str,
    raw_value: str,
) -> None:
    try:
        repeat_days = _parse_repeat_days(raw_value)
    except ValueError:
        await callback.answer("Неизвестная политика повторов.", show_alert=True)
        return

    current_settings = await _get_settings_for_telegram_user(callback.from_user.id)
    current_value = getattr(current_settings, field_name)
    if current_value == repeat_days:
        await callback.answer(f"Уже выбрано: {_repeat_label(repeat_days)}.", show_alert=False)
        return

    try:
        settings = await _update_settings_for_telegram_user(
            callback.from_user.id,
            fields={field_name: repeat_days},
        )
    except InvalidSettingsUpdateError as exc:
        await callback.answer(str(exc), show_alert=True)
        return

    if field_name == "dislike_repeat_days":
        await _edit_settings_message(
            callback,
            text=format_dislike_repeat_policy(settings),
            reply_markup=build_dislike_repeat_keyboard(settings),
            answer_text=f"Сохранено: {_repeat_label(repeat_days)}.",
        )
        return

    await _edit_settings_message(
        callback,
        text=format_view_repeat_policy(settings),
        reply_markup=build_view_repeat_keyboard(settings),
        answer_text=f"Сохранено: {_repeat_label(repeat_days)}.",
    )


async def _get_settings_for_telegram_user(telegram_user_id: int) -> UserSettingsData:
    async with async_session_maker() as session:
        service = SettingsService(session)
        settings = await service.get_settings_for_telegram_user(telegram_user_id)
        await session.commit()
        return settings


async def _update_settings_for_telegram_user(
    telegram_user_id: int,
    *,
    fields: dict[str, SettingsFieldValue],
) -> UserSettingsData:
    async with async_session_maker() as session:
        service = SettingsService(session)
        settings = await service.update_settings_for_telegram_user(
            telegram_user_id=telegram_user_id,
            fields=fields,
        )
        await session.commit()
        return settings


async def _edit_settings_message(
    callback: CallbackQuery,
    *,
    text: str,
    reply_markup: InlineKeyboardMarkup,
    answer_text: str | None = None,
) -> None:
    if not isinstance(callback.message, Message):
        await callback.answer("Сообщение настроек уже недоступно.", show_alert=True)
        return

    try:
        await callback.message.edit_text(text, reply_markup=reply_markup)
    except TelegramBadRequest as exc:
        error_text = str(exc).lower()
        if "message is not modified" in error_text:
            await callback.answer(answer_text or "Уже выбрано.", show_alert=False)
            return
        if "message can't be edited" in error_text:
            await callback.message.answer(text, reply_markup=reply_markup)
            await callback.answer("Открыл новое сообщение настроек.", show_alert=False)
            return
        raise

    if answer_text:
        await callback.answer(answer_text, show_alert=False)
        return
    await callback.answer()


def _parse_repeat_days(raw_value: str) -> int | None:
    if raw_value == REPEAT_NEVER:
        return None
    return int(raw_value)


def _parse_mailing_time(raw_value: str) -> time:
    if len(raw_value) != 4 or not raw_value.isdigit():
        msg = f"Invalid mailing time value: {raw_value}"
        raise ValueError(msg)

    hour = int(raw_value[:2])
    minute = int(raw_value[2:])
    return time(hour=hour, minute=minute)


def _repeat_label(value: int | None) -> str:
    if value is None:
        return "никогда"
    if value == 0:
        return "не исключать"
    return f"{value} дней"


def _mailing_frequency_label(frequency: MailingFrequency) -> str:
    if frequency == MailingFrequency.TWICE_DAILY:
        return "два раза в день"
    if frequency == MailingFrequency.WEEKLY:
        return "раз в неделю"
    return "раз в день"


def _recommendation_mode_label(mode: RecommendationMode) -> str:
    if mode == RecommendationMode.PERSONALIZED:
        return "по лайкам"
    if mode == RecommendationMode.RANDOM:
        return "случайно"
    return "микс"
