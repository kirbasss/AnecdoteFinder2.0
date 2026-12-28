from __future__ import annotations

from datetime import datetime

from db.models import MailingFrequency, RecommendationMode
from services.settings import HistoryResetResult, UserSettingsData


def format_settings(settings: UserSettingsData) -> str:
    notifications = "✅" if settings.notifications_enabled else "❌"
    mailing = "✅" if settings.mailing_enabled else "❌"
    return "\n".join(
        [
            "Настройки",
            "",
            f"Автоматическая рассылка: {mailing}",
            f"Рекомендации: {_recommendation_mode_label(settings.recommendation_mode)}",
            f"Просмотренные: {_repeat_policy_label(settings.view_repeat_days)}",
            f"Не понравившиеся: {_repeat_policy_label(settings.dislike_repeat_days)}",
            f"Уведомления: {notifications}",
        ],
    )


def format_repeat_policy(settings: UserSettingsData) -> str:
    return "\n".join(
        [
            "Повторная выдача",
            "",
            f"Просмотренные: {_repeat_policy_label(settings.view_repeat_days)}",
            f"Не понравившиеся: {_repeat_policy_label(settings.dislike_repeat_days)}",
            "",
            "Выбери, какую группу настроить.",
        ],
    )


def format_view_repeat_policy(settings: UserSettingsData) -> str:
    return "\n".join(
        [
            "Просмотренные",
            "",
            "Через сколько дней можно снова показать уже просмотренный анекдот?",
            f"Сейчас: {_repeat_policy_label(settings.view_repeat_days)}",
        ],
    )


def format_dislike_repeat_policy(settings: UserSettingsData) -> str:
    return "\n".join(
        [
            "Не понравившиеся",
            "",
            "Через сколько дней можно снова показать анекдот с дизлайком?",
            f"Сейчас: {_repeat_policy_label(settings.dislike_repeat_days)}",
        ],
    )


def format_recommendation_mode(settings: UserSettingsData) -> str:
    return "\n".join(
        [
            "Рекомендации",
            "",
            "Как подбирать анекдоты:",
            "",
            "Микс — персональные + немного случайных.",
            "Лайки — только по твоим оценкам.",
            "Случайно — случайные анекдоты.",
            "",
            f"Сейчас: {_recommendation_mode_label(settings.recommendation_mode)}",
        ],
    )


def format_mailing(settings: UserSettingsData) -> str:
    status = "✅" if settings.mailing_enabled else "❌"
    return "\n".join(
        [
            "Автоматическая рассылка",
            "",
            f"Статус: {status}",
            f"Частота: {_mailing_frequency_label(settings.mailing_frequency)}",
            f"Время: {settings.mailing_time:%H:%M}",
            f"Последняя отправка: {_last_mailing_label(settings.last_mailing_sent_at)}",
        ],
    )


def format_reset_confirmation() -> str:
    return "\n".join(
        [
            "Сброс истории",
            "",
            "Будут удалены оценки, просмотры и старые выдачи.",
            "Настройки останутся на месте.",
        ],
    )


def format_history_reset_result(result: HistoryResetResult, settings: UserSettingsData) -> str:
    return "\n".join(
        [
            "История сброшена.",
            f"Удалено событий: {result.deleted_interactions_count}",
            f"Удалено выдач: {result.deleted_feed_sessions_count}",
            "",
            format_settings(settings),
        ],
    )


def _repeat_policy_label(value: int | None) -> str:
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


def _last_mailing_label(value: datetime | None) -> str:
    if value is None:
        return "ещё не было"
    return f"{value:%Y-%m-%d %H:%M}"
