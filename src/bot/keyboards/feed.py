from __future__ import annotations

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from bot.callbacks.feed import FeedCallback
from bot.callbacks.feedback import FeedbackCallback
from bot.callbacks.preferences import PreferenceCallback
from db.models import FeedSessionType, InteractionEventType
from services.feed import FeedPage

ACTION_NOOP = "noop"
ACTION_SHOW = "show"
ACTION_NEXT = "next"
ACTION_SIMILAR = "similar"
ACTION_COLLECTION_SEARCH = "collection_search"
FEEDBACK_LIKE = "LIKE"
FEEDBACK_DISLIKE = "DISLIKE"


def build_feed_keyboard(page: FeedPage) -> InlineKeyboardMarkup:
    previous_index = max(page.item_index - 1, 0)
    next_index = min(page.item_index + 1, page.item_count - 1)
    next_action = ACTION_SHOW if page.can_go_next else ACTION_NOOP
    next_text = "➡️"
    next_callback_item_index = next_index
    if not page.can_go_next and page.can_load_next:
        next_action = ACTION_NEXT
        next_text = "Следующие 10"
        next_callback_item_index = page.item_index
    rows: list[list[InlineKeyboardButton]] = []

    if _show_feedback_controls(page):
        rows.append(
            [
                InlineKeyboardButton(
                    text=_feedback_button_text(
                        label="Нравится",
                        is_active=page.current_feedback == InteractionEventType.LIKE,
                    ),
                    callback_data=FeedbackCallback(
                        value="CLEAR_LIKE"
                        if page.current_feedback == InteractionEventType.LIKE
                        else FEEDBACK_LIKE,
                        session_id=page.session_id,
                        item_index=page.item_index,
                    ).pack(),
                ),
                InlineKeyboardButton(
                    text=_feedback_button_text(
                        label="Не нравится",
                        is_active=page.current_feedback == InteractionEventType.DISLIKE,
                    ),
                    callback_data=FeedbackCallback(
                        value="CLEAR_DISLIKE"
                        if page.current_feedback == InteractionEventType.DISLIKE
                        else FEEDBACK_DISLIKE,
                        session_id=page.session_id,
                        item_index=page.item_index,
                    ).pack(),
                ),
            ],
        )

    rows.append(
        [
            InlineKeyboardButton(
                text="⬅️",
                callback_data=FeedCallback(
                    action=ACTION_SHOW if page.can_go_previous else ACTION_NOOP,
                    session_id=page.session_id,
                    item_index=previous_index,
                ).pack(),
            ),
            InlineKeyboardButton(
                text=f"{page.display_position} / {page.display_count}",
                callback_data=FeedCallback(
                    action=ACTION_NOOP,
                    session_id=page.session_id,
                    item_index=page.item_index,
                ).pack(),
            ),
            InlineKeyboardButton(
                text=next_text,
                callback_data=FeedCallback(
                    action=next_action,
                    session_id=page.session_id,
                    item_index=next_callback_item_index,
                ).pack(),
            ),
        ],
    )

    if _show_similar_control(page):
        rows.append(
            [
                InlineKeyboardButton(
                    text="Похожие",
                    callback_data=FeedCallback(
                        action=ACTION_SIMILAR,
                        session_id=page.session_id,
                        item_index=page.item_index,
                    ).pack(),
                ),
            ],
        )

    if _show_collection_search_control(page):
        rows.append(
            [
                InlineKeyboardButton(
                    text=_collection_search_text(page),
                    callback_data=FeedCallback(
                        action=ACTION_COLLECTION_SEARCH,
                        session_id=page.session_id,
                        item_index=page.item_index,
                    ).pack(),
                ),
            ],
        )

    if not _show_feedback_controls(page) and page.current_feedback is not None:
        rows.append(
            [
                InlineKeyboardButton(
                    text="Снять оценку",
                    callback_data=FeedbackCallback(
                        value=f"CLEAR_{page.current_feedback.value}",
                        session_id=page.session_id,
                        item_index=page.item_index,
                    ).pack(),
                ),
            ],
        )

    return InlineKeyboardMarkup(inline_keyboard=rows)


def build_preferences_menu_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Понравившиеся",
                    callback_data=PreferenceCallback(collection="liked").pack(),
                ),
            ],
            [
                InlineKeyboardButton(
                    text="Не понравившиеся",
                    callback_data=PreferenceCallback(collection="disliked").pack(),
                ),
            ],
        ],
    )


def _feedback_button_text(*, label: str, is_active: bool) -> str:
    return f"{label} ✅" if is_active else label


def _show_feedback_controls(page: FeedPage) -> bool:
    return page.session_type in {
        FeedSessionType.SEARCH,
        FeedSessionType.SIMILAR,
        FeedSessionType.RECOMMENDATION,
    }


def _show_similar_control(page: FeedPage) -> bool:
    return page.session_type in {
        FeedSessionType.SEARCH,
        FeedSessionType.SIMILAR,
        FeedSessionType.RECOMMENDATION,
    }


def _show_collection_search_control(page: FeedPage) -> bool:
    return page.session_type in {FeedSessionType.LIKED, FeedSessionType.DISLIKED}


def _collection_search_text(page: FeedPage) -> str:
    if page.session_type == FeedSessionType.DISLIKED:
        return "Искать среди не понравившихся"
    return "Искать среди понравившихся"
