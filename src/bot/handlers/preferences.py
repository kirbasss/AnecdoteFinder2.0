from __future__ import annotations

from aiogram import F, Router
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message

from bot.callbacks.feed import FeedCallback
from bot.callbacks.preferences import PreferenceCallback
from bot.dependencies import get_search_service
from bot.keyboards.feed import (
    ACTION_COLLECTION_SEARCH,
    build_feed_keyboard,
    build_preferences_menu_keyboard,
)
from bot.keyboards.main_menu import PREFERENCES_BUTTON_ALIASES, build_main_menu
from bot.presenters.feed import format_feed_page
from bot.states.preferences import PreferenceSearchStates
from db.models import FeedSessionType, InteractionEventType
from db.session import async_session_maker
from ml.embeddings import EmbeddingArtifactError
from ml.retrieval import VectorIndexError
from services.feed import FeedNotFoundError, FeedService
from services.preferences import (
    InvalidCollectionFeedbackError,
    PreferenceUserNotFoundError,
)

router = Router()

COLLECTION_LIKED = "liked"
COLLECTION_DISLIKED = "disliked"
STATE_FEEDBACK_KEY = "collection_feedback"


@router.message(Command("my"))
@router.message(F.text.in_(PREFERENCES_BUTTON_ALIASES))
async def show_preferences_menu(message: Message, state: FSMContext) -> None:
    await state.clear()
    await message.answer(
        "Мои анекдоты",
        reply_markup=build_preferences_menu_keyboard(),
    )
    await message.answer("Главное меню", reply_markup=build_main_menu())


@router.callback_query(PreferenceCallback.filter())
async def handle_preference_collection(
    callback: CallbackQuery,
    callback_data: PreferenceCallback,
) -> None:
    feedback = _feedback_for_collection(callback_data.collection)
    if feedback is None:
        await callback.answer("Неизвестная коллекция.", show_alert=True)
        return

    try:
        async with async_session_maker() as session:
            feed_service = FeedService(session=session)
            page = await feed_service.create_preference_feed(
                telegram_user_id=callback.from_user.id,
                feedback=feedback,
            )
            if page is None:
                await session.rollback()
                await callback.answer(_empty_collection_text(feedback), show_alert=True)
                return

            await session.commit()
    except (InvalidCollectionFeedbackError, PreferenceUserNotFoundError) as exc:
        await callback.answer(str(exc), show_alert=True)
        return

    message = callback.message
    if not isinstance(message, Message):
        await callback.answer("Сообщение уже недоступно.", show_alert=True)
        return

    await message.answer(format_feed_page(page), reply_markup=build_feed_keyboard(page))
    await callback.answer()


@router.callback_query(FeedCallback.filter(F.action == ACTION_COLLECTION_SEARCH))
async def ask_collection_search_query(
    callback: CallbackQuery,
    callback_data: FeedCallback,
    state: FSMContext,
) -> None:
    try:
        async with async_session_maker() as session:
            feed_service = FeedService(session=session)
            page = await feed_service.get_page(
                feed_session_id=callback_data.session_id,
                item_index=callback_data.item_index,
                record_view=False,
            )
    except FeedNotFoundError as exc:
        await callback.answer(str(exc), show_alert=True)
        return

    feedback = _feedback_for_feed_page(page.session_type, page.collection_feedback)
    if feedback is None:
        await callback.answer("Для этой выдачи поиск по коллекции недоступен.", show_alert=True)
        return

    await state.set_state(PreferenceSearchStates.waiting_for_query)
    await state.update_data({STATE_FEEDBACK_KEY: feedback.value})

    message = callback.message
    if isinstance(message, Message):
        await message.answer(_collection_search_prompt(feedback))
    await callback.answer()


@router.message(PreferenceSearchStates.waiting_for_query)
async def handle_collection_search_query(message: Message, state: FSMContext) -> None:
    query = (message.text or "").strip()
    if not query:
        await message.answer("Напиши запрос текстом, и я поищу внутри коллекции.")
        return
    if message.from_user is None:
        await message.answer("Не смог определить Telegram-пользователя для создания выдачи.")
        return

    state_data = await state.get_data()
    feedback_value = state_data.get(STATE_FEEDBACK_KEY)
    feedback = _parse_feedback_value(feedback_value)
    if feedback is None:
        await state.clear()
        await message.answer("Не понял, в какой коллекции искать. Открой «Мои анекдоты» ещё раз.")
        return

    await state.clear()
    status_message = await message.answer("Ищу в коллекции...")

    try:
        async with async_session_maker() as session:
            feed_service = FeedService(
                session=session,
                search_service=get_search_service(),
            )
            page = await feed_service.create_collection_search_feed(
                telegram_user_id=message.from_user.id,
                feedback=feedback,
                query=query,
            )
            if page is None:
                await session.rollback()
                await status_message.edit_text("В этой коллекции ничего не нашёл.")
                return

            await session.commit()
    except (
        EmbeddingArtifactError,
        FileNotFoundError,
        InvalidCollectionFeedbackError,
        PreferenceUserNotFoundError,
        RuntimeError,
        ValueError,
        VectorIndexError,
    ) as exc:
        await status_message.edit_text(
            "Поиск внутри коллекции пока не готов.\n\n"
            f"Причина: {exc}\n\n"
            "Сначала импортируй датасет, собери embeddings и FAISS index.",
        )
        return

    await status_message.edit_text(
        format_feed_page(page),
        reply_markup=build_feed_keyboard(page),
    )


def _feedback_for_collection(collection: str) -> InteractionEventType | None:
    if collection == COLLECTION_LIKED:
        return InteractionEventType.LIKE
    if collection == COLLECTION_DISLIKED:
        return InteractionEventType.DISLIKE
    return None


def _feedback_for_feed_page(
    session_type: FeedSessionType,
    collection_feedback: InteractionEventType | None,
) -> InteractionEventType | None:
    if session_type == FeedSessionType.LIKED:
        return InteractionEventType.LIKE
    if session_type == FeedSessionType.DISLIKED:
        return InteractionEventType.DISLIKE
    return collection_feedback


def _parse_feedback_value(value: object) -> InteractionEventType | None:
    if not isinstance(value, str):
        return None
    try:
        feedback = InteractionEventType(value)
    except ValueError:
        return None
    if feedback in {InteractionEventType.LIKE, InteractionEventType.DISLIKE}:
        return feedback
    return None


def _empty_collection_text(feedback: InteractionEventType) -> str:
    if feedback == InteractionEventType.DISLIKE:
        return "В не понравившихся пока пусто."
    return "В понравившихся пока пусто."


def _collection_search_prompt(feedback: InteractionEventType) -> str:
    if feedback == InteractionEventType.DISLIKE:
        return "Напиши, что найти среди не понравившихся."
    return "Напиши, что найти среди понравившихся."
