from __future__ import annotations

from aiogram import F, Router
from aiogram.types import CallbackQuery, Message

from bot.callbacks.feed import FeedCallback
from bot.callbacks.feedback import FeedbackCallback
from bot.dependencies import get_recommendation_ranker, get_search_service
from bot.keyboards.feed import (
    ACTION_NEXT,
    ACTION_NOOP,
    ACTION_SHOW,
    ACTION_SIMILAR,
    build_feed_keyboard,
)
from bot.presenters.feed import format_feed_page
from db.models import FeedSessionType
from db.repositories.feeds import FeedRepository
from db.session import async_session_maker
from ml.embeddings import EmbeddingArtifactError
from ml.retrieval import JokeVectorNotFoundError, VectorIndexError
from services.feed import FeedNotFoundError, FeedPage, FeedService
from services.feedback import (
    FeedbackAccessDeniedError,
    FeedbackService,
    InvalidFeedbackError,
)

router = Router()


@router.callback_query(FeedCallback.filter(F.action == ACTION_NOOP))
async def handle_feed_noop(callback: CallbackQuery) -> None:
    await callback.answer()


@router.callback_query(FeedCallback.filter(F.action == ACTION_SHOW))
async def handle_feed_page(callback: CallbackQuery, callback_data: FeedCallback) -> None:
    try:
        async with async_session_maker() as session:
            feed_service = FeedService(session=session)
            page = await feed_service.get_page(
                feed_session_id=callback_data.session_id,
                item_index=callback_data.item_index,
            )
    except FeedNotFoundError as exc:
        await callback.answer(str(exc), show_alert=True)
        return

    message = _callback_message(callback)
    if message is None:
        await callback.answer("Сообщение выдачи уже недоступно.", show_alert=True)
        return

    await message.edit_text(format_feed_page(page), reply_markup=build_feed_keyboard(page))
    await callback.answer()


@router.callback_query(FeedCallback.filter(F.action == ACTION_NEXT))
async def handle_next_feed(callback: CallbackQuery, callback_data: FeedCallback) -> None:
    try:
        async with async_session_maker() as session:
            feed_repository = FeedRepository(session)
            feed_session = await feed_repository.get_session(callback_data.session_id)
            if feed_session is None:
                msg = f"Feed session not found: {callback_data.session_id}"
                raise FeedNotFoundError(msg)

            feed_service = FeedService(
                session=session,
                search_service=(
                    get_search_service()
                    if _next_feed_requires_search(feed_session.type)
                    else None
                ),
                recommendation_ranker=(
                    get_recommendation_ranker()
                    if feed_session.type == FeedSessionType.RECOMMENDATION
                    else None
                ),
            )
            page = await feed_service.create_next_feed(
                telegram_user_id=callback.from_user.id,
                feed_session_id=callback_data.session_id,
            )
            if page is None:
                await session.rollback()
                await callback.answer("Больше результатов нет.", show_alert=False)
                return

            await session.commit()
    except (
        EmbeddingArtifactError,
        FeedNotFoundError,
        FileNotFoundError,
        JokeVectorNotFoundError,
        RuntimeError,
        ValueError,
        VectorIndexError,
    ) as exc:
        await callback.answer(str(exc), show_alert=True)
        return

    await _answer_with_new_feed_message(callback, page)


@router.callback_query(FeedCallback.filter(F.action == ACTION_SIMILAR))
async def handle_similar_feed(callback: CallbackQuery, callback_data: FeedCallback) -> None:
    try:
        async with async_session_maker() as session:
            feed_service = FeedService(
                session=session,
                search_service=get_search_service(),
            )
            page = await feed_service.create_similar_feed_from_page(
                telegram_user_id=callback.from_user.id,
                feed_session_id=callback_data.session_id,
                item_index=callback_data.item_index,
            )
            if page is None:
                await session.rollback()
                await callback.answer("Похожих анекдотов не нашёл.", show_alert=False)
                return

            await session.commit()
    except (
        EmbeddingArtifactError,
        FeedNotFoundError,
        FileNotFoundError,
        JokeVectorNotFoundError,
        RuntimeError,
        ValueError,
        VectorIndexError,
    ) as exc:
        await callback.answer(str(exc), show_alert=True)
        return

    await _answer_with_new_feed_message(callback, page)


@router.callback_query(FeedbackCallback.filter())
async def handle_feedback(
    callback: CallbackQuery,
    callback_data: FeedbackCallback,
) -> None:
    try:
        async with async_session_maker() as session:
            feedback_service = FeedbackService(session)
            page = await feedback_service.set_feedback_for_feed_item(
                telegram_user_id=callback.from_user.id,
                feed_session_id=callback_data.session_id,
                item_index=callback_data.item_index,
                feedback=callback_data.value.removeprefix("CLEAR_"),
                clear=callback_data.value.startswith("CLEAR_"),
            )
            await session.commit()
    except (
        FeedbackAccessDeniedError,
        FeedNotFoundError,
        InvalidFeedbackError,
    ) as exc:
        await callback.answer(str(exc), show_alert=True)
        return

    message = _callback_message(callback)
    if message is None:
        await callback.answer("Сообщение выдачи уже недоступно.", show_alert=True)
        return

    await message.edit_text(format_feed_page(page), reply_markup=build_feed_keyboard(page))
    await callback.answer("Оценка снята" if page.current_feedback is None else "Оценка сохранена")


async def _answer_with_new_feed_message(callback: CallbackQuery, page: FeedPage) -> None:
    message = _callback_message(callback)
    if message is None:
        await callback.answer("Сообщение выдачи уже недоступно.", show_alert=True)
        return

    await message.answer(format_feed_page(page), reply_markup=build_feed_keyboard(page))
    await callback.answer()


def _callback_message(callback: CallbackQuery) -> Message | None:
    if isinstance(callback.message, Message):
        return callback.message
    return None


def _next_feed_requires_search(session_type: FeedSessionType) -> bool:
    return session_type in {
        FeedSessionType.SEARCH,
        FeedSessionType.SIMILAR,
        FeedSessionType.RECOMMENDATION,
        FeedSessionType.COLLECTION_SEARCH,
    }
