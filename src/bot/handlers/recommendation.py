from __future__ import annotations

from aiogram import F, Router
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import Message

from bot.dependencies import get_recommendation_ranker, get_search_service
from bot.keyboards.feed import build_feed_keyboard
from bot.keyboards.main_menu import RECOMMEND_BUTTON_ALIASES
from bot.presenters.feed import format_feed_page
from db.session import async_session_maker
from ml.embeddings import EmbeddingArtifactError
from ml.retrieval import VectorIndexError
from services.feed import FeedService
from services.recommendation import RecommendationUserNotFoundError

router = Router()


@router.message(Command("recommend"))
@router.message(F.text.in_(RECOMMEND_BUTTON_ALIASES))
async def handle_recommendation_request(message: Message, state: FSMContext) -> None:
    await state.clear()
    if message.from_user is None:
        await message.answer("Не смог определить Telegram-пользователя для рекомендаций.")
        return

    status_message = await message.answer("Подбираю...")

    try:
        async with async_session_maker() as session:
            feed_service = FeedService(
                session=session,
                search_service=get_search_service(),
                recommendation_ranker=get_recommendation_ranker(),
            )
            page = await feed_service.create_recommendation_feed(
                telegram_user_id=message.from_user.id,
            )
            if page is None:
                await session.rollback()
                await status_message.edit_text("Пока нечего рекомендовать.")
                return

            await session.commit()
    except (
        EmbeddingArtifactError,
        FileNotFoundError,
        RecommendationUserNotFoundError,
        RuntimeError,
        ValueError,
        VectorIndexError,
    ) as exc:
        await status_message.edit_text(
            "Персональные рекомендации пока не готовы.\n\n"
            f"Причина: {exc}\n\n"
            "Сначала импортируй датасет, собери embeddings и FAISS index.",
        )
        return

    await status_message.edit_text(
        format_feed_page(page),
        reply_markup=build_feed_keyboard(page),
    )
