from __future__ import annotations

from aiogram import F, Router
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import Message
from sqlalchemy.ext.asyncio import AsyncSession

from bot.dependencies import get_search_service
from bot.keyboards.feed import build_feed_keyboard
from bot.keyboards.main_menu import SEARCH_BUTTON_ALIASES, build_main_menu
from bot.presenters.feed import format_feed_page
from bot.states.search import SearchStates
from db.session import async_session_maker
from ml.embeddings import EmbeddingArtifactError
from ml.retrieval import VectorIndexError
from services.feed import FeedPage, FeedService

router = Router()


@router.message(Command("search"))
@router.message(F.text.in_(SEARCH_BUTTON_ALIASES))
async def ask_search_query(message: Message, state: FSMContext) -> None:
    await state.set_state(SearchStates.waiting_for_query)
    await message.answer(
        "Напиши, какой анекдот хочешь найти.\n\n"
        "Например:\n"
        "«про программиста и начальника»\n"
        "«чёрный юмор про работу»\n"
        "«что-нибудь про отношения»",
        reply_markup=build_main_menu(),
    )


async def handle_search_query(message: Message, state: FSMContext) -> None:
    query = (message.text or "").strip()
    if not query:
        await message.answer("Напиши запрос текстом, и я поищу по смыслу.")
        return

    if message.from_user is None:
        await message.answer("Не смог определить Telegram-пользователя для создания выдачи.")
        return

    await state.clear()
    status_message = await message.answer("Ищу...")

    try:
        async with async_session_maker() as session:
            page = await _create_search_page(
                session=session,
                telegram_user_id=message.from_user.id,
                query=query,
            )
            if page is None:
                await session.rollback()
                await status_message.edit_text("Ничего не нашёл. Попробуй другой запрос.")
                return

            await session.commit()

        await status_message.edit_text(
            format_feed_page(page),
            reply_markup=build_feed_keyboard(page),
        )
    except (
        EmbeddingArtifactError,
        FileNotFoundError,
        RuntimeError,
        ValueError,
        VectorIndexError,
    ) as exc:
        await status_message.edit_text(
            "Поиск пока не готов.\n\n"
            f"Причина: {exc}\n\n"
            "Сначала импортируй датасет, собери embeddings и FAISS index.",
        )


async def _create_search_page(
    *,
    session: AsyncSession,
    telegram_user_id: int,
    query: str,
) -> FeedPage | None:
    feed_service = FeedService(
        session=session,
        search_service=get_search_service(),
    )
    return await feed_service.create_search_feed(
        telegram_user_id=telegram_user_id,
        query=query,
    )
