from __future__ import annotations

from aiogram import F, Router
from aiogram.fsm.context import FSMContext
from aiogram.types import Message

from bot.handlers.search import handle_search_query
from bot.keyboards.main_menu import build_main_menu

router = Router()


@router.message(F.text)
async def handle_unknown_text(message: Message, state: FSMContext) -> None:
    if not (message.text or "").startswith("/"):
        await handle_search_query(message, state)
        return
    await message.answer(
        "Не знаю такой команды. Напиши текст для поиска или выбери действие в меню.",
        reply_markup=build_main_menu(),
    )
