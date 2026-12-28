from __future__ import annotations

from aiogram import Router
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.types import Message

from bot.keyboards.main_menu import build_main_menu

router = Router()


@router.message(CommandStart())
@router.message(Command("help"))
async def handle_start(message: Message, state: FSMContext) -> None:
    await state.clear()
    await message.answer(
        "AnecdoteFinder\n\n"
        "Ищи анекдоты по смыслу, получай персональные рекомендации "
        "и оценивай понравившиеся.",
        reply_markup=build_main_menu(),
    )
