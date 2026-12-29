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
        "Привет! Про что тебе рассказать анекдот?\n\n"
        "Напиши тему своими словами, например «про кота на удалёнке».\n\n"
        "Смешно? Жми «Нравится». Мимо? «Не нравится». "
        "Я учту твои оценки в разделе «Рекомендации».",
        reply_markup=build_main_menu(),
    )
