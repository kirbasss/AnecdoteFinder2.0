from __future__ import annotations

import logging

from aiogram import F, Router
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from bot.dependencies import comparison_ranker, get_search_service
from core.config import get_settings
from db.models import BlindTrial, Joke
from db.session import async_session_maker
from services.blind import create_trial, open_trial, result, vote
from services.recommendation import RecommendationServiceError

router = Router()


async def show(
    message: Message, session: AsyncSession, trial: BlindTrial, *, page: int = 0,
) -> None:
    if trial.completed:
        await message.edit_text(result(trial))
        return
    index = len(trial.votes)
    body = await session.scalar(select(Joke.text).where(Joke.id == trial.presentation[index]))
    if body is None:
        raise RecommendationServiceError("Анекдот недоступен. Продолжи через /blind.")
    # Leave room for the counter, even if every code point needs two UTF-16 units.
    pages = [body[i:i + 1950] for i in range(0, len(body), 1950)] or [""]
    page = min(page, len(pages) - 1)
    prefix = f"blind:{trial.id}:{index}:"
    buttons = [
        InlineKeyboardButton(text=label, callback_data=prefix + action)
        for label, action in (("Нравится", "yes"), ("Не нравится", "no"))
    ]
    rows = []
    if len(pages) > 1:
        navigation = [
            InlineKeyboardButton(text=label, callback_data=f"{prefix}page{number}")
            for label, number in (("← Назад", page - 1), ("Дальше →", page + 1))
            if 0 <= number < len(pages)
        ]
        rows.append(navigation)
    rows.append(buttons)
    if index:
        rows.append(
            [InlineKeyboardButton(text="Отменить прошлую оценку", callback_data=prefix + "undo")]
        )
    part = f" · часть {page + 1}/{len(pages)}" if len(pages) > 1 else ""
    await message.edit_text(
        f"Слепой тест · {index + 1}/{len(trial.presentation)}{part}\n\n{pages[page]}",
        reply_markup=InlineKeyboardMarkup(inline_keyboard=rows),
    )


@router.message(Command("blind"))
async def start(message: Message, state: FSMContext) -> None:
    if message.from_user is None:
        return
    await state.clear()
    status = await message.answer("Готовлю слепой тест...")
    try:
        async with async_session_maker() as session:
            trial = await open_trial(session, message.from_user.id)
            if trial is None:
                try:
                    ranker, path = comparison_ranker()
                except FileNotFoundError:
                    ranker, path = None, "no-ranker"
                trial = await create_trial(
                    session,
                    message.from_user.id,
                    get_search_service(),
                    ranker,
                    f"{get_settings().embedding_model}:{path}",
                )
            await session.commit()
            await show(status, session, trial)
    except RecommendationServiceError as exc:
        await status.edit_text(str(exc))
    except (RuntimeError, ValueError, OSError):
        logging.getLogger(__name__).exception("Blind comparison failed")
        await status.edit_text("Не удалось собрать подборки. Попробуй /blind позже.")


@router.callback_query(F.data.regexp(r"^blind:\d+:\d+:(yes|no|undo|page\d{1,4})$"))
async def rate(callback: CallbackQuery) -> None:
    if not isinstance(callback.message, Message) or not callback.data:
        await callback.answer("Продолжи через /blind")
        return
    _, trial_id, index, action = callback.data.split(":")
    async with async_session_maker() as session:
        try:
            trial = await open_trial(session, callback.from_user.id)
        except RecommendationServiceError:
            trial = None
        if trial is None or trial.id != int(trial_id) or len(trial.votes) != int(index):
            await callback.answer("Эта карточка уже закрыта. Продолжи через /blind.")
            return
        if action.startswith("page"):
            await callback.answer()
            await show(callback.message, session, trial, page=int(action[4:]))
            return
        if action == "undo":
            trial.votes = trial.votes[:-1]
        else:
            vote(session, trial, action == "yes")
        await session.commit()
        await callback.answer()
        await show(callback.message, session, trial)
