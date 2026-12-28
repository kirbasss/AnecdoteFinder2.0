from __future__ import annotations

from aiogram import Bot
from aiogram.types import BotCommand, MenuButtonCommands

BOT_COMMANDS: tuple[BotCommand, ...] = (
    BotCommand(command="start", description="Открыть меню"),
    BotCommand(command="help", description="Что умеет бот"),
    BotCommand(command="search", description="Найти анекдот по смыслу"),
    BotCommand(command="recommend", description="Рекомендации"),
    BotCommand(command="blind", description="Слепое сравнение рекомендаций"),
    BotCommand(command="my", description="Мои анекдоты"),
    BotCommand(command="settings", description="Настройки"),
)


async def setup_bot_commands(bot: Bot) -> None:
    await bot.set_my_commands(list(BOT_COMMANDS))
    await bot.set_chat_menu_button(menu_button=MenuButtonCommands())
