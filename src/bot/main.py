from __future__ import annotations

import asyncio
import logging

from aiogram import Bot, Dispatcher
from aiogram.fsm.storage.memory import MemoryStorage

from bot.commands import setup_bot_commands
from bot.dependencies import get_search_service
from bot.handlers.blind import router as blind_router
from bot.handlers.fallback import router as fallback_router
from bot.handlers.feed import router as feed_router
from bot.handlers.preferences import router as preferences_router
from bot.handlers.recommendation import router as recommendation_router
from bot.handlers.search import router as search_router
from bot.handlers.settings import router as settings_router
from bot.handlers.start import router as start_router
from core.config import get_settings
from core.logging import configure_logging

logger = logging.getLogger(__name__)


def _warm_index() -> None:
    try:
        get_search_service().warm_up()
        logger.info("recommendation_index_ready")
    except (OSError, RuntimeError, ValueError):
        logger.exception("Could not warm up the search index")


async def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    if not settings.telegram_bot_token:
        msg = "TELEGRAM_BOT_TOKEN is required to run the bot"
        raise RuntimeError(msg)

    bot = Bot(token=settings.telegram_bot_token)
    dispatcher = Dispatcher(storage=MemoryStorage())
    dispatcher.include_router(start_router)
    dispatcher.include_router(blind_router)
    dispatcher.include_router(search_router)
    dispatcher.include_router(recommendation_router)
    dispatcher.include_router(settings_router)
    dispatcher.include_router(preferences_router)
    dispatcher.include_router(feed_router)
    dispatcher.include_router(fallback_router)

    logger.info("bot_polling_started")
    await bot.delete_webhook(drop_pending_updates=False)
    await setup_bot_commands(bot)
    # A cold scan of a large bind-mounted index can take longer than a Telegram request.
    warmup = None
    if settings.faiss_index_path.is_file() and settings.embedding_joke_ids_path.is_file():
        warmup = asyncio.create_task(asyncio.to_thread(_warm_index))
    try:
        await dispatcher.start_polling(bot)
    finally:
        if warmup is not None:
            warmup.cancel()


def run() -> None:
    asyncio.run(main())


if __name__ == "__main__":
    run()
