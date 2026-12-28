from __future__ import annotations

import asyncio
import logging

from aiogram import Bot

from bot.keyboards.feed import build_feed_keyboard
from bot.presenters.feed import format_feed_page
from core.config import get_settings
from core.logging import configure_logging
from db.session import async_session_maker
from ml.inference import (
    create_recommendation_ranker_from_artifacts,
    create_search_service_from_artifacts,
)
from services.feed import FeedPage
from services.mailing import MailingService

logger = logging.getLogger(__name__)


class TelegramMailingSender:
    def __init__(self, bot: Bot) -> None:
        self._bot = bot

    async def send_recommendation(self, telegram_user_id: int, page: FeedPage) -> None:
        await self._bot.send_message(
            chat_id=telegram_user_id,
            text=format_feed_page(page),
            reply_markup=build_feed_keyboard(page),
        )


async def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    if not settings.telegram_bot_token:
        msg = "TELEGRAM_BOT_TOKEN is required to run the mailing worker"
        raise RuntimeError(msg)

    search_service = create_search_service_from_artifacts(settings)
    recommendation_ranker = create_recommendation_ranker_from_artifacts(settings)
    bot = Bot(token=settings.telegram_bot_token)
    sender = TelegramMailingSender(bot)

    logger.info("mailing_worker_started")
    try:
        while True:
            async with async_session_maker() as session:
                service = MailingService(
                    session=session,
                    search_service=search_service,
                    sender=sender,
                    recommendation_ranker=recommendation_ranker,
                    batch_size=settings.mailing_worker_batch_size,
                )
                result = await service.send_due_recommendations()
                await session.commit()

            if result.sent_count:
                logger.info(
                    "mailing_sent",
                    extra={
                        "checked_count": result.checked_count,
                        "due_count": result.due_count,
                        "sent_count": result.sent_count,
                        "skipped_count": result.skipped_count,
                    },
                )

            await asyncio.sleep(settings.mailing_worker_interval_seconds)
    finally:
        await bot.session.close()


def run() -> None:
    asyncio.run(main())


if __name__ == "__main__":
    run()
