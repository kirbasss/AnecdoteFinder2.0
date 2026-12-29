from unittest.mock import AsyncMock

from aiogram.types import Message
from sqlalchemy.ext.asyncio import AsyncSession

from bot.handlers.blind import show
from db.models import BlindTrial


async def test_blind_pages_show_complete_text_without_changing_votes() -> None:
    message = AsyncMock(spec=Message)
    message.edit_text = AsyncMock()
    session = AsyncMock(spec=AsyncSession)
    body = "Шутка " * 800
    session.scalar.return_value = body
    trial = BlindTrial(id=7, presentation=[1, 2], votes=[True], completed=False)
    pieces = []
    for page in range(3):
        await show(message, session, trial, page=page)
        call = message.edit_text.await_args
        rendered = call.args[0]
        assert len(rendered) <= 4096
        assert "2/2" in rendered
        pieces.append(rendered.split("\n\n", 1)[1])
        keys = call.kwargs["reply_markup"].inline_keyboard
        if page < 2:
            assert keys[0][-1].callback_data == f"blind:7:1:page{page + 1}"
        if page:
            assert keys[0][0].callback_data == f"blind:7:1:page{page - 1}"
    assert "".join(pieces) == body
    assert trial.votes == [True]
