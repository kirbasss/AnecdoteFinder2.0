from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from api.main import create_app
from api.routes import settings as settings_routes
from db.base import Base
from db.models import User


async def test_settings_api_gets_and_patches_user_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        monkeypatch.setattr(settings_routes, "async_session_maker", session_maker)

        async with session_maker() as session:
            user = User(telegram_user_id=123)
            session.add(user)
            await session.commit()
            user_id = user.id

        transport = ASGITransport(app=create_app())
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            get_response = await client.get(f"/users/{user_id}/settings")
            patch_response = await client.patch(
                f"/users/{user_id}/settings",
                json={
                    "mailing_enabled": True,
                    "mailing_frequency": "TWICE_DAILY",
                    "mailing_time": "12:00",
                    "recommendation_mode": "RANDOM",
                    "notifications_enabled": False,
                    "view_repeat_days": None,
                    "dislike_repeat_days": 30,
                },
            )

        assert get_response.status_code == 200
        assert get_response.json()["view_repeat_days"] == 90
        assert get_response.json()["recommendation_mode"] == "MIXED"
        assert get_response.json()["last_mailing_sent_at"] is None
        assert patch_response.status_code == 200
        assert patch_response.json()["mailing_enabled"] is True
        assert patch_response.json()["mailing_frequency"] == "TWICE_DAILY"
        assert patch_response.json()["mailing_time"] == "12:00:00"
        assert patch_response.json()["recommendation_mode"] == "RANDOM"
        assert patch_response.json()["notifications_enabled"] is False
        assert patch_response.json()["view_repeat_days"] is None
        assert patch_response.json()["dislike_repeat_days"] == 30
    finally:
        await engine.dispose()
