from __future__ import annotations

from typing import cast

from fastapi import APIRouter, HTTPException, status

from api.schemas.settings import (
    HistoryResetResponse,
    UserSettingsPatchRequest,
    UserSettingsResponse,
)
from db.repositories.settings import SettingsFieldValue
from db.session import async_session_maker
from services.settings import (
    HistoryResetResult,
    InvalidSettingsUpdateError,
    SettingsService,
    SettingsUserNotFoundError,
    UserSettingsData,
)

router = APIRouter(tags=["settings"])


@router.get("/users/{user_id}/settings", response_model=UserSettingsResponse)
async def get_user_settings(user_id: int) -> UserSettingsResponse:
    try:
        async with async_session_maker() as session:
            service = SettingsService(session)
            settings = await service.get_settings(user_id)
    except SettingsUserNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return _settings_response(settings)


@router.patch("/users/{user_id}/settings", response_model=UserSettingsResponse)
async def patch_user_settings(
    user_id: int,
    request: UserSettingsPatchRequest,
) -> UserSettingsResponse:
    fields = _patch_fields(request)
    try:
        async with async_session_maker() as session:
            service = SettingsService(session)
            settings = await service.update_settings(user_id=user_id, fields=fields)
            await session.commit()
    except SettingsUserNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except InvalidSettingsUpdateError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return _settings_response(settings)


@router.post("/users/{user_id}/history/reset", response_model=HistoryResetResponse)
async def reset_user_history(user_id: int) -> HistoryResetResponse:
    try:
        async with async_session_maker() as session:
            service = SettingsService(session)
            result = await service.reset_history(user_id)
            await session.commit()
    except SettingsUserNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return _history_reset_response(result)


def _patch_fields(request: UserSettingsPatchRequest) -> dict[str, SettingsFieldValue]:
    return cast(dict[str, SettingsFieldValue], request.model_dump(exclude_unset=True))


def _settings_response(settings: UserSettingsData) -> UserSettingsResponse:
    return UserSettingsResponse(
        user_id=settings.user_id,
        mailing_enabled=settings.mailing_enabled,
        mailing_frequency=settings.mailing_frequency,
        mailing_time=settings.mailing_time,
        last_mailing_sent_at=settings.last_mailing_sent_at,
        recommendation_mode=settings.recommendation_mode,
        view_repeat_days=settings.view_repeat_days,
        dislike_repeat_days=settings.dislike_repeat_days,
        notifications_enabled=settings.notifications_enabled,
    )


def _history_reset_response(result: HistoryResetResult) -> HistoryResetResponse:
    return HistoryResetResponse(
        user_id=result.user_id,
        deleted_interactions_count=result.deleted_interactions_count,
        deleted_feed_sessions_count=result.deleted_feed_sessions_count,
    )
