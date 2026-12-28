from __future__ import annotations

from fastapi import APIRouter

from api.schemas.health import HealthResponse
from core.config import get_settings

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        components={"api": "ok"},
    )

