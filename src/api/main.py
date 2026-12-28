from __future__ import annotations

import uvicorn
from fastapi import FastAPI

from api.routes.feedback import router as feedback_router
from api.routes.health import router as health_router
from api.routes.preferences import router as preferences_router
from api.routes.recommendations import router as recommendations_router
from api.routes.search import router as search_router
from api.routes.settings import router as settings_router
from core.config import get_settings
from core.logging import configure_logging


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.app_debug,
    )
    app.include_router(health_router)
    app.include_router(search_router)
    app.include_router(feedback_router)
    app.include_router(preferences_router)
    app.include_router(recommendations_router)
    app.include_router(settings_router)
    return app


app = create_app()


def run() -> None:
    settings = get_settings()
    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.app_env == "local",
    )
