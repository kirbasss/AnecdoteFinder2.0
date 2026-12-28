from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Query, status

from api.routes.search import _get_search_service_or_503
from api.schemas.recommendations import (
    RecommendationHitResponse,
    RecommendationResponse,
)
from db.session import async_session_maker
from ml.inference import create_recommendation_ranker_from_artifacts
from services.recommendation import RecommendationService, RecommendationUserNotFoundError

if TYPE_CHECKING:
    from ml.recommendation.ranker import LightGbmRecommendationRanker

router = APIRouter(tags=["recommendations"])


@router.get("/users/{user_id}/recommendations", response_model=RecommendationResponse)
async def get_recommendations(
    user_id: int,
    limit: int = Query(default=10, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> RecommendationResponse:
    search_service = _get_search_service_or_503()
    try:
        async with async_session_maker() as session:
            service = RecommendationService(
                session,
                ranker=_get_recommendation_ranker_or_503(),
            )
            hits = await service.recommend_hits(
                user_id=user_id,
                search_service=search_service,
                limit=limit,
                offset=offset,
            )
    except RecommendationUserNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return RecommendationResponse(
        user_id=user_id,
        hits=[
            RecommendationHitResponse(
                joke_id=hit.joke_id,
                score=hit.score,
                rank=hit.rank,
            )
            for hit in hits
        ],
    )


def _get_recommendation_ranker_or_503() -> LightGbmRecommendationRanker | None:
    try:
        return get_recommendation_ranker()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@lru_cache
def get_recommendation_ranker() -> LightGbmRecommendationRanker | None:
    return create_recommendation_ranker_from_artifacts()
