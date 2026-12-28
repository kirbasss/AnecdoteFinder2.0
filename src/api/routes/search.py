from __future__ import annotations

from functools import lru_cache

from fastapi import APIRouter, HTTPException, Query, status

from api.schemas.search import (
    SearchHitResponse,
    SearchRequest,
    SearchResponse,
    SimilarRequest,
    SimilarResponse,
)
from db.session import async_session_maker
from ml.embeddings import EmbeddingArtifactError
from ml.inference import create_search_service_from_artifacts
from ml.retrieval import JokeVectorNotFoundError, SearchHit, VectorIndexError
from services.search import SearchService
from services.search_results import collect_active_hits

router = APIRouter(tags=["search"])


@router.post("/search", response_model=SearchResponse)
async def search_jokes(request: SearchRequest) -> SearchResponse:
    service = _get_search_service_or_503()

    async def fetch_hits(limit: int, offset: int) -> list[SearchHit]:
        return await service.search_hits(request.query, limit=limit, offset=offset)

    async with async_session_maker() as session:
        hits = await collect_active_hits(
            session=session,
            fetch_hits=fetch_hits,
            limit=request.limit,
        )
    return SearchResponse(
        query=request.query,
        hits=[
            SearchHitResponse(joke_id=hit.joke_id, score=hit.score, rank=hit.rank)
            for hit in hits
        ],
    )


@router.post("/similar", response_model=SimilarResponse)
async def similar_jokes(request: SimilarRequest) -> SimilarResponse:
    return await _find_similar_jokes(joke_id=request.joke_id, limit=request.limit)


@router.get("/jokes/{joke_id}/similar", response_model=SimilarResponse)
async def get_similar_jokes(
    joke_id: int,
    limit: int = Query(default=10, ge=1, le=100),
) -> SimilarResponse:
    return await _find_similar_jokes(joke_id=joke_id, limit=limit)


async def _find_similar_jokes(*, joke_id: int, limit: int) -> SimilarResponse:
    service = _get_search_service_or_503()
    try:
        async def fetch_hits(fetch_limit: int, offset: int) -> list[SearchHit]:
            return await service.similar_hits(joke_id, limit=fetch_limit, offset=offset)

        async with async_session_maker() as session:
            hits = await collect_active_hits(
                session=session,
                fetch_hits=fetch_hits,
                limit=limit,
            )
    except JokeVectorNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return SimilarResponse(
        joke_id=joke_id,
        hits=[
            SearchHitResponse(joke_id=hit.joke_id, score=hit.score, rank=hit.rank)
            for hit in hits
        ],
    )


def _get_search_service_or_503() -> SearchService:
    try:
        return get_search_service()
    except (
        EmbeddingArtifactError,
        FileNotFoundError,
        RuntimeError,
        VectorIndexError,
        ValueError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@lru_cache
def get_search_service() -> SearchService:
    return create_search_service_from_artifacts()
