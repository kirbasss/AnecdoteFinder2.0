from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, status

from api.routes.search import _get_search_service_or_503
from api.schemas.preferences import (
    CollectionSearchHitResponse,
    CollectionSearchRequest,
    CollectionSearchResponse,
    PreferenceCollectionResponse,
    PreferenceJokeResponse,
)
from db.models import InteractionEventType
from db.session import async_session_maker
from services.preferences import (
    InvalidCollectionFeedbackError,
    PreferencesService,
    PreferenceUserNotFoundError,
)

router = APIRouter(tags=["preferences"])


@router.get("/users/{user_id}/liked", response_model=PreferenceCollectionResponse)
async def get_liked_jokes(
    user_id: int,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> PreferenceCollectionResponse:
    return await _get_collection(
        user_id=user_id,
        feedback=InteractionEventType.LIKE,
        limit=limit,
        offset=offset,
    )


@router.get("/users/{user_id}/disliked", response_model=PreferenceCollectionResponse)
async def get_disliked_jokes(
    user_id: int,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> PreferenceCollectionResponse:
    return await _get_collection(
        user_id=user_id,
        feedback=InteractionEventType.DISLIKE,
        limit=limit,
        offset=offset,
    )


@router.post("/users/{user_id}/liked/search", response_model=CollectionSearchResponse)
async def search_liked_jokes(
    user_id: int,
    request: CollectionSearchRequest,
) -> CollectionSearchResponse:
    return await _search_collection(
        user_id=user_id,
        feedback=InteractionEventType.LIKE,
        request=request,
    )


@router.post("/users/{user_id}/disliked/search", response_model=CollectionSearchResponse)
async def search_disliked_jokes(
    user_id: int,
    request: CollectionSearchRequest,
) -> CollectionSearchResponse:
    return await _search_collection(
        user_id=user_id,
        feedback=InteractionEventType.DISLIKE,
        request=request,
    )


async def _get_collection(
    *,
    user_id: int,
    feedback: InteractionEventType,
    limit: int,
    offset: int,
) -> PreferenceCollectionResponse:
    try:
        async with async_session_maker() as session:
            service = PreferencesService(session)
            result = await service.get_collection(
                user_id=user_id,
                feedback=feedback,
                limit=limit,
                offset=offset,
            )
    except PreferenceUserNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return PreferenceCollectionResponse(
        user_id=result.user_id,
        total_count=result.total_count,
        jokes=[
            PreferenceJokeResponse(id=joke.id, text=joke.text, source=joke.source)
            for joke in result.jokes
        ],
    )


async def _search_collection(
    *,
    user_id: int,
    feedback: InteractionEventType,
    request: CollectionSearchRequest,
) -> CollectionSearchResponse:
    search_service = _get_search_service_or_503()
    try:
        async with async_session_maker() as session:
            service = PreferencesService(session)
            joke_ids = await service.list_joke_ids(user_id=user_id, feedback=feedback)
            hits = await service.search_collection_hits(
                user_id=user_id,
                feedback=feedback,
                query=request.query,
                search_service=search_service,
                limit=request.limit,
                offset=request.offset,
            )
    except (InvalidCollectionFeedbackError, PreferenceUserNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return CollectionSearchResponse(
        user_id=user_id,
        query=request.query,
        total_collection_count=len(joke_ids),
        hits=[
            CollectionSearchHitResponse(
                joke_id=hit.joke_id,
                score=hit.score,
                rank=hit.rank,
            )
            for hit in hits
        ],
    )
