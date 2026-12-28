from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from api.schemas.feedback import FeedbackRequest, FeedbackResponse
from db.models import InteractionEventType
from db.session import async_session_maker
from services.feedback import (
    FeedbackService,
    InvalidFeedbackError,
    JokeNotFoundError,
    UserNotFoundError,
)

router = APIRouter(tags=["feedback"])


@router.post("/feedback", response_model=FeedbackResponse)
async def set_feedback(request: FeedbackRequest) -> FeedbackResponse:
    try:
        async with async_session_maker() as session:
            service = FeedbackService(session)
            result = await service.set_feedback(
                user_id=request.user_id,
                joke_id=request.joke_id,
                feedback=InteractionEventType(request.feedback),
            )
            await session.commit()
    except (JokeNotFoundError, UserNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except InvalidFeedbackError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    return FeedbackResponse(
        user_id=result.user_id,
        joke_id=result.joke_id,
        feedback=result.feedback,
    )
