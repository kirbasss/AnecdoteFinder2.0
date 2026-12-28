from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from db.models import InteractionEventType

FeedbackValue = Literal["LIKE", "DISLIKE"]


class FeedbackRequest(BaseModel):
    user_id: int = Field(gt=0)
    joke_id: int = Field(gt=0)
    feedback: FeedbackValue


class FeedbackResponse(BaseModel):
    user_id: int
    joke_id: int
    feedback: InteractionEventType
