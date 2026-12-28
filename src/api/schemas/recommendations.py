from __future__ import annotations

from pydantic import BaseModel


class RecommendationHitResponse(BaseModel):
    joke_id: int
    score: float
    rank: int


class RecommendationResponse(BaseModel):
    user_id: int
    hits: list[RecommendationHitResponse]
