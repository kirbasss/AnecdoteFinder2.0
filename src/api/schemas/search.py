from __future__ import annotations

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    user_id: int | None = Field(default=None, gt=0)
    query: str = Field(min_length=1)
    limit: int = Field(default=10, ge=1, le=100)


class SimilarRequest(BaseModel):
    joke_id: int = Field(gt=0)
    limit: int = Field(default=10, ge=1, le=100)


class SearchHitResponse(BaseModel):
    joke_id: int
    score: float
    rank: int


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHitResponse]


class SimilarResponse(BaseModel):
    joke_id: int
    hits: list[SearchHitResponse]
