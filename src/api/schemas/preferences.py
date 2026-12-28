from __future__ import annotations

from pydantic import BaseModel, Field


class PreferenceJokeResponse(BaseModel):
    id: int
    text: str
    source: str | None


class PreferenceCollectionResponse(BaseModel):
    user_id: int
    total_count: int
    jokes: list[PreferenceJokeResponse]


class CollectionSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    limit: int = Field(default=10, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class CollectionSearchHitResponse(BaseModel):
    joke_id: int
    score: float
    rank: int


class CollectionSearchResponse(BaseModel):
    user_id: int
    query: str
    total_collection_count: int
    hits: list[CollectionSearchHitResponse]

