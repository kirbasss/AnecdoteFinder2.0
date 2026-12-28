from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from core.text import normalize_text_key
from db.models import Joke


@dataclass(frozen=True)
class JokeCreate:
    text: str
    source: str | None = None


@dataclass(frozen=True)
class JokeImportResult:
    requested_count: int
    inserted_count: int
    skipped_existing_count: int


class JokeRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get(self, joke_id: int) -> Joke | None:
        return await self._session.get(Joke, joke_id)

    async def count(self) -> int:
        result = await self._session.scalar(select(func.count()).select_from(Joke))
        return int(result or 0)

    async def count_active(self) -> int:
        result = await self._session.scalar(
            select(func.count()).select_from(Joke).where(Joke.is_active.is_(True)),
        )
        return int(result or 0)

    async def get_many_by_ids(self, joke_ids: Sequence[int]) -> list[Joke]:
        if not joke_ids:
            return []

        result = await self._session.scalars(select(Joke).where(Joke.id.in_(joke_ids)))
        jokes_by_id = {joke.id: joke for joke in result}
        return [jokes_by_id[joke_id] for joke_id in joke_ids if joke_id in jokes_by_id]

    async def get_active_ids(self, joke_ids: Sequence[int]) -> set[int]:
        if not joke_ids:
            return set()

        result = await self._session.scalars(
            select(Joke.id).where(
                Joke.id.in_(joke_ids),
                Joke.is_active.is_(True),
            ),
        )
        return set(result)

    async def list_active(self, limit: int = 100, offset: int = 0) -> list[Joke]:
        result = await self._session.scalars(
            select(Joke)
            .where(Joke.is_active.is_(True))
            .order_by(Joke.id)
            .limit(limit)
            .offset(offset),
        )
        return list(result)

    async def list_random_active(
        self,
        *,
        limit: int = 100,
        excluded_ids: Sequence[int] | None = None,
    ) -> list[Joke]:
        statement = select(Joke).where(Joke.is_active.is_(True))
        if excluded_ids:
            statement = statement.where(Joke.id.not_in(excluded_ids))

        result = await self._session.scalars(
            statement.order_by(func.random()).limit(limit),
        )
        return list(result)

    async def add_many_missing(self, jokes: Sequence[JokeCreate]) -> JokeImportResult:
        if not jokes:
            return JokeImportResult(
                requested_count=0,
                inserted_count=0,
                skipped_existing_count=0,
            )

        existing_texts = await self._session.scalars(select(Joke.text))
        existing_keys = {normalize_text_key(text) for text in existing_texts}

        new_jokes: list[Joke] = []
        skipped_existing_count = 0
        for joke in jokes:
            text_key = normalize_text_key(joke.text)
            if text_key in existing_keys:
                skipped_existing_count += 1
                continue

            existing_keys.add(text_key)
            new_jokes.append(Joke(text=joke.text, source=joke.source))

        self._session.add_all(new_jokes)
        await self._session.flush()

        return JokeImportResult(
            requested_count=len(jokes),
            inserted_count=len(new_jokes),
            skipped_existing_count=skipped_existing_count,
        )
