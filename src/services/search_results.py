from __future__ import annotations

from collections.abc import Awaitable, Callable

from sqlalchemy.ext.asyncio import AsyncSession

from db.repositories.jokes import JokeRepository
from ml.retrieval import SearchHit

DEFAULT_CANDIDATE_MULTIPLIER = 5

SearchHitFetcher = Callable[[int, int], Awaitable[list[SearchHit]]]


async def collect_active_hits(
    *,
    session: AsyncSession,
    fetch_hits: SearchHitFetcher,
    limit: int,
    offset: int = 0,
    candidate_multiplier: int = DEFAULT_CANDIDATE_MULTIPLIER,
) -> list[SearchHit]:
    if limit <= 0:
        return []
    if offset < 0:
        msg = "Search offset must be non-negative"
        raise ValueError(msg)

    fetch_size = max(limit, limit * candidate_multiplier)
    current_offset = offset
    active_hits: list[SearchHit] = []
    seen_joke_ids: set[int] = set()

    while len(active_hits) < limit:
        hits = await fetch_hits(fetch_size, current_offset)
        if not hits:
            break

        for hit in await filter_active_hits(session=session, hits=hits):
            if hit.joke_id in seen_joke_ids:
                continue
            seen_joke_ids.add(hit.joke_id)
            active_hits.append(hit)
            if len(active_hits) == limit:
                break

        if len(hits) < fetch_size:
            break

        next_offset = hits[-1].rank
        if next_offset <= current_offset:
            break
        current_offset = next_offset

    return active_hits


async def filter_active_hits(*, session: AsyncSession, hits: list[SearchHit]) -> list[SearchHit]:
    active_joke_ids = await JokeRepository(session).get_active_ids([hit.joke_id for hit in hits])
    return [hit for hit in hits if hit.joke_id in active_joke_ids]
