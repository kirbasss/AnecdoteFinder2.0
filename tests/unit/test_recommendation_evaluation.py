from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import numpy as np
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from db.base import Base
from db.models import ContextType, Interaction, InteractionEventType, Joke, User
from ml.embeddings import TextEmbedder
from ml.evaluation import evaluate_recommendation_baseline
from ml.evaluation.recommendation import _diverse_seeds, _merge_candidates
from ml.retrieval import NumpyVectorIndex, SearchHit
from ml.vectors import FloatArray, as_float_matrix
from services.search import SearchService


class StaticEmbedder:
    @property
    def model_name(self) -> str:
        return "static"

    def encode(self, texts: Sequence[str], *, batch_size: int = 32) -> FloatArray:
        del batch_size
        return as_float_matrix([[1.0, 0.0] for _ in texts])


async def test_recommendation_evaluation_uses_leave_one_like_out() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        async with session_maker() as session:
            user = User(telegram_user_id=123)
            train_like = Joke(text="train-like")
            holdout_like = Joke(text="holdout-like")
            disliked = Joke(text="disliked")
            other = Joke(text="other")
            session.add_all([user, train_like, holdout_like, disliked, other])
            await session.flush()

            now = datetime(2026, 9, 3, 12, 0, tzinfo=UTC)
            session.add_all(
                [
                    _interaction(
                        user_id=user.id,
                        joke_id=train_like.id,
                        event_type=InteractionEventType.LIKE,
                        created_at=now - timedelta(days=2),
                    ),
                    _interaction(
                        user_id=user.id,
                        joke_id=holdout_like.id,
                        event_type=InteractionEventType.LIKE,
                        created_at=now,
                    ),
                    _interaction(
                        user_id=user.id,
                        joke_id=disliked.id,
                        event_type=InteractionEventType.DISLIKE,
                        created_at=now - timedelta(days=1),
                    ),
                ],
            )
            await session.flush()

            search_service = _search_service(
                joke_ids=[train_like.id, holdout_like.id, disliked.id, other.id],
                embeddings=[
                    [1.0, 0.0],
                    [0.95, 0.05],
                    [0.0, 1.0],
                    [0.2, 0.8],
                ],
            )

            result = await evaluate_recommendation_baseline(
                session=session,
                search_service=search_service,
                k=2,
                candidate_count=4,
            )

            assert result.users_evaluated == 1
            assert result.users_skipped == 0
            assert result.user_results[0].relevant_joke_ids == [holdout_like.id]
            assert result.user_results[0].recommended_joke_ids[0] == holdout_like.id
            assert np.isclose(result.metrics.recall_at_k, 1.0)
            assert np.isclose(result.metrics.mrr, 1.0)
    finally:
        await engine.dispose()


def _interaction(
    *,
    user_id: int,
    joke_id: int,
    event_type: InteractionEventType,
    created_at: datetime,
) -> Interaction:
    return Interaction(
        user_id=user_id,
        joke_id=joke_id,
        event_type=event_type,
        context_type=ContextType.SEARCH,
        created_at=created_at,
        updated_at=created_at,
    )


def _search_service(*, joke_ids: list[int], embeddings: list[list[float]]) -> SearchService:
    embedder: TextEmbedder = StaticEmbedder()
    index = NumpyVectorIndex(
        embeddings=as_float_matrix(embeddings),
        joke_ids=joke_ids,
    )
    return SearchService(embedder=embedder, index=index)


def test_diverse_seeds_and_mixed_candidates() -> None:
    vectors = [as_float_matrix([[x, y]])[0] for x, y in [(1, 0), (1, 0), (0, 1)]]
    seeds = _diverse_seeds(vectors, 2)
    assert np.array_equal(seeds[1], vectors[2])
    hits = [SearchHit(joke_id=i, score=1.0, rank=i) for i in range(1, 8)]
    merged = _merge_candidates(hits, [[hits[0], hits[5]], [hits[6]]], 4)
    # The first seed repeats id 1, so the second seed supplies id 7 first.
    assert [hit.joke_id for hit in merged] == [1, 2, 7, 6]
    assert [hit.rank for hit in merged] == [1, 2, 3, 4]
