from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import numpy as np
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from db.base import Base
from db.models import ContextType, Interaction, InteractionEventType, Joke, User
from ml.embeddings import TextEmbedder
from ml.evaluation import evaluate_recommendation_ranker
from ml.recommendation.features import FEATURE_NAMES
from ml.retrieval import NumpyVectorIndex
from ml.vectors import FloatArray, as_float_matrix, as_float_vector
from services.search import SearchService


class StaticEmbedder:
    @property
    def model_name(self) -> str:
        return "static"

    def encode(self, texts: Sequence[str], *, batch_size: int = 32) -> FloatArray:
        del batch_size
        return as_float_matrix([[1.0, 0.0] for _ in texts])


class DislikedSimilarityRanker:
    def predict(self, features: FloatArray) -> FloatArray:
        disliked_similarity_index = FEATURE_NAMES.index("max_disliked_similarity")
        return as_float_vector(features[:, disliked_similarity_index])


async def test_recommendation_ranker_reorders_baseline_candidates() -> None:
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
            baseline_favorite = Joke(text="baseline-favorite")
            session.add_all([user, train_like, holdout_like, disliked, baseline_favorite])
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
                joke_ids=[
                    train_like.id,
                    holdout_like.id,
                    disliked.id,
                    baseline_favorite.id,
                ],
                embeddings=[
                    [1.0, 0.0],
                    [0.5, 0.5],
                    [0.0, 1.0],
                    [0.9, 0.1],
                ],
            )

            result = await evaluate_recommendation_ranker(
                session=session,
                search_service=search_service,
                ranker=DislikedSimilarityRanker(),
                k=2,
                candidate_count=4,
            )

            assert result.users_evaluated == 1
            assert result.user_results[0].recommended_joke_ids[0] == holdout_like.id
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
