from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from core.config import configure_ml_environment, get_settings
from db.models import Joke
from db.repositories.jokes import JokeRepository
from db.session import create_engine, create_session_maker
from ml.embeddings import TextEmbedder, build_text_embedder, save_embedding_artifacts


@dataclass(frozen=True)
class BuildEmbeddingsOptions:
    output_path: Path
    joke_ids_path: Path
    model_name: str
    backend: str
    hashing_dimension: int
    batch_size: int
    page_size: int
    limit: int | None
    database_url: str | None


@dataclass(frozen=True)
class BuildEmbeddingsSummary:
    joke_count: int
    embedding_dim: int
    model_name: str
    output_path: Path
    joke_ids_path: Path


def parse_args(argv: Sequence[str] | None = None) -> BuildEmbeddingsOptions:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Build joke embedding matrix from PostgreSQL.")
    parser.add_argument("--output", dest="output_path", type=Path, default=settings.embeddings_path)
    parser.add_argument(
        "--joke-ids-output",
        dest="joke_ids_path",
        type=Path,
        default=settings.embedding_joke_ids_path,
    )
    parser.add_argument("--model", dest="model_name", default=settings.embedding_model)
    parser.add_argument(
        "--backend",
        choices=["sentence-transformers", "hashing"],
        default="sentence-transformers",
    )
    parser.add_argument("--hashing-dim", dest="hashing_dimension", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--page-size", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--database-url", default=None)
    namespace = parser.parse_args(argv)

    return BuildEmbeddingsOptions(
        output_path=namespace.output_path,
        joke_ids_path=namespace.joke_ids_path,
        model_name=namespace.model_name,
        backend=namespace.backend,
        hashing_dimension=namespace.hashing_dimension,
        batch_size=namespace.batch_size,
        page_size=namespace.page_size,
        limit=namespace.limit,
        database_url=namespace.database_url,
    )


async def build_embeddings(
    options: BuildEmbeddingsOptions,
    *,
    embedder: TextEmbedder | None = None,
) -> BuildEmbeddingsSummary:
    if options.batch_size <= 0:
        msg = "Batch size must be positive"
        raise ValueError(msg)
    if options.page_size <= 0:
        msg = "Page size must be positive"
        raise ValueError(msg)

    settings = get_settings()
    configure_ml_environment(settings)
    database_url = options.database_url or settings.database_url
    engine = create_engine(database_url)
    session_maker = create_session_maker(engine)

    try:
        jokes = await _load_active_jokes(
            session_maker,
            page_size=options.page_size,
            limit=options.limit,
        )
    finally:
        await engine.dispose()

    if not jokes:
        msg = "No active jokes found. Import a dataset before building embeddings."
        raise RuntimeError(msg)

    resolved_embedder = embedder or build_text_embedder(
        model_name=options.model_name,
        token=settings.hf_token,
        backend=options.backend,
        hashing_dimension=options.hashing_dimension,
    )

    embeddings = resolved_embedder.encode(
        [joke.text for joke in jokes],
        batch_size=options.batch_size,
    )
    joke_ids = [joke.id for joke in jokes]

    save_embedding_artifacts(
        embeddings=embeddings,
        joke_ids=joke_ids,
        embeddings_path=options.output_path,
        joke_ids_path=options.joke_ids_path,
    )

    return BuildEmbeddingsSummary(
        joke_count=len(joke_ids),
        embedding_dim=int(embeddings.shape[1]),
        model_name=resolved_embedder.model_name,
        output_path=options.output_path,
        joke_ids_path=options.joke_ids_path,
    )


def format_summary(summary: BuildEmbeddingsSummary) -> str:
    return "\n".join(
        [
            "Embeddings build summary",
            f"joke_count={summary.joke_count}",
            f"embedding_dim={summary.embedding_dim}",
            f"model_name={summary.model_name}",
            f"output_path={summary.output_path}",
            f"joke_ids_path={summary.joke_ids_path}",
        ],
    )


async def _load_active_jokes(
    session_maker: async_sessionmaker[AsyncSession],
    *,
    page_size: int,
    limit: int | None,
) -> list[Joke]:
    jokes: list[Joke] = []
    offset = 0

    async with session_maker() as session:
        repository = JokeRepository(session)
        while limit is None or len(jokes) < limit:
            remaining = None if limit is None else limit - len(jokes)
            current_limit = page_size if remaining is None else min(page_size, remaining)
            if current_limit <= 0:
                break

            batch = await repository.list_active(limit=current_limit, offset=offset)
            if not batch:
                break

            jokes.extend(batch)
            offset += len(batch)

    return jokes


async def run(options: BuildEmbeddingsOptions) -> BuildEmbeddingsSummary:
    summary = await build_embeddings(options)
    print(format_summary(summary))
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    options = parse_args(argv)
    asyncio.run(run(options))


if __name__ == "__main__":
    main()
