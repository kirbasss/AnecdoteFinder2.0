from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from core.config import get_settings
from db.models import Joke
from db.repositories.jokes import JokeRepository
from db.session import create_engine, create_session_maker

DEFAULT_EXPORT_PATH = Path("exports/jokes.jsonl")


@dataclass(frozen=True)
class ExportJokesOptions:
    output_path: Path
    page_size: int
    limit: int | None
    database_url: str | None


@dataclass(frozen=True)
class ExportJokesSummary:
    joke_count: int
    output_path: Path


def parse_args(argv: Sequence[str] | None = None) -> ExportJokesOptions:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Export active jokes from PostgreSQL to JSONL.")
    parser.add_argument(
        "--output",
        dest="output_path",
        type=Path,
        default=settings.artifacts_dir / DEFAULT_EXPORT_PATH,
    )
    parser.add_argument("--page-size", type=int, default=5000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--database-url", default=None)
    namespace = parser.parse_args(argv)

    return ExportJokesOptions(
        output_path=namespace.output_path,
        page_size=namespace.page_size,
        limit=namespace.limit,
        database_url=namespace.database_url,
    )


async def export_jokes(options: ExportJokesOptions) -> ExportJokesSummary:
    if options.page_size <= 0:
        msg = "Page size must be positive"
        raise ValueError(msg)

    settings = get_settings()
    database_url = options.database_url or settings.database_url
    engine = create_engine(database_url)
    session_maker = create_session_maker(engine)

    try:
        joke_count = await _write_jokes_jsonl(
            session_maker,
            output_path=options.output_path,
            page_size=options.page_size,
            limit=options.limit,
        )
    finally:
        await engine.dispose()

    return ExportJokesSummary(joke_count=joke_count, output_path=options.output_path)


async def _write_jokes_jsonl(
    session_maker: async_sessionmaker[AsyncSession],
    *,
    output_path: Path,
    page_size: int,
    limit: int | None,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joke_count = 0
    offset = 0

    with output_path.open("w", encoding="utf-8", newline="\n") as file:
        async with session_maker() as session:
            repository = JokeRepository(session)
            while limit is None or joke_count < limit:
                remaining = None if limit is None else limit - joke_count
                current_limit = page_size if remaining is None else min(page_size, remaining)
                if current_limit <= 0:
                    break

                jokes = await repository.list_active(limit=current_limit, offset=offset)
                if not jokes:
                    break

                for joke in jokes:
                    file.write(_jsonl_row(joke) + "\n")
                joke_count += len(jokes)
                offset += len(jokes)

    return joke_count


def _jsonl_row(joke: Joke) -> str:
    return json.dumps(
        {
            "id": joke.id,
            "text": joke.text,
        },
        ensure_ascii=False,
    )


def format_summary(summary: ExportJokesSummary) -> str:
    return "\n".join(
        [
            "Joke export summary",
            f"joke_count={summary.joke_count}",
            f"output_path={summary.output_path}",
        ],
    )


async def run(options: ExportJokesOptions) -> ExportJokesSummary:
    summary = await export_jokes(options)
    print(format_summary(summary))
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    options = parse_args(argv)
    asyncio.run(run(options))


if __name__ == "__main__":
    main()
