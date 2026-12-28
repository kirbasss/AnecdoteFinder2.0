from __future__ import annotations

from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from db.base import Base
from db.models import Joke
from training.clean_jokes import CleanJokesOptions, clean_jokes, parse_args


async def test_clean_jokes_deactivates_low_quality_jokes(tmp_path: Path) -> None:
    database_url = f"sqlite+aiosqlite:///{(tmp_path / 'jokes.db').as_posix()}"
    engine = create_async_engine(database_url)
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        async with session_maker() as session:
            good = Joke(text="- Почему программист молчит?\n- Он компилирует ответ.")
            placeholder = Joke(text="👇Продолжение")
            teaser = Joke(text="Попались? 😹😹😹")
            session.add_all([good, placeholder, teaser])
            await session.commit()

        summary = await clean_jokes(
            CleanJokesOptions(
                database_url=database_url,
                batch_size=1,
                limit=None,
                sample_limit=5,
                dry_run=False,
            ),
        )

        async with session_maker() as session:
            jokes = list(await session.scalars(select(Joke).order_by(Joke.id)))

        assert summary.scanned_count == 3
        assert summary.matched_count == 2
        assert summary.deactivated_count == 2
        assert len(summary.samples) == 2
        assert [joke.is_active for joke in jokes] == [True, False, False]
    finally:
        await engine.dispose()


def test_parse_clean_jokes_args() -> None:
    options = parse_args(
        [
            "--database-url",
            "sqlite+aiosqlite:///fixture.db",
            "--batch-size",
            "50",
            "--limit",
            "100",
            "--sample-limit",
            "3",
            "--dry-run",
        ],
    )

    assert options.database_url == "sqlite+aiosqlite:///fixture.db"
    assert options.batch_size == 50
    assert options.limit == 100
    assert options.sample_limit == 3
    assert options.dry_run is True
