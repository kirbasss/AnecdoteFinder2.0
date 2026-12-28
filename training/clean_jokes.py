from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import select

from core.config import get_settings
from db.models import Joke
from db.session import create_engine, create_session_maker
from services.joke_quality import assess_joke_quality


@dataclass(frozen=True)
class CleanJokesOptions:
    database_url: str | None
    batch_size: int
    limit: int | None
    sample_limit: int
    dry_run: bool


@dataclass(frozen=True)
class LowQualityJokeSample:
    joke_id: int
    reason: str
    text_preview: str


@dataclass(frozen=True)
class CleanJokesSummary:
    scanned_count: int
    matched_count: int
    deactivated_count: int
    reason_counts: dict[str, int]
    samples: list[LowQualityJokeSample]
    dry_run: bool


def parse_args(argv: Sequence[str] | None = None) -> CleanJokesOptions:
    parser = argparse.ArgumentParser(description="Deactivate low-quality active jokes.")
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample-limit", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    namespace = parser.parse_args(argv)

    return CleanJokesOptions(
        database_url=namespace.database_url,
        batch_size=namespace.batch_size,
        limit=namespace.limit,
        sample_limit=namespace.sample_limit,
        dry_run=namespace.dry_run,
    )


async def clean_jokes(options: CleanJokesOptions) -> CleanJokesSummary:
    if options.batch_size <= 0:
        msg = "Batch size must be positive"
        raise ValueError(msg)
    if options.limit is not None and options.limit < 0:
        msg = "Limit must be non-negative"
        raise ValueError(msg)
    if options.sample_limit < 0:
        msg = "Sample limit must be non-negative"
        raise ValueError(msg)

    settings = get_settings()
    engine = create_engine(options.database_url or settings.database_url)
    session_maker = create_session_maker(engine)

    scanned_count = 0
    matched_count = 0
    deactivated_count = 0
    reason_counts: Counter[str] = Counter()
    samples: list[LowQualityJokeSample] = []

    try:
        async with session_maker() as session:
            last_id = 0
            while options.limit is None or scanned_count < options.limit:
                remaining = None if options.limit is None else options.limit - scanned_count
                batch_limit = (
                    options.batch_size if remaining is None else min(options.batch_size, remaining)
                )
                if batch_limit <= 0:
                    break

                jokes = list(
                    await session.scalars(
                        select(Joke)
                        .where(
                            Joke.id > last_id,
                            Joke.is_active.is_(True),
                        )
                        .order_by(Joke.id)
                        .limit(batch_limit),
                    ),
                )
                if not jokes:
                    break

                for joke in jokes:
                    last_id = joke.id
                    scanned_count += 1

                    assessment = assess_joke_quality(joke.text, source=joke.source)
                    if assessment.is_acceptable:
                        continue

                    reason = assessment.reason or "low_quality"
                    matched_count += 1
                    reason_counts[reason] += 1
                    if len(samples) < options.sample_limit:
                        samples.append(
                            LowQualityJokeSample(
                                joke_id=joke.id,
                                reason=reason,
                                text_preview=_preview_text(joke.text),
                            ),
                        )

                    if not options.dry_run:
                        joke.is_active = False
                        deactivated_count += 1

                if not options.dry_run:
                    await session.commit()
    finally:
        await engine.dispose()

    return CleanJokesSummary(
        scanned_count=scanned_count,
        matched_count=matched_count,
        deactivated_count=deactivated_count,
        reason_counts=dict(sorted(reason_counts.items())),
        samples=samples,
        dry_run=options.dry_run,
    )


def format_summary(summary: CleanJokesSummary) -> str:
    lines = [
        "Joke cleanup summary",
        f"scanned_count={summary.scanned_count}",
        f"matched_count={summary.matched_count}",
        f"deactivated_count={summary.deactivated_count}",
        f"dry_run={str(summary.dry_run).lower()}",
    ]

    for reason, count in summary.reason_counts.items():
        lines.append(f"reason[{reason}]={count}")

    for sample in summary.samples:
        lines.append(
            f"sample id={sample.joke_id} reason={sample.reason} text={sample.text_preview}",
        )

    return "\n".join(lines)


async def run(options: CleanJokesOptions) -> CleanJokesSummary:
    summary = await clean_jokes(options)
    print(format_summary(summary))
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    options = parse_args(argv)
    asyncio.run(run(options))


def _preview_text(text: str) -> str:
    return " ".join(text.split())[:160]


if __name__ == "__main__":
    main()
