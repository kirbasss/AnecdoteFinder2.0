from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from core.config import get_settings
from db.repositories.jokes import JokeCreate, JokeImportResult, JokeRepository
from db.session import create_engine, create_session_maker
from ml.datasets.huggingface import load_huggingface_jokes
from services.dataset import DatasetBuildResult, build_joke_dataset, load_joke_dataset


@dataclass(frozen=True)
class BuildDatasetOptions:
    input_path: Path | None
    hf_dataset: str | None
    hf_split: str
    hf_config: str | None
    hf_revision: str | None
    hf_data_file: str | None
    conversation_column: str
    limit: int | None
    text_column: str
    source_column: str
    source: str | None
    min_length: int
    max_length: int
    quality_filter: bool
    database_url: str | None
    dry_run: bool


@dataclass(frozen=True)
class ImportSummary:
    dataset_result: DatasetBuildResult
    database_result: JokeImportResult | None
    dry_run: bool


def parse_args(argv: Sequence[str] | None = None) -> BuildDatasetOptions:
    parser = argparse.ArgumentParser(description="Import anecdote dataset into PostgreSQL.")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--input", dest="input_path", type=Path)
    source_group.add_argument("--hf-dataset", dest="hf_dataset")
    parser.add_argument("--hf-split", default="train")
    parser.add_argument("--hf-config", default=None)
    parser.add_argument("--hf-revision", default=None)
    parser.add_argument("--hf-data-file", default=None)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--source-column", default="source")
    parser.add_argument("--conversation-column", default="conversations")
    parser.add_argument("--source", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-length", default=10, type=int)
    parser.add_argument("--max-length", default=5000, type=int)
    parser.add_argument("--no-quality-filter", action="store_true")
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--dry-run", action="store_true")
    namespace = parser.parse_args(argv)

    return BuildDatasetOptions(
        input_path=namespace.input_path,
        hf_dataset=namespace.hf_dataset,
        hf_split=namespace.hf_split,
        hf_config=namespace.hf_config,
        hf_revision=namespace.hf_revision,
        hf_data_file=namespace.hf_data_file,
        conversation_column=namespace.conversation_column,
        limit=namespace.limit,
        text_column=namespace.text_column,
        source_column=namespace.source_column,
        source=namespace.source,
        min_length=namespace.min_length,
        max_length=namespace.max_length,
        quality_filter=not namespace.no_quality_filter,
        database_url=namespace.database_url,
        dry_run=namespace.dry_run,
    )


async def import_dataset(options: BuildDatasetOptions) -> ImportSummary:
    dataset_result = _load_dataset_for_options(options)

    if options.dry_run:
        return ImportSummary(
            dataset_result=dataset_result,
            database_result=None,
            dry_run=True,
        )

    settings = get_settings()
    database_url = options.database_url or settings.database_url
    engine = create_engine(database_url)
    session_maker = create_session_maker(engine)

    try:
        async with session_maker() as session:
            repository = JokeRepository(session)
            database_result = await repository.add_many_missing(
                [
                    JokeCreate(text=joke.text, source=joke.source)
                    for joke in dataset_result.jokes
                ],
            )
            await session.commit()
    finally:
        await engine.dispose()

    return ImportSummary(
        dataset_result=dataset_result,
        database_result=database_result,
        dry_run=False,
    )


def _load_dataset_for_options(options: BuildDatasetOptions) -> DatasetBuildResult:
    if options.input_path is not None:
        source = options.source or options.input_path.stem
        return load_joke_dataset(
            options.input_path,
            text_column=options.text_column,
            source_column=options.source_column,
            default_source=source,
            min_length=options.min_length,
            max_length=options.max_length,
            quality_filter=options.quality_filter,
        )

    if options.hf_dataset is None:
        msg = "Either input_path or hf_dataset must be provided"
        raise ValueError(msg)

    raw_jokes = load_huggingface_jokes(
        dataset_name=options.hf_dataset,
        split=options.hf_split,
        config_name=options.hf_config,
        revision=options.hf_revision,
        data_file=options.hf_data_file,
        text_column=options.text_column,
        source_column=options.source_column,
        conversation_column=options.conversation_column,
        default_source=options.source or options.hf_dataset,
        limit=options.limit,
    )
    return build_joke_dataset(
        raw_jokes,
        min_length=options.min_length,
        max_length=options.max_length,
        quality_filter=options.quality_filter,
    )


def format_summary(summary: ImportSummary) -> str:
    stats = summary.dataset_result.stats
    lines = [
        "Dataset import summary",
        f"input_count={stats.input_count}",
        f"accepted_count={stats.accepted_count}",
        f"duplicate_count={stats.duplicate_count}",
        f"skipped_empty_count={stats.skipped_empty_count}",
        f"skipped_too_short_count={stats.skipped_too_short_count}",
        f"skipped_too_long_count={stats.skipped_too_long_count}",
        f"skipped_low_quality_count={stats.skipped_low_quality_count}",
    ]

    if summary.database_result is None:
        lines.append("database=skipped")
    else:
        lines.extend(
            [
                f"requested_count={summary.database_result.requested_count}",
                f"inserted_count={summary.database_result.inserted_count}",
                f"skipped_existing_count={summary.database_result.skipped_existing_count}",
            ],
        )

    if summary.dry_run:
        lines.append("dry_run=true")

    return "\n".join(lines)


async def run(options: BuildDatasetOptions) -> ImportSummary:
    summary = await import_dataset(options)
    print(format_summary(summary))
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    options = parse_args(argv)
    asyncio.run(run(options))


if __name__ == "__main__":
    main()
