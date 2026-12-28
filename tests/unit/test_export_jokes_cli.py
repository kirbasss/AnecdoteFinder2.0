from __future__ import annotations

from pathlib import Path

from training.export_jokes import ExportJokesSummary, format_summary, parse_args


def test_export_jokes_parse_args() -> None:
    options = parse_args(
        [
            "--output",
            "D:/AnecdoteFinder/artifacts/exports/sample.jsonl",
            "--page-size",
            "100",
            "--limit",
            "10",
        ],
    )

    assert options.output_path == Path("D:/AnecdoteFinder/artifacts/exports/sample.jsonl")
    assert options.page_size == 100
    assert options.limit == 10


def test_export_jokes_format_summary() -> None:
    summary = format_summary(
        ExportJokesSummary(
            joke_count=10,
            output_path=Path("exports/jokes.jsonl"),
        ),
    )

    assert "joke_count=10" in summary
    assert "output_path=exports" in summary
