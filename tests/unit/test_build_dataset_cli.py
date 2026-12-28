from __future__ import annotations

from pathlib import Path

import pytest

from services.dataset import RawJoke
from training.build_dataset import BuildDatasetOptions, import_dataset, parse_args


@pytest.mark.asyncio
async def test_import_dataset_dry_run_does_not_touch_database(tmp_path: Path) -> None:
    path = tmp_path / "jokes.txt"
    path.write_text("First joke about work", encoding="utf-8")

    summary = await import_dataset(
        BuildDatasetOptions(
            input_path=path,
            hf_dataset=None,
            hf_split="train",
            hf_config=None,
            hf_revision=None,
            hf_data_file=None,
            conversation_column="conversations",
            limit=None,
            text_column="text",
            source_column="source",
            source="fixture",
            min_length=10,
            max_length=5000,
            quality_filter=True,
            database_url="postgresql+asyncpg://should:not@be-used:5432/test",
            dry_run=True,
        ),
    )

    assert summary.dry_run is True
    assert summary.database_result is None
    assert summary.dataset_result.stats.accepted_count == 1


@pytest.mark.asyncio
async def test_import_huggingface_dataset_dry_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_load_huggingface_jokes(**kwargs: object) -> list[RawJoke]:
        assert kwargs["dataset_name"] == "IgorVolochay/russian_jokes"
        assert kwargs["limit"] == 2
        return [
            RawJoke(text="First imported joke", source="hf"),
            RawJoke(text="Second imported joke", source="hf"),
        ]

    monkeypatch.setattr(
        "training.build_dataset.load_huggingface_jokes",
        fake_load_huggingface_jokes,
    )

    summary = await import_dataset(
        BuildDatasetOptions(
            input_path=None,
            hf_dataset="IgorVolochay/russian_jokes",
            hf_split="train",
            hf_config=None,
            hf_revision=None,
            hf_data_file=None,
            conversation_column="conversations",
            limit=2,
            text_column="text",
            source_column="source",
            source=None,
            min_length=10,
            max_length=5000,
            quality_filter=True,
            database_url="postgresql+asyncpg://should:not@be-used:5432/test",
            dry_run=True,
        ),
    )

    assert summary.dry_run is True
    assert summary.dataset_result.stats.accepted_count == 2


def test_parse_huggingface_dataset_args() -> None:
    options = parse_args(
        [
            "--hf-dataset",
            "IgorVolochay/russian_jokes",
            "--limit",
            "100",
            "--hf-data-file",
            "dataset.json",
        "--source",
        "hf-jokes",
        "--no-quality-filter",
        "--dry-run",
        ],
    )

    assert options.input_path is None
    assert options.hf_dataset == "IgorVolochay/russian_jokes"
    assert options.hf_split == "train"
    assert options.hf_data_file == "dataset.json"
    assert options.limit == 100
    assert options.source == "hf-jokes"
    assert options.quality_filter is False
    assert options.dry_run is True
