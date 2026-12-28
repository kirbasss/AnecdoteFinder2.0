from __future__ import annotations

from pathlib import Path

import pytest

from services.dataset import RawJoke, build_joke_dataset, load_joke_dataset, raw_jokes_from_records
from services.joke_quality import assess_joke_quality


def test_build_joke_dataset_cleans_and_deduplicates() -> None:
    result = build_joke_dataset(
        [
            RawJoke(text="  Joke   about developer\n\nand work  ", source=" test "),
            RawJoke(text="joke about developer and work", source="other"),
            RawJoke(text="   "),
            RawJoke(text="short"),
            RawJoke(text="👇Продолжение"),
        ],
        min_length=10,
    )

    assert [joke.text for joke in result.jokes] == ["Joke about developer\nand work"]
    assert result.jokes[0].source == "test"
    assert result.stats.input_count == 5
    assert result.stats.accepted_count == 1
    assert result.stats.duplicate_count == 1
    assert result.stats.skipped_empty_count == 1
    assert result.stats.skipped_too_short_count == 1
    assert result.stats.skipped_low_quality_count == 1


def test_joke_quality_rejects_service_placeholders() -> None:
    assert not assess_joke_quality("👇Продолжение").is_acceptable
    assert not assess_joke_quality("Попались? 😹😹😹😹").is_acceptable
    assert not assess_joke_quality("Подпишись на наш канал").is_acceptable


def test_detached_dialog_replies_are_source_specific() -> None:
    source = "samedad/txt2_anekdots"
    assert not assess_joke_quality("- Предупреждаю.", source=source).is_acceptable
    assert not assess_joke_quality("- Платьице! - ...", source=source).is_acceptable
    assert not assess_joke_quality("- Вопрос?\n- Ответ.\n-").is_acceptable
    assert not assess_joke_quality("–Plus two or minus two?").is_acceptable
    assert assess_joke_quality("- Привет!").is_acceptable
    assert assess_joke_quality("- Кто там?- Я.").is_acceptable
    assert assess_joke_quality("- Кто там?\n- Я.").is_acceptable


def test_joke_quality_keeps_short_dialog_jokes() -> None:
    result = assess_joke_quality("- О, ужас! Что здесь произошло?!\n- Я.")

    assert result.is_acceptable


def test_load_joke_dataset_from_txt(tmp_path: Path) -> None:
    path = tmp_path / "jokes.txt"
    path.write_text(
        "First joke about work\n\nSecond joke about a developer",
        encoding="utf-8",
    )

    result = load_joke_dataset(path, default_source="txt_fixture")

    assert [joke.source for joke in result.jokes] == ["txt_fixture", "txt_fixture"]
    assert result.stats.accepted_count == 2


def test_load_joke_dataset_from_csv(tmp_path: Path) -> None:
    path = tmp_path / "jokes.csv"
    path.write_text(
        "joke,site\n"
        "\"  First joke about work  \",manual\n"
        "\"Second joke about a developer\",manual\n",
        encoding="utf-8",
    )

    result = load_joke_dataset(
        path,
        text_column="joke",
        source_column="site",
    )

    assert [joke.text for joke in result.jokes] == [
        "First joke about work",
        "Second joke about a developer",
    ]
    assert result.stats.accepted_count == 2


def test_load_joke_dataset_from_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "jokes.jsonl"
    path.write_text(
        '{"text": "First joke about work", "source": "fixture"}\n'
        '{"text": "Second joke about a developer", "source": "fixture"}\n',
        encoding="utf-8",
    )

    result = load_joke_dataset(path)

    assert result.stats.accepted_count == 2
    assert result.jokes[0].source == "fixture"


def test_load_joke_dataset_rejects_unknown_format(tmp_path: Path) -> None:
    path = tmp_path / "jokes.xml"
    path.write_text("<jokes />", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported dataset format"):
        load_joke_dataset(path)


def test_raw_jokes_from_records_extracts_assistant_conversation_text() -> None:
    raw_jokes = raw_jokes_from_records(
        [
            {
                "conversations": [
                    {"from": "human", "value": "Расскажи анекдот"},
                    {"from": "gpt", "value": "Очень смешной тестовый анекдот"},
                ],
                "source": "sharegpt",
            },
        ],
    )

    assert raw_jokes == [
        RawJoke(text="Очень смешной тестовый анекдот", source="sharegpt"),
    ]
