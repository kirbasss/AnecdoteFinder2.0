from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("pydantic_settings")

from core.config import Settings, configure_ml_environment, get_settings


def test_settings_load_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APP_NAME", raising=False)
    get_settings.cache_clear()

    settings = get_settings()

    assert settings.app_name == "AnecdoteFinder"
    assert settings.api_port == 8000

    get_settings.cache_clear()


def test_settings_artifacts_dir_rewrites_default_artifact_paths() -> None:
    artifacts_dir = Path("D:/AnecdoteFinder/artifacts")

    settings = Settings(artifacts_dir=artifacts_dir)

    assert settings.embeddings_path == artifacts_dir / "embeddings" / "jokes.npy"
    assert settings.embedding_joke_ids_path == artifacts_dir / "embeddings" / "joke_ids.json"
    assert settings.faiss_index_path == artifacts_dir / "faiss" / "jokes.index"
    assert (
        settings.recommendation_evaluation_report_path
        == artifacts_dir / "evaluation" / "recommendation_report.json"
    )
    assert (
        settings.embedding_comparison_report_path
        == artifacts_dir / "evaluation" / "embedding_comparison_report.json"
    )
    assert settings.ranker_artifact_path == artifacts_dir / "ranker" / "lightgbm"
    assert settings.ranker_report_path == artifacts_dir / "evaluation" / "ranker_report.json"
    assert settings.recommendation_ranker_enabled is False


def test_settings_artifacts_dir_preserves_explicit_artifact_path() -> None:
    explicit_embeddings_path = Path("D:/custom/jokes.npy")

    settings = Settings(
        artifacts_dir=Path("D:/AnecdoteFinder/artifacts"),
        embeddings_path=explicit_embeddings_path,
    )

    assert settings.embeddings_path == explicit_embeddings_path


def test_configure_ml_environment_sets_cache_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    hf_home = Path("D:/ml-cache/huggingface")
    sentence_transformers_home = Path("D:/ml-cache/sentence-transformers")
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("SENTENCE_TRANSFORMERS_HOME", raising=False)

    configure_ml_environment(
        Settings(
            hf_home=hf_home,
            sentence_transformers_home=sentence_transformers_home,
        ),
    )

    assert Path(os.environ["HF_HOME"]) == hf_home
    assert Path(os.environ["SENTENCE_TRANSFORMERS_HOME"]) == sentence_transformers_home


def test_configure_ml_environment_preserves_existing_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing_path = "D:/existing/huggingface"
    monkeypatch.setenv("HF_HOME", existing_path)

    configure_ml_environment(Settings(hf_home=Path("D:/ml-cache/huggingface")))

    assert os.environ["HF_HOME"] == existing_path
