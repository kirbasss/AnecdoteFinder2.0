from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_ARTIFACTS_DIR = Path("artifacts")
DEFAULT_EMBEDDINGS_PATH = DEFAULT_ARTIFACTS_DIR / "embeddings" / "jokes.npy"
DEFAULT_EMBEDDING_JOKE_IDS_PATH = DEFAULT_ARTIFACTS_DIR / "embeddings" / "joke_ids.json"
DEFAULT_FAISS_INDEX_PATH = DEFAULT_ARTIFACTS_DIR / "faiss" / "jokes.index"
DEFAULT_RECOMMENDATION_EVALUATION_REPORT_PATH = (
    DEFAULT_ARTIFACTS_DIR / "evaluation" / "recommendation_report.json"
)
DEFAULT_EMBEDDING_COMPARISON_REPORT_PATH = (
    DEFAULT_ARTIFACTS_DIR / "evaluation" / "embedding_comparison_report.json"
)
DEFAULT_RANKER_ARTIFACT_PATH = DEFAULT_ARTIFACTS_DIR / "ranker" / "lightgbm"
DEFAULT_RANKER_REPORT_PATH = DEFAULT_ARTIFACTS_DIR / "evaluation" / "ranker_report.json"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"


class Settings(BaseSettings):
    app_name: str = "AnecdoteFinder"
    app_version: str = "0.1.0"
    app_env: Literal["local", "test", "production"] = "local"
    app_debug: bool = False
    log_level: str = "INFO"

    api_host: str = "0.0.0.0"
    api_port: int = 8000

    telegram_bot_token: str | None = None
    mailing_worker_interval_seconds: int = 60
    mailing_worker_batch_size: int = 100

    database_url: str = "postgresql+asyncpg://anecdote:anecdote@localhost:5432/anecdote_finder"

    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    faiss_index_path: Path = DEFAULT_FAISS_INDEX_PATH
    embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH
    embedding_joke_ids_path: Path = DEFAULT_EMBEDDING_JOKE_IDS_PATH
    recommendation_evaluation_report_path: Path = DEFAULT_RECOMMENDATION_EVALUATION_REPORT_PATH
    embedding_comparison_report_path: Path = DEFAULT_EMBEDDING_COMPARISON_REPORT_PATH
    ranker_artifact_path: Path = DEFAULT_RANKER_ARTIFACT_PATH
    ranker_report_path: Path = DEFAULT_RANKER_REPORT_PATH
    recommendation_ranker_enabled: bool = False
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    hf_home: Path | None = None
    hf_hub_cache: Path | None = None
    hf_datasets_cache: Path | None = None
    sentence_transformers_home: Path | None = None
    hf_token: str | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    @model_validator(mode="after")
    def resolve_artifact_paths(self) -> Self:
        if self.artifacts_dir == DEFAULT_ARTIFACTS_DIR:
            return self

        default_path_by_field = {
            "embeddings_path": DEFAULT_EMBEDDINGS_PATH,
            "embedding_joke_ids_path": DEFAULT_EMBEDDING_JOKE_IDS_PATH,
            "faiss_index_path": DEFAULT_FAISS_INDEX_PATH,
            "recommendation_evaluation_report_path": DEFAULT_RECOMMENDATION_EVALUATION_REPORT_PATH,
            "embedding_comparison_report_path": DEFAULT_EMBEDDING_COMPARISON_REPORT_PATH,
            "ranker_artifact_path": DEFAULT_RANKER_ARTIFACT_PATH,
            "ranker_report_path": DEFAULT_RANKER_REPORT_PATH,
        }
        relative_path_by_field = {
            "embeddings_path": Path("embeddings") / "jokes.npy",
            "embedding_joke_ids_path": Path("embeddings") / "joke_ids.json",
            "faiss_index_path": Path("faiss") / "jokes.index",
            "recommendation_evaluation_report_path": Path("evaluation")
            / "recommendation_report.json",
            "embedding_comparison_report_path": Path("evaluation")
            / "embedding_comparison_report.json",
            "ranker_artifact_path": Path("ranker") / "lightgbm",
            "ranker_report_path": Path("evaluation") / "ranker_report.json",
        }

        for field_name, default_path in default_path_by_field.items():
            if getattr(self, field_name) == default_path:
                setattr(self, field_name, self.artifacts_dir / relative_path_by_field[field_name])

        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()


def configure_ml_environment(settings: Settings | None = None) -> None:
    resolved_settings = settings or get_settings()
    _set_path_env("HF_HOME", resolved_settings.hf_home)
    _set_path_env("HF_HUB_CACHE", resolved_settings.hf_hub_cache)
    _set_path_env("HF_DATASETS_CACHE", resolved_settings.hf_datasets_cache)
    _set_path_env(
        "SENTENCE_TRANSFORMERS_HOME",
        resolved_settings.sentence_transformers_home,
    )


def _set_path_env(name: str, path: Path | None) -> None:
    if path is None:
        return
    os.environ.setdefault(name, str(path))
