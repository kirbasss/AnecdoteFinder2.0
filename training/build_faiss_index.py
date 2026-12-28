from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from core.config import get_settings
from ml.embeddings import load_embedding_artifacts
from ml.retrieval import build_faiss_flat_index, save_faiss_index


@dataclass(frozen=True)
class BuildFaissIndexOptions:
    embeddings_path: Path
    joke_ids_path: Path
    output_path: Path


@dataclass(frozen=True)
class BuildFaissIndexSummary:
    joke_count: int
    embedding_dim: int
    embeddings_path: Path
    joke_ids_path: Path
    output_path: Path


def parse_args(argv: Sequence[str] | None = None) -> BuildFaissIndexOptions:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Build FAISS index from joke embeddings.")
    parser.add_argument(
        "--embeddings",
        dest="embeddings_path",
        type=Path,
        default=settings.embeddings_path,
    )
    parser.add_argument(
        "--joke-ids",
        dest="joke_ids_path",
        type=Path,
        default=settings.embedding_joke_ids_path,
    )
    parser.add_argument(
        "--output",
        dest="output_path",
        type=Path,
        default=settings.faiss_index_path,
    )
    namespace = parser.parse_args(argv)

    return BuildFaissIndexOptions(
        embeddings_path=namespace.embeddings_path,
        joke_ids_path=namespace.joke_ids_path,
        output_path=namespace.output_path,
    )


def build_faiss_index(options: BuildFaissIndexOptions) -> BuildFaissIndexSummary:
    artifacts = load_embedding_artifacts(
        embeddings_path=options.embeddings_path,
        joke_ids_path=options.joke_ids_path,
    )
    index = build_faiss_flat_index(artifacts.embeddings)
    save_faiss_index(index, options.output_path)

    return BuildFaissIndexSummary(
        joke_count=artifacts.joke_count,
        embedding_dim=artifacts.embedding_dim,
        embeddings_path=options.embeddings_path,
        joke_ids_path=options.joke_ids_path,
        output_path=options.output_path,
    )


def format_summary(summary: BuildFaissIndexSummary) -> str:
    return "\n".join(
        [
            "FAISS index build summary",
            f"joke_count={summary.joke_count}",
            f"embedding_dim={summary.embedding_dim}",
            f"embeddings_path={summary.embeddings_path}",
            f"joke_ids_path={summary.joke_ids_path}",
            f"output_path={summary.output_path}",
        ],
    )


def main(argv: Sequence[str] | None = None) -> None:
    options = parse_args(argv)
    summary = build_faiss_index(options)
    print(format_summary(summary))


if __name__ == "__main__":
    main()
