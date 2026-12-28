from __future__ import annotations

from pathlib import Path

from training.compare_embeddings import EmbeddingComparisonResult, parse_args


def test_compare_embeddings_parse_args() -> None:
    options = parse_args(
        [
            "--candidate",
            "baai",
            "BAAI/bge-m3",
            "D:/AnecdoteFinder/artifacts",
            "--candidate",
            "deepvk",
            "deepvk/USER-bge-m3",
            "D:/AnecdoteFinder/artifacts-deepvk",
            "--k",
            "5",
            "--candidate-count",
            "50",
        ],
    )

    assert options.k == 5
    assert options.candidate_count == 50
    assert [candidate.label for candidate in options.candidates] == ["baai", "deepvk"]
    assert options.candidates[1].model_name == "deepvk/USER-bge-m3"
    assert options.candidates[1].artifacts_dir == Path("D:/AnecdoteFinder/artifacts-deepvk")


def test_embedding_comparison_best_is_none_without_candidates() -> None:
    result = EmbeddingComparisonResult(
        k=10,
        candidate_count=200,
        negative_weight=0.35,
        limit_users=None,
        report_output_path=Path("report.json"),
        candidates=(),
    )

    assert result.best is None
