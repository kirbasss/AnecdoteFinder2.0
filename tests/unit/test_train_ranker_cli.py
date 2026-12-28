from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np

from ml.evaluation import RecommendationEvaluationResult
from ml.evaluation.metrics import RankingMetrics
from training.train_ranker import (
    MODEL_RANKER,
    _comparison_csv,
    build_model_comparison,
    parse_args,
)


def test_train_ranker_parse_args() -> None:
    options = parse_args(
        [
            "--k",
            "5",
            "--candidate-count",
            "50",
            "--test-fraction",
            "0.3",
            "--random-seed",
            "11",
            "--artifact-output",
            "artifacts/custom-ranker",
            "--promotion-min-delta",
            "0.01",
            "--n-estimators",
            "3",
            "--learning-rate",
            "0.1",
        ],
    )

    assert options.k == 5
    assert options.candidate_count == 50
    assert options.test_fraction == 0.3
    assert options.random_seed == 11
    assert options.artifact_output_path == Path("artifacts/custom-ranker")
    assert options.promotion_min_delta == 0.01
    assert options.ranker_config.n_estimators == 3
    assert options.ranker_config.learning_rate == 0.1


def test_build_model_comparison_marks_ranker_promotable() -> None:
    comparison = build_model_comparison(
        baseline=_evaluation(ndcg=0.2, mrr=0.3),
        ranker=_evaluation(ndcg=0.25, mrr=0.4),
        artifact_output_path=Path("artifacts/ranker/lightgbm"),
        promotion_min_delta=0.01,
    )

    assert comparison.winner == MODEL_RANKER
    assert comparison.ranker_promotable is True
    assert np.isclose(comparison.primary_metric_delta, 0.05)
    assert comparison.rows[1].artifact_path is not None
    assert Path(comparison.rows[1].artifact_path) == Path("artifacts/ranker/lightgbm")


def test_build_model_comparison_keeps_baseline_when_ranker_is_worse() -> None:
    comparison = build_model_comparison(
        baseline=_evaluation(ndcg=0.3, mrr=0.4),
        ranker=_evaluation(ndcg=0.2, mrr=0.5),
        artifact_output_path=Path("artifacts/ranker/lightgbm"),
        promotion_min_delta=0.0,
    )

    assert comparison.winner == "baseline"
    assert comparison.ranker_promotable is False


def test_comparison_csv_contains_both_models_and_metrics() -> None:
    comparison = build_model_comparison(
        baseline=_evaluation(ndcg=0.2, mrr=0.3),
        ranker=_evaluation(ndcg=0.25, mrr=0.4),
        artifact_output_path=Path("artifacts/ranker/lightgbm"),
        promotion_min_delta=0.01,
    )

    rows = list(csv.DictReader(io.StringIO(_comparison_csv(comparison))))
    assert [row["model_name"] for row in rows] == ["baseline", MODEL_RANKER]
    assert [float(row["ndcg_at_10"]) for row in rows] == [0.2, 0.25]


def _evaluation(*, ndcg: float, mrr: float) -> RecommendationEvaluationResult:
    return RecommendationEvaluationResult(
        k=10,
        candidate_count=200,
        negative_weight=0.35,
        catalog_size=100,
        users_evaluated=3,
        users_skipped=1,
        metrics=RankingMetrics(
            precision_at_k=0.1,
            recall_at_k=0.2,
            ndcg_at_k=ndcg,
            mrr=mrr,
            coverage=0.3,
        ),
        user_results=[],
    )
