from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from core.config import get_settings
from db.models import InteractionEventType
from db.session import create_engine, create_session_maker
from ml.evaluation import (
    RecommendationEvaluationResult,
    evaluate_recommendation_baseline,
    evaluate_recommendation_ranker,
)
from ml.inference import create_search_service_from_artifacts
from ml.recommendation.dataset import RankingDataset, build_feedback_ranking_dataset
from ml.recommendation.feedback import (
    FeedbackUserSplit,
    chronological_split,
    load_latest_feedback_labels,
    split_feedback_user_ids,
)
from ml.recommendation.ranker import LightGbmRankerConfig, LightGbmRecommendationRanker

MODEL_BASELINE = "baseline"
MODEL_RANKER = "lightgbm_ranker"
PRIMARY_METRIC_NAME_TEMPLATE = "ndcg_at_{k}"


@dataclass(frozen=True)
class TrainRankerOptions:
    k: int
    candidate_count: int
    negative_weight: float
    limit_users: int | None
    test_fraction: float
    random_seed: int
    artifact_output_path: Path
    report_output_path: Path
    database_url: str | None
    promotion_min_delta: float
    ranker_config: LightGbmRankerConfig


@dataclass(frozen=True)
class ModelComparisonRow:
    model_name: str
    method: str
    primary_metric: float
    users_evaluated: int
    users_skipped: int
    metrics: dict[str, float]
    artifact_path: str | None = None


@dataclass(frozen=True)
class ModelComparison:
    primary_metric_name: str
    promotion_min_delta: float
    primary_metric_delta: float
    winner: str
    ranker_promotable: bool
    rows: tuple[ModelComparisonRow, ...]

    def to_report(self) -> dict[str, object]:
        return {
            "primary_metric": self.primary_metric_name,
            "promotion_min_delta": self.promotion_min_delta,
            "primary_metric_delta": self.primary_metric_delta,
            "winner": self.winner,
            "ranker_promotable": self.ranker_promotable,
            "rows": [
                {
                    "model_name": row.model_name,
                    "method": row.method,
                    "primary_metric": row.primary_metric,
                    "users_evaluated": row.users_evaluated,
                    "users_skipped": row.users_skipped,
                    "artifact_path": row.artifact_path,
                    "metrics": row.metrics,
                }
                for row in self.rows
            ],
        }


@dataclass(frozen=True)
class TrainRankerResult:
    dataset: RankingDataset
    user_split: FeedbackUserSplit
    baseline_evaluation: RecommendationEvaluationResult
    ranker_evaluation: RecommendationEvaluationResult
    artifact_output_path: Path
    report_output_path: Path
    model_params: dict[str, object]
    promotion_min_delta: float

    def to_report(self) -> dict[str, object]:
        return {
            "model": {
                "type": "lightgbm_lambdarank",
                "params": self.model_params,
                "artifact_path": str(self.artifact_output_path),
            },
            "dataset": self.dataset.to_report(),
            "user_split": {
                "train_user_ids": sorted(self.user_split.train_user_ids),
                "evaluation_user_ids": sorted(self.user_split.evaluation_user_ids),
                "has_user_overlap": self.user_split.has_user_overlap,
            },
            "baseline": self.baseline_evaluation.to_report(),
            "ranker": self.ranker_evaluation.to_report(),
            "metric_delta": _metric_delta(
                baseline=self.baseline_evaluation,
                ranker=self.ranker_evaluation,
            ),
            "comparison": build_model_comparison(
                baseline=self.baseline_evaluation,
                ranker=self.ranker_evaluation,
                artifact_output_path=self.artifact_output_path,
                promotion_min_delta=self.promotion_min_delta,
            ).to_report(),
        }


def parse_args(argv: Sequence[str] | None = None) -> TrainRankerOptions:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Train a LightGBM recommendation ranker.")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--candidate-count", type=int, default=200)
    parser.add_argument("--lambda-negative", dest="negative_weight", type=float, default=0.35)
    parser.add_argument("--limit-users", type=int, default=None)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--artifact-output",
        dest="artifact_output_path",
        type=Path,
        default=settings.ranker_artifact_path,
    )
    parser.add_argument(
        "--report-output",
        dest="report_output_path",
        type=Path,
        default=settings.ranker_report_path,
    )
    parser.add_argument("--database-url", default=None)
    parser.add_argument(
        "--promotion-min-delta",
        type=float,
        default=0.0,
        help="Minimum NDCG@K improvement required to mark the ranker as promotable.",
    )
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--num-leaves", type=int, default=15)
    parser.add_argument("--min-child-samples", type=int, default=1)
    namespace = parser.parse_args(argv)

    return TrainRankerOptions(
        k=namespace.k,
        candidate_count=namespace.candidate_count,
        negative_weight=namespace.negative_weight,
        limit_users=namespace.limit_users,
        test_fraction=namespace.test_fraction,
        random_seed=namespace.random_seed,
        artifact_output_path=namespace.artifact_output_path,
        report_output_path=namespace.report_output_path,
        database_url=namespace.database_url,
        promotion_min_delta=namespace.promotion_min_delta,
        ranker_config=LightGbmRankerConfig(
            n_estimators=namespace.n_estimators,
            learning_rate=namespace.learning_rate,
            num_leaves=namespace.num_leaves,
            min_child_samples=namespace.min_child_samples,
            random_seed=namespace.random_seed,
        ),
    )


async def train(options: TrainRankerOptions) -> TrainRankerResult:
    settings = get_settings()
    database_url = options.database_url or settings.database_url
    engine = create_engine(database_url)
    session_maker = create_session_maker(engine)
    search_service = create_search_service_from_artifacts(settings)

    try:
        async with session_maker() as session:
            labels = await load_latest_feedback_labels(session)
            user_split = split_feedback_user_ids(
                labels,
                test_fraction=options.test_fraction,
                random_seed=options.random_seed,
                limit_users=options.limit_users,
            )
            training_labels = labels
            holdout_fraction = None
            if user_split.has_user_overlap:
                if len(user_split.train_user_ids) != 1:
                    raise ValueError("Use a positive test fraction for independent evaluation")
                user_id = next(iter(user_split.train_user_ids))
                holdout_fraction = options.test_fraction
                training_labels, future = chronological_split(
                    [item for item in labels if item.user_id == user_id], holdout_fraction,
                )
                if not any(item.event_type == InteractionEventType.LIKE for item in future):
                    raise ValueError("Temporal holdout has no likes; collect more feedback")
            dataset = build_feedback_ranking_dataset(
                training_labels,
                search_service=search_service,
                negative_weight=options.negative_weight,
                user_ids=user_split.train_user_ids,
            )
            ranker = LightGbmRecommendationRanker.train(
                dataset,
                config=options.ranker_config,
            )

            baseline_evaluation = await evaluate_recommendation_baseline(
                session=session,
                search_service=search_service,
                k=options.k,
                candidate_count=options.candidate_count,
                negative_weight=options.negative_weight,
                user_ids=user_split.evaluation_user_ids,
                holdout_fraction=holdout_fraction,
            )
            ranker_evaluation = await evaluate_recommendation_ranker(
                session=session,
                search_service=search_service,
                ranker=ranker,
                k=options.k,
                candidate_count=options.candidate_count,
                negative_weight=options.negative_weight,
                user_ids=user_split.evaluation_user_ids,
                holdout_fraction=holdout_fraction,
            )
    finally:
        await engine.dispose()

    ranker.save(options.artifact_output_path)
    result = TrainRankerResult(
        dataset=dataset,
        user_split=user_split,
        baseline_evaluation=baseline_evaluation,
        ranker_evaluation=ranker_evaluation,
        artifact_output_path=options.artifact_output_path,
        report_output_path=options.report_output_path,
        model_params=ranker.params,
        promotion_min_delta=options.promotion_min_delta,
    )
    write_report(result, options.report_output_path)
    comparison = build_model_comparison(
        baseline=result.baseline_evaluation,
        ranker=result.ranker_evaluation,
        artifact_output_path=result.artifact_output_path,
        promotion_min_delta=result.promotion_min_delta,
    )
    options.report_output_path.with_name("model_comparison.csv").write_text(
        _comparison_csv(comparison),
        encoding="utf-8",
    )

    return result


def write_report(result: TrainRankerResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result.to_report(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_model_comparison(
    *,
    baseline: RecommendationEvaluationResult,
    ranker: RecommendationEvaluationResult,
    artifact_output_path: Path,
    promotion_min_delta: float,
) -> ModelComparison:
    if baseline.k != ranker.k:
        msg = "Baseline and ranker evaluations must use the same k"
        raise ValueError(msg)

    primary_metric_name = PRIMARY_METRIC_NAME_TEMPLATE.format(k=ranker.k)
    primary_delta = ranker.metrics.ndcg_at_k - baseline.metrics.ndcg_at_k
    winner = _comparison_winner(primary_delta)
    ranker_promotable = (
        ranker.users_evaluated > 0
        and primary_delta > 0
        and primary_delta >= promotion_min_delta
    )

    return ModelComparison(
        primary_metric_name=primary_metric_name,
        promotion_min_delta=promotion_min_delta,
        primary_metric_delta=primary_delta,
        winner=winner,
        ranker_promotable=ranker_promotable,
        rows=(
            ModelComparisonRow(
                model_name=MODEL_BASELINE,
                method="content_based_user_embedding",
                primary_metric=baseline.metrics.ndcg_at_k,
                users_evaluated=baseline.users_evaluated,
                users_skipped=baseline.users_skipped,
                metrics=baseline.metrics.as_flat_dict(k=baseline.k),
            ),
            ModelComparisonRow(
                model_name=MODEL_RANKER,
                method="lightgbm_lambdarank",
                primary_metric=ranker.metrics.ndcg_at_k,
                users_evaluated=ranker.users_evaluated,
                users_skipped=ranker.users_skipped,
                artifact_path=str(artifact_output_path),
                metrics=ranker.metrics.as_flat_dict(k=ranker.k),
            ),
        ),
    )


def format_summary(result: TrainRankerResult) -> str:
    baseline_metrics = result.baseline_evaluation.metrics.as_dict(k=result.baseline_evaluation.k)
    ranker_metrics = result.ranker_evaluation.metrics.as_dict(k=result.ranker_evaluation.k)
    delta = _metric_delta(
        baseline=result.baseline_evaluation,
        ranker=result.ranker_evaluation,
    )
    comparison = build_model_comparison(
        baseline=result.baseline_evaluation,
        ranker=result.ranker_evaluation,
        artifact_output_path=result.artifact_output_path,
        promotion_min_delta=result.promotion_min_delta,
    )
    return "\n".join(
        [
            "LightGBM ranker training summary",
            f"train_rows={len(result.dataset.examples)}",
            f"train_groups={len(result.dataset.group_sizes)}",
            f"train_users={len(result.user_split.train_user_ids)}",
            f"evaluation_users={len(result.user_split.evaluation_user_ids)}",
            f"artifact_path={result.artifact_output_path}",
            f"report_path={result.report_output_path}",
            f"winner={comparison.winner}",
            f"ranker_promotable={comparison.ranker_promotable}",
            _format_metric_line("baseline", baseline_metrics),
            _format_metric_line("ranker", ranker_metrics),
            _format_metric_line("delta", delta),
        ],
    )


async def run(options: TrainRankerOptions) -> TrainRankerResult:
    result = await train(options)
    print(format_summary(result))
    return result


def main(argv: Sequence[str] | None = None) -> None:
    options = parse_args(argv)
    asyncio.run(run(options))


def _metric_delta(
    *,
    baseline: RecommendationEvaluationResult,
    ranker: RecommendationEvaluationResult,
) -> dict[str, float]:
    baseline_metrics = baseline.metrics.as_flat_dict(k=baseline.k)
    ranker_metrics = ranker.metrics.as_flat_dict(k=ranker.k)
    return {
        name: ranker_metrics[name] - baseline_metrics[name]
        for name in sorted(baseline_metrics.keys() & ranker_metrics.keys())
    }


def _comparison_winner(primary_delta: float) -> str:
    if primary_delta > 0:
        return MODEL_RANKER
    if primary_delta < 0:
        return MODEL_BASELINE
    return "tie"


def _comparison_csv(comparison: ModelComparison) -> str:
    output = io.StringIO()
    metric_names = sorted({metric for row in comparison.rows for metric in row.metrics})
    fieldnames = [
        "model_name",
        "method",
        "primary_metric",
        "users_evaluated",
        "users_skipped",
        "artifact_path",
        *metric_names,
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for row in comparison.rows:
        writer.writerow(
            {
                "model_name": row.model_name,
                "method": row.method,
                "primary_metric": row.primary_metric,
                "users_evaluated": row.users_evaluated,
                "users_skipped": row.users_skipped,
                "artifact_path": row.artifact_path or "",
                **row.metrics,
            },
        )
    return output.getvalue()


def _format_metric_line(prefix: str, metrics: Mapping[str, float]) -> str:
    metric_text = ", ".join(f"{name}={value:.6f}" for name, value in metrics.items())
    return f"{prefix}: {metric_text}"


if __name__ == "__main__":
    main()
