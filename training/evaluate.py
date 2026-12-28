from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from core.config import get_settings
from db.session import create_engine, create_session_maker
from ml.evaluation import RecommendationEvaluationResult, evaluate_recommendation_baseline
from ml.inference import create_search_service_from_artifacts


@dataclass(frozen=True)
class EvaluateOptions:
    k: int
    candidate_count: int
    negative_weight: float
    limit_users: int | None
    report_output_path: Path
    database_url: str | None


def parse_args(argv: Sequence[str] | None = None) -> EvaluateOptions:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Evaluate recommendation baseline.")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--candidate-count", type=int, default=200)
    parser.add_argument("--lambda-negative", dest="negative_weight", type=float, default=0.35)
    parser.add_argument("--limit-users", type=int, default=None)
    parser.add_argument(
        "--report-output",
        dest="report_output_path",
        type=Path,
        default=settings.recommendation_evaluation_report_path,
    )
    parser.add_argument("--database-url", default=None)
    namespace = parser.parse_args(argv)

    return EvaluateOptions(
        k=namespace.k,
        candidate_count=namespace.candidate_count,
        negative_weight=namespace.negative_weight,
        limit_users=namespace.limit_users,
        report_output_path=namespace.report_output_path,
        database_url=namespace.database_url,
    )


async def evaluate(options: EvaluateOptions) -> RecommendationEvaluationResult:
    settings = get_settings()
    database_url = options.database_url or settings.database_url
    engine = create_engine(database_url)
    session_maker = create_session_maker(engine)
    search_service = create_search_service_from_artifacts(settings)

    try:
        async with session_maker() as session:
            result = await evaluate_recommendation_baseline(
                session=session,
                search_service=search_service,
                k=options.k,
                candidate_count=options.candidate_count,
                negative_weight=options.negative_weight,
                limit_users=options.limit_users,
            )
    finally:
        await engine.dispose()

    write_report(result, options.report_output_path)

    return result


def write_report(result: RecommendationEvaluationResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result.to_report(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def format_summary(result: RecommendationEvaluationResult) -> str:
    metric_lines = [
        f"{name}={value:.6f}"
        for name, value in result.metrics.as_dict(k=result.k).items()
    ]
    return "\n".join(
        [
            "Recommendation evaluation summary",
            f"k={result.k}",
            f"candidate_count={result.candidate_count}",
            f"users_evaluated={result.users_evaluated}",
            f"users_skipped={result.users_skipped}",
            *metric_lines,
        ],
    )


async def run(options: EvaluateOptions) -> RecommendationEvaluationResult:
    result = await evaluate(options)
    print(format_summary(result))
    return result


def main(argv: Sequence[str] | None = None) -> None:
    options = parse_args(argv)
    asyncio.run(run(options))


if __name__ == "__main__":
    main()
