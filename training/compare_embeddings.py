from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from core.config import Settings, get_settings
from db.session import create_engine, create_session_maker
from ml.evaluation import RecommendationEvaluationResult, evaluate_recommendation_baseline
from ml.inference import create_search_service_from_artifacts


@dataclass(frozen=True)
class EmbeddingCandidate:
    label: str
    model_name: str
    artifacts_dir: Path


@dataclass(frozen=True)
class CompareEmbeddingsOptions:
    candidates: tuple[EmbeddingCandidate, ...]
    k: int
    candidate_count: int
    negative_weight: float
    limit_users: int | None
    report_output_path: Path
    database_url: str | None
    compare_seeds: bool = False
    holdout_fraction: float | None = None


@dataclass(frozen=True)
class CandidateComparisonResult:
    candidate: EmbeddingCandidate
    evaluation: RecommendationEvaluationResult

    def to_report(self) -> dict[str, object]:
        return {
            "label": self.candidate.label,
            "model_name": self.candidate.model_name,
            "artifacts_dir": str(self.candidate.artifacts_dir),
            "evaluation": self.evaluation.to_report(),
        }


@dataclass(frozen=True)
class EmbeddingComparisonResult:
    k: int
    candidate_count: int
    negative_weight: float
    limit_users: int | None
    report_output_path: Path
    candidates: tuple[CandidateComparisonResult, ...]

    @property
    def best(self) -> CandidateComparisonResult | None:
        if not self.candidates or not any(
            item.evaluation.metrics.ndcg_at_k > 0 for item in self.candidates
        ):
            return None
        return max(
            self.candidates,
            key=lambda item: (
                item.evaluation.metrics.ndcg_at_k,
                item.evaluation.metrics.mrr,
                item.evaluation.metrics.recall_at_k,
                item.evaluation.metrics.precision_at_k,
            ),
        )

    def to_report(self) -> dict[str, object]:
        best = self.best
        return {
            "k": self.k,
            "candidate_count": self.candidate_count,
            "negative_weight": self.negative_weight,
            "limit_users": self.limit_users,
            "best_label": best.candidate.label if best is not None else None,
            "candidates": [candidate.to_report() for candidate in self.candidates],
        }


def parse_args(argv: Sequence[str] | None = None) -> CompareEmbeddingsOptions:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Compare recommendation metrics for embedding model artifacts.",
    )
    parser.add_argument(
        "--candidate",
        action="append",
        nargs=3,
        metavar=("LABEL", "MODEL", "ARTIFACTS_DIR"),
        required=True,
        help="Candidate to evaluate, for example: baai BAAI/bge-m3 D:/AnecdoteFinder/artifacts",
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--candidate-count", type=int, default=200)
    parser.add_argument("--lambda-negative", dest="negative_weight", type=float, default=0.35)
    parser.add_argument("--limit-users", type=int, default=None)
    parser.add_argument(
        "--report-output",
        dest="report_output_path",
        type=Path,
        default=settings.embedding_comparison_report_path,
    )
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--compare-seeds", action="store_true")
    parser.add_argument("--holdout-fraction", type=float, default=None)
    namespace = parser.parse_args(argv)

    return CompareEmbeddingsOptions(
        candidates=tuple(
            EmbeddingCandidate(
                label=label,
                model_name=model_name,
                artifacts_dir=Path(artifacts_dir),
            )
            for label, model_name, artifacts_dir in namespace.candidate
        ),
        k=namespace.k,
        candidate_count=namespace.candidate_count,
        negative_weight=namespace.negative_weight,
        limit_users=namespace.limit_users,
        report_output_path=namespace.report_output_path,
        database_url=namespace.database_url,
        compare_seeds=namespace.compare_seeds,
        holdout_fraction=namespace.holdout_fraction,
    )


async def compare(options: CompareEmbeddingsOptions) -> EmbeddingComparisonResult:
    settings = get_settings()
    database_url = options.database_url or settings.database_url
    engine = create_engine(database_url)
    session_maker = create_session_maker(engine)
    results: list[CandidateComparisonResult] = []

    try:
        export_hash: str | None = None
        for candidate in options.candidates:
            manifest = candidate.artifacts_dir / "complete.json"
            if manifest.is_file():
                meta = json.loads(manifest.read_text(encoding="utf-8"))
                if meta["embedding_model"] != candidate.model_name:
                    raise ValueError("Candidate model does not match its manifest")
                if export_hash is not None and export_hash != meta["export_sha256"]:
                    raise ValueError("Cannot compare different joke exports")
                export_hash = meta["export_sha256"]
            search_service = create_search_service_from_artifacts(
                _settings_for_candidate(settings, candidate),
            )
            for multi_interest in ([False, True] if options.compare_seeds else [False]):
                async with session_maker() as session:
                    evaluation = await evaluate_recommendation_baseline(
                        session=session,
                        search_service=search_service,
                        k=options.k,
                        candidate_count=options.candidate_count,
                        negative_weight=options.negative_weight,
                        limit_users=options.limit_users,
                        holdout_fraction=options.holdout_fraction,
                        multi_interest=multi_interest,
                    )
                if not evaluation.users_evaluated:
                    raise ValueError("No eligible evaluation cases with held-out likes")
                label = candidate.label + ("+seeds" if multi_interest else "")
                results.append(
                    CandidateComparisonResult(
                        candidate=replace(candidate, label=label),
                        evaluation=evaluation,
                    ),
                )
            del search_service
    finally:
        await engine.dispose()

    result = EmbeddingComparisonResult(
        k=options.k,
        candidate_count=options.candidate_count,
        negative_weight=options.negative_weight,
        limit_users=options.limit_users,
        report_output_path=options.report_output_path,
        candidates=tuple(results),
    )
    write_report(result, options.report_output_path)

    return result


def write_report(result: EmbeddingComparisonResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result.to_report(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def format_summary(result: EmbeddingComparisonResult) -> str:
    lines = [
        "Embedding comparison summary",
        f"k={result.k}",
        f"candidate_count={result.candidate_count}",
        f"report_path={result.report_output_path}",
    ]
    best = result.best
    if best is not None:
        lines.append(f"best={best.candidate.label}")

    for candidate in result.candidates:
        metrics = candidate.evaluation.metrics.as_dict(k=result.k)
        metric_text = ", ".join(f"{name}={value:.6f}" for name, value in metrics.items())
        lines.append(
            f"{candidate.candidate.label}: "
            f"users={candidate.evaluation.users_evaluated}, "
            f"Recall@{result.candidate_count}={candidate.evaluation.candidate_recall:.6f}, "
            f"{metric_text}",
        )
    return "\n".join(lines)


async def run(options: CompareEmbeddingsOptions) -> EmbeddingComparisonResult:
    result = await compare(options)
    print(format_summary(result))
    return result


def main(argv: Sequence[str] | None = None) -> None:
    options = parse_args(argv)
    asyncio.run(run(options))


def _settings_for_candidate(base_settings: Settings, candidate: EmbeddingCandidate) -> Settings:
    artifacts_dir = candidate.artifacts_dir
    return Settings(
        embedding_model=candidate.model_name,
        artifacts_dir=artifacts_dir,
        embeddings_path=artifacts_dir / "embeddings" / "jokes.npy",
        embedding_joke_ids_path=artifacts_dir / "embeddings" / "joke_ids.json",
        faiss_index_path=artifacts_dir / "faiss" / "jokes.index",
        hf_token=base_settings.hf_token,
        hf_home=base_settings.hf_home,
        hf_hub_cache=base_settings.hf_hub_cache,
        hf_datasets_cache=base_settings.hf_datasets_cache,
        sentence_transformers_home=base_settings.sentence_transformers_home,
    )


if __name__ == "__main__":
    main()
