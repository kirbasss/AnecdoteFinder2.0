from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import log2


@dataclass(frozen=True)
class RankingMetrics:
    precision_at_k: float
    recall_at_k: float
    ndcg_at_k: float
    mrr: float
    coverage: float

    def as_dict(self, *, k: int) -> dict[str, float]:
        return {
            f"Precision@{k}": self.precision_at_k,
            f"Recall@{k}": self.recall_at_k,
            f"NDCG@{k}": self.ndcg_at_k,
            "MRR": self.mrr,
            "Coverage": self.coverage,
        }

    def as_flat_dict(self, *, k: int) -> dict[str, float]:
        return {
            f"precision_at_{k}": self.precision_at_k,
            f"recall_at_{k}": self.recall_at_k,
            f"ndcg_at_{k}": self.ndcg_at_k,
            "mrr": self.mrr,
            "coverage": self.coverage,
        }


def evaluate_ranking(
    recommended_ids: Sequence[int],
    relevant_ids: Iterable[int],
    *,
    k: int,
) -> RankingMetrics:
    if k <= 0:
        msg = "k must be positive"
        raise ValueError(msg)

    relevant = set(relevant_ids)
    top_k = list(recommended_ids[:k])
    if not relevant:
        return RankingMetrics(
            precision_at_k=0.0,
            recall_at_k=0.0,
            ndcg_at_k=0.0,
            mrr=0.0,
            coverage=0.0,
        )

    hit_count = sum(1 for joke_id in top_k if joke_id in relevant)
    dcg = sum(
        1.0 / log2(rank + 1)
        for rank, joke_id in enumerate(top_k, start=1)
        if joke_id in relevant
    )
    ideal_hit_count = min(len(relevant), k)
    idcg = sum(1.0 / log2(rank + 1) for rank in range(1, ideal_hit_count + 1))
    first_hit_rank = next(
        (rank for rank, joke_id in enumerate(top_k, start=1) if joke_id in relevant),
        None,
    )

    return RankingMetrics(
        precision_at_k=hit_count / k,
        recall_at_k=hit_count / len(relevant),
        ndcg_at_k=dcg / idcg if idcg > 0 else 0.0,
        mrr=(1.0 / first_hit_rank) if first_hit_rank is not None else 0.0,
        coverage=0.0,
    )


def aggregate_ranking_metrics(
    evaluations: Sequence[RankingMetrics],
    *,
    recommended_lists: Sequence[Sequence[int]],
    catalog_size: int,
    k: int,
) -> RankingMetrics:
    if k <= 0:
        msg = "k must be positive"
        raise ValueError(msg)
    if not evaluations:
        return RankingMetrics(
            precision_at_k=0.0,
            recall_at_k=0.0,
            ndcg_at_k=0.0,
            mrr=0.0,
            coverage=0.0,
        )

    unique_recommended_ids = {
        joke_id
        for recommended_ids in recommended_lists
        for joke_id in recommended_ids[:k]
    }
    return RankingMetrics(
        precision_at_k=_mean(metric.precision_at_k for metric in evaluations),
        recall_at_k=_mean(metric.recall_at_k for metric in evaluations),
        ndcg_at_k=_mean(metric.ndcg_at_k for metric in evaluations),
        mrr=_mean(metric.mrr for metric in evaluations),
        coverage=(
            len(unique_recommended_ids) / catalog_size
            if catalog_size > 0
            else 0.0
        ),
    )


def _mean(values: Iterable[float]) -> float:
    materialized_values = list(values)
    if not materialized_values:
        return 0.0
    return sum(materialized_values) / len(materialized_values)
