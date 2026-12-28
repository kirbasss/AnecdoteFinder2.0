from __future__ import annotations

import numpy as np

from ml.evaluation import aggregate_ranking_metrics, evaluate_ranking


def test_evaluate_ranking_computes_top_k_metrics() -> None:
    metrics = evaluate_ranking([10, 20, 30], {20, 40}, k=3)

    assert np.isclose(metrics.precision_at_k, 1 / 3)
    assert np.isclose(metrics.recall_at_k, 1 / 2)
    assert np.isclose(metrics.ndcg_at_k, 1 / np.log2(3) / (1 + 1 / np.log2(3)))
    assert np.isclose(metrics.mrr, 1 / 2)


def test_aggregate_ranking_metrics_computes_catalog_coverage() -> None:
    first = evaluate_ranking([1, 2], {1}, k=2)
    second = evaluate_ranking([2, 3], {4}, k=2)

    aggregate = aggregate_ranking_metrics(
        [first, second],
        recommended_lists=[[1, 2], [2, 3]],
        catalog_size=6,
        k=2,
    )

    assert np.isclose(aggregate.precision_at_k, 0.25)
    assert np.isclose(aggregate.coverage, 0.5)
