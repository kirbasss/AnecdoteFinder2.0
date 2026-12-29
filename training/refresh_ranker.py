"""Periodic LightGBM training and chronological comparison on rated jokes."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
from sqlalchemy import text

from core.config import get_settings
from db.models import InteractionEventType
from db.repositories.jokes import JokeRepository
from db.session import async_session_maker, engine
from ml.embeddings.artifacts import load_joke_ids
from ml.evaluation.metrics import evaluate_ranking
from ml.inference.recommendation import active_ranker_path, load_checked_ranker
from ml.recommendation.dataset import RankingDataset, build_feedback_ranking_dataset
from ml.recommendation.features import (
    build_recommendation_feature_context,
    build_recommendation_feature_vector,
    mean_liked_length,
)
from ml.recommendation.feedback import (
    FeedbackLabel,
    chronological_split,
    group_feedback_labels_by_user,
    load_latest_feedback_labels,
)
from ml.recommendation.ranker import (
    LightGbmRankerConfig,
    LightGbmRecommendationRanker,
    LogisticRecommendationRanker,
    RecommendationRanker,
)
from ml.retrieval import NumpyVectorIndex
from ml.vectors import as_float_matrix
from services.recommendation import DEFAULT_NEGATIVE_PROFILE_WEIGHT
from services.search import SearchService

if TYPE_CHECKING:
    from ml.embeddings import TextEmbedder


def write_json(path: Path, data: object) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def snapshot(labels: list[FeedbackLabel]) -> dict[str, str]:
    return {
        hashlib.sha256(f"{x.user_id}:{x.joke_id}".encode()).hexdigest():
        f"{x.event_type.value}:{x.created_at.isoformat()}"
        for x in labels
    }


def changed_count(old: dict[str, str], new: dict[str, str]) -> int:
    return sum(old.get(key) != new.get(key) for key in old.keys() | new.keys())


def rated_vectors(labels: list[FeedbackLabel]) -> SearchService:
    # Map the flat index and read only the rated vectors, without loading the encoder.
    import faiss

    settings = get_settings()
    ids = load_joke_ids(settings.embedding_joke_ids_path)
    idx = faiss.read_index(
        str(settings.faiss_index_path), faiss.IO_FLAG_MMAP_IFC | faiss.IO_FLAG_READ_ONLY,
    )
    if idx.ntotal != len(ids):
        raise ValueError("FAISS row count differs from ID mapping")
    needed = {x.joke_id for x in labels}
    rows = [i for i, joke_id in enumerate(ids) if joke_id in needed]
    if len(rows) != len(needed):
        raise ValueError("Missing rated IDs in FAISS")
    index = NumpyVectorIndex(
        embeddings=as_float_matrix([idx.reconstruct(i) for i in rows]),
        joke_ids=[ids[i] for i in rows],
    )
    return SearchService(embedder=cast("TextEmbedder", None), index=index)


def validate(
    history: list[FeedbackLabel], future: list[FeedbackLabel], service: SearchService,
    models: dict[str, RecommendationRanker],
) -> dict[str, float]:
    """Rank only rated items, using a frozen pre-holdout profile for each user."""
    groups = group_feedback_labels_by_user(history)
    scores: dict[str, list[float]] = {name: [] for name in ["profile", *models]}
    for user_id, targets in group_feedback_labels_by_user(future).items():
        past = groups.get(user_id, [])
        if not past or len({item.event_type for item in targets}) < 2:
            continue
        like = InteractionEventType.LIKE
        vector = service.get_joke_vector
        context = build_recommendation_feature_context(
            liked_length=mean_liked_length(x.text for x in past if x.event_type == like),
            liked_vectors=[vector(x.joke_id) for x in past if x.event_type == like],
            disliked_vectors=[vector(x.joke_id) for x in past if x.event_type != like],
            negative_weight=DEFAULT_NEGATIVE_PROFILE_WEIGHT,
        )
        features = as_float_matrix([
            build_recommendation_feature_vector(
                joke_vector=vector(x.joke_id), joke_text=x.text, context=context,
            )
            for x in targets
        ])
        relevant = [x.joke_id for x in targets if x.event_type == like]
        baseline = sorted(range(len(targets)), key=lambda i: (-features[i, 0], targets[i].joke_id))
        for name in scores:
            order = baseline
            if name in models:
                values = models[name].predict(features)
                if len(values) != len(targets) or not np.isfinite(values).all():
                    raise ValueError("Invalid predictions")
                order = sorted(baseline, key=lambda i: -values[i])
            metric = evaluate_ranking([targets[i].joke_id for i in order], relevant, k=10)
            scores[name].append(metric.ndcg_at_k)
    return {name: float(np.mean(values)) for name, values in scores.items() if values}


def should_promote(metrics: dict[str, float]) -> bool:
    if not metrics:
        return False
    return metrics["candidate"] > max(metrics.get("incumbent", 0), metrics["profile"])


def split_for_validation(
    labels: list[FeedbackLabel], previous: dict[str, str],
) -> tuple[list[FeedbackLabel], list[FeedbackLabel]]:
    train, test = chronological_split(labels, 0.2)
    if not previous:
        return train, test
    # Stop the holdout before the first previously evaluated or corrected pair.
    fresh = []
    for label in test:
        if snapshot([label]).keys() & previous.keys():
            break
        fresh.append(label)
    if not fresh:
        return labels, []
    cutoff = fresh[-1].created_at
    history = [item for item in labels if item.created_at < cutoff]
    future = [item for item in labels if item.created_at >= cutoff]
    if snapshot(future).keys() & previous.keys():
        return labels, []
    return history, future


def fit(
    labels: list[FeedbackLabel],
    service: SearchService,
    incumbent: LightGbmRecommendationRanker | None,
    destination: Path,
    previous: dict[str, str] | None = None,
) -> dict[str, object]:
    train, test = split_for_validation(labels, previous or {})
    if len(test) < 10 or len({x.event_type for x in test}) < 2:
        return {"promoted": False, "reason": "insufficient fresh holdout"}
    config = LightGbmRankerConfig(n_estimators=50, num_leaves=5, min_child_samples=5)

    def training_data(rows: list[FeedbackLabel]) -> RankingDataset:
        dataset = build_feedback_ranking_dataset(
            rows, search_service=service, negative_weight=DEFAULT_NEGATIVE_PROFILE_WEIGHT,
        )
        if len(dataset.group_sizes) < 3:
            raise ValueError("Need at least three groups with likes and dislikes")
        return dataset

    dataset = training_data(train)
    candidate = LightGbmRecommendationRanker.train(dataset, config=config)
    models: dict[str, RecommendationRanker] = {
        "candidate": candidate,
        "logistic": LogisticRecommendationRanker.train(dataset),
    }
    if incumbent is not None:
        models["incumbent"] = incumbent
    metrics = validate(train, test, service, models)
    report: dict[str, object] = {
        "train": len(train), "holdout": len(test), "groups": dataset.group_sizes,
        "rated_ndcg_at_10": metrics, "promoted": False,
    }
    candidate.save(destination / "candidate")
    load_checked_ranker(destination / "candidate")
    if not should_promote(metrics):
        return report

    # Only after model selection may the new model learn from the held-out ratings.
    full = training_data(labels)
    final = LightGbmRecommendationRanker.train(full, config=config)
    final.save(destination)
    loaded = load_checked_ranker(destination)
    probe = as_float_matrix([[0.0] * len(loaded.feature_names)])
    if not np.isfinite(loaded.predict(probe)).all():
        raise ValueError("Invalid saved model")
    report.update(promoted=True, full_groups=full.group_sizes)
    return report


async def check(min_changes: int) -> None:
    settings = get_settings()
    current = settings.ranker_artifact_path
    root = current / "versions"
    async with async_session_maker() as session:
        if not await session.scalar(text("SELECT pg_try_advisory_xact_lock(746012763)")):
            print("busy")
            return
        labels = await load_latest_feedback_labels(session)
        active = await JokeRepository(session).get_active_ids([x.joke_id for x in labels])
        labels = [item for item in labels if item.joke_id in active]
        state = root / "last.json"
        previous = json.loads(state.read_text()) if state.is_file() else {}
        votes = snapshot(labels)
        delta = changed_count(previous, votes)
        print(f"active_ratings={len(labels)} changes={delta}", flush=True)
        if delta < min_changes or not delta or len(labels) < 50:
            return
        if not current.is_dir():
            raise FileNotFoundError("Configure an existing BOT_RANKER_PATH before training")
        if len({item.event_type for item in labels}) < 2:
            print("Need both positive and negative ratings")
            return
        meta = json.loads((settings.artifacts_dir / "complete.json").read_text())
        if meta["embedding_model"] != settings.embedding_model:
            raise ValueError("Wrong encoder for training")
        path = active_ranker_path(current)
        incumbent = load_checked_ranker(path) if path.exists() else None
        evaluation = path / "evaluation.json"
        if incumbent and evaluation.is_file():
            serving = json.loads(evaluation.read_text())
            if serving["model"] != settings.embedding_model:
                raise ValueError("Incumbent encoder mismatch")
            if serving.get("export") != meta["export_sha256"]:
                raise ValueError("Incumbent catalog mismatch")
        elif incumbent:
            raise ValueError("Missing evaluation.json for the incumbent")
        _, holdout = split_for_validation(labels, previous)
        if len(holdout) < 10 or len({x.event_type for x in holdout}) < 2:
            print("Waiting for a fresh holdout with likes and dislikes", flush=True)
            return
        version = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
        folder = root / version
        folder.mkdir(parents=True)
        report = fit(labels, rated_vectors(labels), incumbent, folder, previous)
        if report.get("reason"):
            print(report["reason"], flush=True)
            return
        report.update(model=settings.embedding_model, ratings=len(labels), version=version)
        report["export"] = meta["export_sha256"]
        write_json(folder / "evaluation.json", report)
        if report["promoted"]:
            write_json(
                current / "active.json", {"version": version, "model": settings.embedding_model},
            )
        write_json(state, votes)
        print(json.dumps(report), flush=True)


async def run(interval: int, changes: int) -> None:
    try:
        while True:
            try:
                await check(changes)
            except Exception:
                if not interval:
                    raise
                logging.exception("Ranker refresh failed; keeping the serving model")
            if not interval:
                break
            await asyncio.sleep(interval)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=int, default=0, help="Seconds; zero runs once")
    parser.add_argument("--min-changes", type=int, default=10)
    args = parser.parse_args()
    if args.interval < 0 or args.min_changes < 1:
        parser.error("Invalid interval or minimum changes")
    asyncio.run(run(args.interval, args.min_changes))
