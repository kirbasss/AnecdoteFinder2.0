from __future__ import annotations

import json
from pathlib import Path

from core.config import Settings, get_settings
from ml.recommendation.features import FEATURE_NAMES, INTEREST_FEATURE_NAMES, LEGACY_FEATURE_NAMES
from ml.recommendation.ranker import LightGbmRecommendationRanker


def create_recommendation_ranker_from_artifacts(
    settings: Settings | None = None,
) -> LightGbmRecommendationRanker | None:
    resolved_settings = settings or get_settings()
    if not resolved_settings.recommendation_ranker_enabled:
        return None
    if not resolved_settings.ranker_artifact_path.exists():
        msg = (
            "Recommendation ranker artifact does not exist: "
            f"{resolved_settings.ranker_artifact_path}"
        )
        raise FileNotFoundError(msg)
    return load_checked_ranker(active_ranker_path(resolved_settings.ranker_artifact_path))


def active_ranker_path(root: Path) -> Path:
    pointer = root / "active.json"
    if not pointer.is_file():
        return root
    version = json.loads(pointer.read_text(encoding="utf-8"))["version"]
    if not (
        isinstance(version, str) and version.isascii() and version.replace("-", "").isdigit()
    ):
        raise ValueError("Invalid ranker version")
    return root / "versions" / version


def load_checked_ranker(path: Path) -> LightGbmRecommendationRanker:
    model = LightGbmRecommendationRanker.load(path)
    if model.feature_names not in (LEGACY_FEATURE_NAMES, INTEREST_FEATURE_NAMES, FEATURE_NAMES):
        raise ValueError("Ranker features changed; retrain before enabling recommendations")
    return model
