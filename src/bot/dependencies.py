from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from core.config import get_settings
from ml.inference import create_search_service_from_artifacts
from ml.inference.recommendation import active_ranker_path, load_checked_ranker
from services.search import SearchService

if TYPE_CHECKING:
    from ml.recommendation.ranker import LightGbmRecommendationRanker


@lru_cache
def get_search_service() -> SearchService:
    return create_search_service_from_artifacts()


class _RankerCache:
    def __init__(self) -> None:
        self.path: Path | None = None
        self.model: LightGbmRecommendationRanker | None = None

    def get(self, root: Path) -> LightGbmRecommendationRanker:
        try:
            path = active_ranker_path(root)
            if self.model is None or path != self.path:
                self.model = load_checked_ranker(path)
                self.path = path
                logging.getLogger(__name__).info("Loaded ranker %s", path)
        except Exception:
            logging.getLogger(__name__).exception("Ranker reload failed; keeping previous model")
            if self.model is None:
                self.model = load_checked_ranker(root)
                self.path = root
        return self.model


_ranker_cache = _RankerCache()


def comparison_ranker() -> tuple[LightGbmRecommendationRanker, str]:
    model = _ranker_cache.get(get_settings().ranker_artifact_path)
    return model, str(_ranker_cache.path)


def get_recommendation_ranker() -> LightGbmRecommendationRanker | None:
    settings = get_settings()
    if not settings.recommendation_ranker_enabled:
        return None
    return _ranker_cache.get(settings.ranker_artifact_path)
