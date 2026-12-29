from __future__ import annotations

import importlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

from ml.recommendation.dataset import RankingDataset
from ml.recommendation.features import FEATURE_NAMES, INTEREST_FEATURE_NAMES, LEGACY_FEATURE_NAMES
from ml.vectors import FloatArray, as_float_vector

MODEL_FILENAME = "model.txt"
METADATA_FILENAME = "metadata.json"


class LightGbmUnavailableError(RuntimeError):
    """Raised when LightGBM training or loading is requested without LightGBM installed."""


class RecommendationRanker(Protocol):
    def predict(self, features: FloatArray) -> FloatArray:
        ...


class LogisticRecommendationRanker:
    """Pointwise estimate of the probability of a like on the same frozen groups."""

    def __init__(self, model: Any) -> None:
        self._model = model

    @classmethod
    def train(cls, dataset: RankingDataset) -> LogisticRecommendationRanker:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        model.fit(dataset.feature_matrix(), dataset.labels())
        return cls(model)

    def predict(self, features: FloatArray) -> FloatArray:
        return as_float_vector(self._model.predict_proba(features)[:, 1])


@dataclass(frozen=True)
class LightGbmRankerConfig:
    n_estimators: int = 100
    learning_rate: float = 0.05
    num_leaves: int = 15
    min_child_samples: int = 1
    random_seed: int = 42

    def to_params(self) -> dict[str, object]:
        return {
            "objective": "lambdarank",
            "metric": "ndcg",
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "random_state": self.random_seed,
            "verbosity": -1,
        }


class LightGbmRecommendationRanker:
    def __init__(
        self,
        *,
        model: Any,
        feature_names: Sequence[str],
        params: Mapping[str, object],
    ) -> None:
        self._model = model
        self._feature_names = tuple(feature_names)
        self._params = dict(params)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._feature_names

    @property
    def params(self) -> dict[str, object]:
        return dict(self._params)

    @classmethod
    def train(
        cls,
        dataset: RankingDataset,
        *,
        config: LightGbmRankerConfig,
    ) -> LightGbmRecommendationRanker:
        if not dataset.examples:
            msg = "Cannot train LightGBM ranker on an empty dataset"
            raise ValueError(msg)
        if not dataset.group_sizes:
            msg = "Cannot train LightGBM ranker without query groups"
            raise ValueError(msg)

        lightgbm = _import_lightgbm()
        params = config.to_params()
        model = lightgbm.LGBMRanker(**params)
        model.fit(
            dataset.feature_matrix(),
            dataset.labels(),
            group=dataset.group_array(),
            feature_name=list(dataset.feature_names),
        )
        return cls(
            model=model,
            feature_names=dataset.feature_names,
            params=params,
        )

    @classmethod
    def load(cls, path: Path) -> LightGbmRecommendationRanker:
        lightgbm = _import_lightgbm()
        metadata = _read_metadata(path / METADATA_FILENAME)
        model = lightgbm.Booster(model_file=str(path / MODEL_FILENAME))
        return cls(
            model=model,
            feature_names=_as_string_tuple(metadata["feature_names"]),
            params=_as_params(metadata["params"]),
        )

    def predict(self, features: FloatArray) -> FloatArray:
        # Both older schemas are exact prefixes of the current input.
        schemas = (LEGACY_FEATURE_NAMES, INTEREST_FEATURE_NAMES, FEATURE_NAMES)
        if self.feature_names in schemas and features.shape[1] in {len(s) for s in schemas}:
            if features.shape[1] < len(self.feature_names):
                raise ValueError("Missing features for this ranker")
            features = features[:, :len(self.feature_names)]
        return as_float_vector(_booster(self._model).predict(features))

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        booster = _booster(self._model)
        booster.save_model(str(path / MODEL_FILENAME))
        (path / METADATA_FILENAME).write_text(
            json.dumps(
                {
                    "model_type": "lightgbm_lambdarank",
                    "feature_names": list(self._feature_names),
                    "params": self._params,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


def _import_lightgbm() -> Any:
    try:
        return importlib.import_module("lightgbm")
    except ImportError as exc:
        msg = 'LightGBM is required. Install ML dependencies with: python -m pip install -e ".[ml]"'
        raise LightGbmUnavailableError(msg) from exc


def _booster(model: Any) -> Any:
    if hasattr(model, "booster_"):
        return model.booster_
    return model


def _read_metadata(path: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))


def _as_string_tuple(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        msg = "Ranker metadata contains invalid feature names"
        raise ValueError(msg)
    return tuple(value)


def _as_params(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        msg = "Ranker metadata contains invalid params"
        raise ValueError(msg)
    return {str(key): item for key, item in value.items()}
