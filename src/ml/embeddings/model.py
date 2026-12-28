from __future__ import annotations

import hashlib
import importlib
import re
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from core.config import configure_ml_environment
from ml.vectors import FloatArray, as_float_matrix, normalize_vectors

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


class TextEmbedder(Protocol):
    @property
    def model_name(self) -> str:
        ...

    def encode(self, texts: Sequence[str], *, batch_size: int = 32) -> FloatArray:
        ...


class SentenceTransformerTextEmbedder:
    def __init__(
        self,
        model_name: str,
        *,
        token: str | None = None,
        show_progress_bar: bool = False,
    ) -> None:
        self._model_name = model_name
        self._show_progress_bar = show_progress_bar
        self._token = token
        self._model: Any = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def encode(self, texts: Sequence[str], *, batch_size: int = 32) -> FloatArray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        # Recommendation-only runs query FAISS by vector and never need a text encoder.
        if self._model is None:
            configure_ml_environment()
            self._model = _load_sentence_transformer(
                _import_sentence_transformers().SentenceTransformer,
                model_name=self._model_name,
                token=self._token,
            )
        vectors = self._model.encode(
            list(texts),
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=self._show_progress_bar,
        )
        return as_float_matrix(vectors)


class HashingTextEmbedder:
    """Small deterministic embedder used for tests and local pipeline smoke checks."""

    def __init__(self, *, dimension: int = 384) -> None:
        if dimension <= 0:
            msg = "Hashing embedding dimension must be positive"
            raise ValueError(msg)
        self._dimension = dimension

    @property
    def model_name(self) -> str:
        return f"hashing-{self._dimension}"

    def encode(self, texts: Sequence[str], *, batch_size: int = 32) -> FloatArray:
        del batch_size

        vectors = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(text.casefold()) or [text.casefold()]
            for token in tokens:
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], byteorder="big") % self._dimension
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vectors[row, bucket] += sign

        return normalize_vectors(vectors)


def build_text_embedder(
    *,
    model_name: str,
    token: str | None = None,
    backend: str = "sentence-transformers",
    hashing_dimension: int = 384,
    show_progress_bar: bool = False,
) -> TextEmbedder:
    if backend == "sentence-transformers":
        return SentenceTransformerTextEmbedder(
            model_name,
            token=token,
            show_progress_bar=show_progress_bar,
        )
    if backend == "hashing":
        return HashingTextEmbedder(dimension=hashing_dimension)

    msg = f"Unsupported embedding backend: {backend}"
    raise ValueError(msg)


def _import_sentence_transformers() -> Any:
    try:
        return importlib.import_module("sentence_transformers")
    except ImportError as exc:
        msg = (
            "sentence-transformers is required for real embedding generation. "
            "Install it with: python -m pip install -e \".[ml]\""
        )
        raise RuntimeError(msg) from exc


def _load_sentence_transformer(
    sentence_transformer: Any,
    *,
    model_name: str,
    token: str | None,
) -> Any:
    if token is None:
        return sentence_transformer(model_name)

    try:
        return sentence_transformer(model_name, token=token)
    except TypeError:
        return sentence_transformer(model_name, use_auth_token=token)
