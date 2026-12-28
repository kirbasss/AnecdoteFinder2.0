from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float32]


def as_float_matrix(values: ArrayLike) -> FloatArray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2:
        msg = f"Expected a 2D matrix, got {array.ndim}D"
        raise ValueError(msg)
    if not np.all(np.isfinite(array)):
        msg = "Vector matrix contains NaN or infinite values"
        raise ValueError(msg)
    return array


def as_float_vector(values: ArrayLike) -> FloatArray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 1:
        msg = f"Expected a 1D vector, got {array.ndim}D"
        raise ValueError(msg)
    if not np.all(np.isfinite(array)):
        msg = "Vector contains NaN or infinite values"
        raise ValueError(msg)
    return array


def normalize_vectors(vectors: ArrayLike, *, epsilon: float = 1e-12) -> FloatArray:
    matrix = as_float_matrix(vectors)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    normalized = matrix / np.maximum(norms, epsilon)
    return cast(FloatArray, normalized.astype(np.float32, copy=False))


def normalize_vector(vector: ArrayLike, *, epsilon: float = 1e-12) -> FloatArray:
    matrix = np.expand_dims(as_float_vector(vector), axis=0)
    return cast(FloatArray, normalize_vectors(matrix, epsilon=epsilon)[0])
