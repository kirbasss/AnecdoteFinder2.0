from __future__ import annotations

import numpy as np
import pytest

from ml.vectors import as_float_matrix, as_float_vector, normalize_vector, normalize_vectors


def test_as_float_matrix_rejects_invalid_shape() -> None:
    with pytest.raises(ValueError, match="Expected a 2D matrix"):
        as_float_matrix([1.0, 2.0, 3.0])


def test_as_float_vector_rejects_nan() -> None:
    with pytest.raises(ValueError, match="NaN"):
        as_float_vector([1.0, np.nan])


def test_normalize_vectors_keeps_zero_vector_stable() -> None:
    vectors = normalize_vectors([[3.0, 4.0], [0.0, 0.0]])

    assert np.allclose(vectors[0], [0.6, 0.8])
    assert np.allclose(vectors[1], [0.0, 0.0])


def test_normalize_vector_returns_unit_vector() -> None:
    vector = normalize_vector([10.0, 0.0])

    assert np.allclose(vector, [1.0, 0.0])

