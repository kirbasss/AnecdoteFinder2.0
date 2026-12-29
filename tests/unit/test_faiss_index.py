from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml.retrieval import FaissVectorIndex, build_faiss_flat_index
from ml.retrieval.faiss_index import load_faiss_vector_index, save_faiss_index
from ml.vectors import as_float_matrix, as_float_vector


def test_faiss_index_searches_when_faiss_is_installed() -> None:
    pytest.importorskip("faiss")

    embeddings = as_float_matrix([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]])
    raw_index = build_faiss_flat_index(embeddings)
    index = FaissVectorIndex(index=raw_index, joke_ids=[1, 2, 3])

    hits = index.search_by_vector(as_float_vector([1.0, 0.0]), limit=2)

    assert [hit.joke_id for hit in hits] == [1, 2]
    assert np.isclose(hits[0].score, 1.0)


def test_read_only_index_supports_search_and_reconstruction(tmp_path: Path) -> None:
    pytest.importorskip("faiss")
    path = tmp_path / "jokes.index"
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps([58, 12]), encoding="utf-8")
    save_faiss_index(build_faiss_flat_index(as_float_matrix([[1, 0], [0, 1]])), path)
    index = load_faiss_vector_index(index_path=path, joke_ids_path=ids)
    index.warm_up()
    hits = index.search_by_vector(index.get_vector(12), limit=2)
    assert [h.joke_id for h in hits] == [12, 58]

