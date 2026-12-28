from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.routes import search
from core.config import Settings
from ml.inference import create_search_service_from_artifacts


@pytest.fixture(autouse=True)
def missing_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(faiss_index_path=tmp_path / "missing.index")
    monkeypatch.setattr(
        search, "get_search_service", lambda: create_search_service_from_artifacts(settings),
    )


def test_search_endpoint_returns_503_when_artifacts_are_missing() -> None:
    client = TestClient(create_app())

    response = client.post("/search", json={"query": "work", "limit": 3})

    assert response.status_code == 503
    assert response.json()["detail"]

