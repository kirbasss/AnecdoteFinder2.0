from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.routes import search
from core.config import Settings
from ml.inference import create_search_service_from_artifacts


def test_recommendations_endpoint_returns_503_when_artifacts_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(faiss_index_path=tmp_path / "missing.index")
    monkeypatch.setattr(
        search, "get_search_service", lambda: create_search_service_from_artifacts(settings),
    )
    client = TestClient(create_app())

    response = client.get("/users/1/recommendations?limit=3")

    assert response.status_code == 503
    assert response.json()["detail"]
