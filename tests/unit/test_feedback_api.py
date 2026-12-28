from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import create_app


def test_feedback_endpoint_rejects_view_as_feedback() -> None:
    client = TestClient(create_app())

    response = client.post(
        "/feedback",
        json={"user_id": 1, "joke_id": 1, "feedback": "VIEW"},
    )

    assert response.status_code == 422
    assert response.json()["detail"]
