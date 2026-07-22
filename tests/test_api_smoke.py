from fastapi.testclient import TestClient

from app.main import app
from app.routers import retrieval
import src.anomalybox


client = TestClient(app)


def test_anomalybox_package_is_importable() -> None:
    assert src.anomalybox.__doc__


def test_health_endpoint() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_openapi_is_available() -> None:
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert response.json()["info"]["title"] == "AutoDrive-KB-RAG API"


def test_retrieval_status_does_not_load_embedding_model(monkeypatch) -> None:
    def fail_if_initialized() -> None:
        raise AssertionError("retrieval model must not load during smoke tests")

    monkeypatch.setattr(retrieval, "RetrievalService", fail_if_initialized)
    assert retrieval._retrieval_service is None

    response = client.get("/api/v1/retrieval/status")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "module": "retrieval",
        "total_indexed_chunk_count": 0,
    }
    assert retrieval._retrieval_service is None
