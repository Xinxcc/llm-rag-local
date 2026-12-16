import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import Settings
from app.rag import RagService
from tests.fakes import fake_providers

KEY = {"x-api-key": "test-key"}


@pytest.fixture
def client(kb):
    s = Settings(knowledge_dir=str(kb), api_key="test-key")
    svc = RagService(s, fake_providers())
    main.app.dependency_overrides[main.get_settings] = lambda: s
    main.app.dependency_overrides[main.get_service] = lambda: svc
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def test_health_needs_no_key(client):
    assert client.get("/health").json()["status"] == "ok"


def test_query_requires_key(client):
    assert client.post("/query", json={"query": "x"}).status_code == 401
    assert client.post("/query", json={"query": "x"}, headers={"x-api-key": "wrong"}).status_code == 401


def test_ingest_then_query(client):
    r = client.post("/ingest", json={}, headers=KEY)
    assert r.json() == {"files_processed": 2, "chunks_upserted": 2}
    r = client.post("/query", json={"query": "laptop password"}, headers=KEY).json()
    assert r["citations"][0]["source"] == "it.txt"
    assert r["citations"][0]["number"] == 1


def test_subdir_cannot_escape_knowledge_dir(client):
    assert client.post("/ingest", json={"subdir": "../"}, headers=KEY).status_code == 400
    assert client.post("/ingest", json={"subdir": "hr"}, headers=KEY).status_code == 200
