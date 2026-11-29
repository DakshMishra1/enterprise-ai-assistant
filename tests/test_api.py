import httpx
import pytest
from fastapi.testclient import TestClient

from enterprise_ai.api import create_app
from enterprise_ai.config import Settings
from enterprise_ai.models import Claim, GeneratedAnswer


class TestEmbeddings:
    def encode(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


class QuotationProvider:
    """Explicit API test double; never used by the application or quality benchmark."""

    def generate(self, question, evidence):
        import json

        item = json.loads(evidence)[0]
        return GeneratedAnswer(
            abstain=False,
            claims=[
                Claim(quote=item["text"], chunk_id=item["chunk_id"]),
            ],
        )


@pytest.fixture
def client(tmp_path):
    app = create_app(
        Settings(data_dir=tmp_path, _env_file=None), TestEmbeddings(), QuotationProvider()
    )
    with TestClient(app) as client:
        yield client


def test_api_document_question_and_delete_lifecycle(client):
    assert client.get("/health").json()["status"] == "ok"
    response = client.post(
        "/documents", files={"file": ("policy.md", b"# Leave\nAnnual leave is twenty days.")}
    )
    assert response.status_code == 201
    doc_id = response.json()["document"]["id"]
    assert client.get("/documents").json()[0]["index_status"] == "pending"
    assert client.get("/index/status").json()["missing"] == 1
    assert client.post("/index/reconcile").json()["missing"] == 0
    hits = client.post("/retrieve", json={"question": "annual leave"}).json()
    assert hits[0]["chunk"]["document_id"] == doc_id
    answer = client.post("/ask", json={"question": "annual leave"})
    assert answer.status_code == 200 and not answer.json()["abstained"]
    assert answer.json()["citations"][0]["section"] == "Leave"
    assert "Server-Timing" in answer.headers and "X-Request-ID" in answer.headers
    assert client.delete(f"/documents/{doc_id}").status_code == 200
    assert client.get("/documents").json() == []
    assert client.get("/index/status").json()["indexed_chunks"] == 0
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_api_validation(client):
    assert client.post("/documents", files={"file": ("bad.exe", b"hello")}).status_code == 422
    assert client.post("/retrieve", json={"question": "", "top_k": 0}).status_code == 422
    assert client.post("/retrieve", json={"question": "hi", "unknown": 1}).status_code == 422
    assert client.get("/openapi.json").status_code == 200
    assert client.post("/retrieve", json={"question": "   "}).status_code == 422
    invalid = client.post("/retrieve", json={"question": {"private": "synthetic marker"}})
    assert invalid.status_code == 422 and "synthetic marker" not in invalid.text


def test_generation_status_rejects_malformed_model_list(tmp_path, monkeypatch):
    def get(url, *, headers, timeout, trust_env):
        assert headers == {"Authorization": "Bearer test-key"}
        assert not trust_env
        return httpx.Response(200, json={"data": [None]}, request=httpx.Request("GET", url))

    monkeypatch.setattr("enterprise_ai.api.httpx.get", get)
    settings = Settings(data_dir=tmp_path, llm_enabled=True, llm_api_key="test-key", _env_file=None)
    with TestClient(create_app(settings)) as client:
        result = client.get("/generation/status")
        assert result.status_code == 200 and result.json()["ready"] is False


def test_body_size_limit_including_streamed_requests(tmp_path):
    app = create_app(Settings(data_dir=tmp_path, max_upload_mb=1, _env_file=None))
    with TestClient(app) as client:
        assert (
            client.post(
                "/documents",
                content=b"",
                headers={
                    "content-length": "2000000",
                    "content-type": "multipart/form-data; boundary=x",
                },
            ).status_code
            == 413
        )
        payload = (
            b'--x\r\nContent-Disposition: form-data; name="file"; filename="large.txt"\r\n'
            b"Content-Type: text/plain\r\n\r\n" + b"a" * 1_200_000 + b"\r\n--x--\r\n"
        )
        response = client.post(
            "/documents",
            content=iter([payload]),
            headers={
                "content-type": "multipart/form-data; boundary=x",
            },
        )
        assert response.status_code == 413
        assert client.get("/documents").json() == []


def test_operations_http_provenance(tmp_path):
    from pathlib import Path

    from enterprise_ai.sql_tool import seed_database

    seed_database(tmp_path / "operations.sqlite3", Path("data/sample_database/seed.sql"))
    with TestClient(create_app(Settings(data_dir=tmp_path, _env_file=None))) as client:
        answer = client.post(
            "/ask", json={"question": "How many open tickets by department?", "mode": "operations"}
        ).json()
        assert not answer["abstained"] and answer["route"] == "sql"
        assert sum(row[1] for row in answer["sql"]["rows"]) == 6


def test_disabled_generation_api(tmp_path):
    app = create_app(Settings(data_dir=tmp_path, _env_file=None), TestEmbeddings())
    with TestClient(app) as client:
        client.post("/documents", files={"file": ("x.txt", b"Policy is twenty days.")})
        client.post("/index/reconcile")
        answer = client.post("/ask", json={"question": "policy"}).json()
        assert answer["abstained"] and "disabled" in answer["warnings"][0]
