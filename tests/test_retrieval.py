import hashlib

import pytest

from enterprise_ai.config import Settings
from enterprise_ai.ingestion import Ingestor
from enterprise_ai.retrieval import Embedder, Retriever
from enterprise_ai.storage import Store


class HashEmbeddings:
    """Deterministic test double for index lifecycle ONLY, not semantic quality."""

    def encode(self, texts):
        return [[v / 255 for v in hashlib.sha256(t.encode()).digest()] for t in texts]


@pytest.fixture
def components(tmp_path):
    settings = Settings(data_dir=tmp_path, _env_file=None)
    store = Store(settings.db_path)
    return settings, store, Ingestor(store, settings)


def test_reconcile_retry_stale_and_delete(components):
    settings, store, ingest = components
    doc, _ = ingest.ingest("backup.md", b"# Backups\nBackup retention is thirty days.")
    retriever = Retriever(store, settings, HashEmbeddings())
    assert retriever.status()["missing"] == 1
    assert retriever.reconcile()["missing"] == 0
    assert retriever.reconcile()["indexed_chunks"] == 1
    assert store.document(doc.id).index_status == "indexed"
    chunk = store.chunks()[0]
    retriever.collection.delete(ids=[chunk.id])
    assert retriever.status()["missing"] == 1
    retriever.reconcile()
    retriever.collection.upsert(
        ids=["stale"],
        embeddings=[[0.1] * 32],
        metadatas=[{"document_id": "gone", "source": "gone"}],
    )
    assert retriever.status()["stale"] == 1
    assert retriever.reconcile()["stale"] == 0
    assert retriever.search("retention", "dense")[0].chunk.id == chunk.id
    assert retriever.delete(doc.id)
    assert retriever.collection.count() == 0 and not store.chunks()


def test_partial_index_failure_is_repairable(components):
    settings, store, ingest = components
    doc, _ = ingest.ingest("x.txt", b"A recoverable document.")

    class Broken:
        def encode(self, texts):
            raise RuntimeError("interrupted")

    retriever = Retriever(store, settings, Broken())
    with pytest.raises(RuntimeError, match="interrupted"):
        retriever.reconcile()
    assert store.document(doc.id).index_status == "error"
    retriever.embedder = HashEmbeddings()
    assert retriever.reconcile()["missing"] == 0


def test_bm25_and_deleted_canonical_filter(components):
    settings, store, ingest = components
    for name, content in [
        ("backup", b"Retention of backups is thirty days."),
        ("leave", b"Annual leave allowance is twenty days."),
        ("travel", b"Travel requires manager approval."),
    ]:
        ingest.ingest(name + ".txt", content)
    retriever = Retriever(store, settings, HashEmbeddings())
    assert retriever.search("backup retention", "bm25")[0].chunk.source == "backup.txt"
    retriever.reconcile()
    for doc in store.documents():
        store.delete(doc.id)
    assert retriever.search("retention", "dense") == []


def test_many_stale_vectors_cannot_hide_canonical_evidence(components):
    settings, store, ingest = components
    ingest.ingest("canonical.txt", b"The canonical policy remains available.")
    retriever = Retriever(store, settings, HashEmbeddings())
    retriever.reconcile()
    vector = retriever.embedder.encode(["question"])[0]
    retriever.collection.upsert(
        ids=[f"stale-{i}" for i in range(40)],
        embeddings=[vector] * 40,
        metadatas=[{"document_id": "deleted"}] * 40,
    )
    assert retriever.search("question", "dense", 1)[0].chunk.source == "canonical.txt"


@pytest.mark.model
def test_real_cpu_embeddings_and_persistence(components):
    settings, store, ingest = components
    ingest.ingest("leave.txt", b"Employees receive twenty days of paid annual vacation.")
    ingest.ingest("backup.txt", b"Database snapshots are retained for thirty days.")
    ingest.ingest(
        "incident.txt", b"Critical incidents must be acknowledged within fifteen minutes."
    )
    retriever = Retriever(store, settings)
    assert retriever.reconcile()["missing"] == 0
    hits = retriever.search("How much time off can staff take?", "dense", 3)
    assert hits[0].chunk.source == "leave.txt"
    vector = retriever.embedder.encode(["vacation"])[0]
    assert len(vector) == 384
    assert sum(v * v for v in vector) == pytest.approx(1, abs=1e-5)
    reopened = Retriever(Store(settings.db_path), settings)
    assert reopened.status()["indexed_chunks"] == 3
    assert (
        reopened.search("How long are database backups kept?", "dense", 1)[0].chunk.source
        == "backup.txt"
    )
    assert isinstance(reopened.embedder, Embedder)


@pytest.mark.model
def test_real_cpu_api_lifecycle(tmp_path):
    from fastapi.testclient import TestClient

    from enterprise_ai.api import create_app

    settings = Settings(data_dir=tmp_path, _env_file=None)
    with TestClient(create_app(settings)) as client:
        doc = client.post(
            "/documents",
            files={
                "file": (
                    "leave.txt",
                    b"Employees receive twenty days of paid annual vacation.",
                )
            },
        ).json()["document"]
        client.post(
            "/documents",
            files={
                "file": (
                    "backup.txt",
                    b"Database snapshots are retained for thirty days.",
                )
            },
        )
        assert client.post("/index/reconcile").json()["missing"] == 0
        hits = client.post(
            "/retrieve", json={"question": "How much time off can staff take?"}
        ).json()
        assert hits[0]["chunk"]["source"] == "leave.txt"
        answer = client.post("/ask", json={"question": "How much vacation is allowed?"}).json()
        assert answer["abstained"] and "disabled" in answer["warnings"][0]
        assert client.delete("/documents/" + doc["id"]).status_code == 200
        assert client.get("/index/status").json()["indexed_chunks"] == 1
