import sqlite3

import pymupdf
import pytest

from enterprise_ai.config import Settings
from enterprise_ai.ingestion import IngestionError, Ingestor, make_chunks
from enterprise_ai.models import Chunk
from enterprise_ai.storage import Store


@pytest.fixture
def setup(tmp_path):
    settings = Settings(data_dir=tmp_path, _env_file=None)
    store = Store(settings.db_path)
    return Ingestor(store, settings), store


@pytest.mark.parametrize("name", ["policy.txt", "policy.md", "POLICY.TXT"])
def test_ingest_duplicate_and_delete(setup, name):
    ingest, store = setup
    first, created = ingest.ingest(name, b"# Policy\nBackups are retained for thirty days.")
    again, duplicate = ingest.ingest(name, b"# Policy\nBackups are retained for thirty days.")
    assert created and not duplicate and first.id == again.id
    assert store.chunks()[0].document_id == first.id
    assert store.delete(first.id)
    assert store.chunks() == [] and store.documents() == []
    assert not store.delete(first.id)


def test_pdf_pages(setup):
    ingest, store = setup
    with pymupdf.open() as pdf:
        for text in ["First page policy", "Second page procedure"]:
            page = pdf.new_page()
            page.insert_text((50, 50), text)
        payload = pdf.tobytes()
    doc, _ = ingest.ingest("policy.pdf", payload)
    assert doc.chunks == 2
    assert [c.page for c in store.chunks()] == [1, 2]


@pytest.mark.parametrize(
    "name,content",
    [
        ("empty.txt", b""),
        ("x.exe", b"text"),
        ("fake.pdf", b"text"),
        ("bad.txt", b"\xff"),
        ("binary.txt", b"a\x00b"),
        ("blank.md", b" \n "),
    ],
)
def test_invalid_files_leave_no_rows(setup, name, content):
    ingest, store = setup
    with pytest.raises(IngestionError):
        ingest.ingest(name, content)
    assert not store.documents()


def test_chunk_identity_and_overlap():
    text = " ".join(str(i) for i in range(320))
    a = make_chunks("doc", "x.txt", [(text, None, None)], 100, 20)
    b = make_chunks("doc", "x.txt", [(text, None, None)], 100, 20)
    assert a == b and len({c.id for c in a}) == len(a)
    assert a[0].text.split()[-20:] == a[1].text.split()[:20]
    assert a[-1].text.split()[-1] == "319"


def test_transaction_rollback(setup):
    ingest, store = setup
    doc, _ = ingest.ingest("x.md", b"# One\nA valid sentence.")
    store.delete(doc.id)
    bad = Chunk(id="duplicate", document_id=doc.id, ordinal=0, text="x", source="x")
    with pytest.raises(sqlite3.IntegrityError):
        store.insert(doc, [bad, bad])
    assert store.documents() == [] and store.chunks() == []
    assert store.insert(doc, [bad])


def test_sections_and_filename(setup):
    ingest, store = setup
    doc, _ = ingest.ingest("../../safe.md", b"# Alpha\nFirst rule.\n## Beta\nSecond rule.")
    assert doc.name == "safe.md"
    assert [c.section for c in store.chunks()] == ["Alpha", "Beta"]


def test_upload_size(setup):
    ingest, _ = setup
    ingest.settings.max_upload_mb = 1
    with pytest.raises(IngestionError, match="MB"):
        ingest.ingest("big.txt", b"x" * (1024 * 1024 + 1))
