import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from enterprise_ai.models import Chunk, Document


class Store:
    """SQLite is canonical. Index status is advisory; reconciliation checks actual IDs."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE,
                    size INTEGER NOT NULL, created_at TEXT NOT NULL,
                    index_status TEXT NOT NULL DEFAULT 'pending'
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY, document_id TEXT NOT NULL
                    REFERENCES documents(id) ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL, payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS chunks_document ON chunks(document_id);
            """)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=10000")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def documents(self) -> list[Document]:
        with self.connect() as conn:
            rows = conn.execute("""
                SELECT d.*, COUNT(c.id) AS chunks FROM documents d
                LEFT JOIN chunks c ON c.document_id=d.id
                GROUP BY d.id ORDER BY d.created_at, d.id
            """).fetchall()
        return [Document(**dict(row)) for row in rows]

    def document(self, document_id: str) -> Document | None:
        return next((d for d in self.documents() if d.id == document_id), None)

    def insert(self, document: Document, chunks: list[Chunk]) -> bool:
        with self.connect() as conn:
            cursor = conn.execute(
                "INSERT OR IGNORE INTO documents VALUES (?, ?, ?, ?, ?, ?)",
                (
                    document.id,
                    document.name,
                    document.sha256,
                    document.size,
                    document.created_at,
                    "pending",
                ),
            )
            if cursor.rowcount == 0:
                return False
            conn.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?)",
                [(c.id, c.document_id, c.ordinal, c.model_dump_json()) for c in chunks],
            )
        return True

    def chunks(self) -> list[Chunk]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT payload FROM chunks ORDER BY document_id, ordinal"
            ).fetchall()
        return [Chunk(**json.loads(row[0])) for row in rows]

    def delete(self, document_id: str) -> bool:
        with self.connect() as conn:
            return conn.execute("DELETE FROM documents WHERE id=?", (document_id,)).rowcount > 0

    def set_index_status(self, document_id: str, status: str):
        with self.connect() as conn:
            conn.execute("UPDATE documents SET index_status=? WHERE id=?", (status, document_id))
