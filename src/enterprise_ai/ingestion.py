import hashlib
import re
from datetime import UTC, datetime
from pathlib import Path

import pymupdf

from enterprise_ai.config import Settings
from enterprise_ai.models import Chunk, Document
from enterprise_ai.storage import Store


class IngestionError(ValueError):
    pass


def extract(name: str, content: bytes) -> list[tuple[str, int | None, str | None]]:
    suffix = Path(name).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise IngestionError("Supported file types: PDF, UTF-8 TXT and Markdown.")
    if suffix == ".pdf":
        if not content.startswith(b"%PDF-"):
            raise IngestionError("File does not have a PDF signature.")
        try:
            with pymupdf.open(stream=content, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise IngestionError("Password-protected PDFs are not supported.")
                if pdf.page_count > 1000:
                    raise IngestionError("PDF exceeds the 1,000 page limit.")
                return [(p.get_text(), i + 1, None) for i, p in enumerate(pdf)]
        except (pymupdf.FileDataError, RuntimeError) as exc:
            raise IngestionError("PDF could not be read.") from exc
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestionError("Text files must use UTF-8 encoding.") from exc
    if "\x00" in text:
        raise IngestionError("Binary content is not supported.")
    if suffix == ".txt":
        return [(text, None, None)]
    parts, lines, section = [], [], None
    for line in text.splitlines():
        if re.match(r"^#{1,6}\s+", line):
            if lines:
                parts.append(("\n".join(lines), None, section))
            section = re.sub(r"^#{1,6}\s+", "", line).strip()
            lines = [line]
        else:
            lines.append(line)
    if lines:
        parts.append(("\n".join(lines), None, section))
    return parts


def make_chunks(document_id: str, name: str, parts, words: int, overlap: int) -> list[Chunk]:
    if not 0 <= overlap < words:
        raise IngestionError("Chunk overlap must be smaller than chunk size.")
    result = []
    total_chars = 0
    for text, page, section in parts:
        tokens = text.split()
        for start in range(0, len(tokens), words - overlap):
            body = " ".join(tokens[start : start + words])
            if not body:
                continue
            total_chars += len(body)
            if total_chars > 20_000_000:
                raise IngestionError("Extracted text exceeds the processing limit.")
            ordinal = len(result)
            identity = f"v1:{document_id}:{ordinal}:{page}:{section}:{body}"
            result.append(
                Chunk(
                    id=hashlib.sha256(identity.encode()).hexdigest(),
                    document_id=document_id,
                    ordinal=ordinal,
                    text=body,
                    source=name,
                    page=page,
                    section=section,
                )
            )
            if start + words >= len(tokens):
                break
    return result


class Ingestor:
    def __init__(self, store: Store, settings: Settings):
        self.store, self.settings = store, settings

    def ingest(self, name: str, content: bytes) -> tuple[Document, bool]:
        name = name.replace("\\", "/").rsplit("/", 1)[-1].strip()
        if not name or len(name) > 255:
            raise IngestionError("A valid filename of at most 255 characters is required.")
        if not content or len(content) > self.settings.max_upload_mb * 1024 * 1024:
            raise IngestionError(f"File must be non-empty and <= {self.settings.max_upload_mb} MB.")
        # Validate type even on duplicate uploads; content hash alone identifies documents.
        parts = extract(name, content)
        digest = hashlib.sha256(content).hexdigest()
        existing = self.store.document(digest)
        if existing:
            return existing, False
        chunks = make_chunks(
            digest,
            name,
            parts,
            self.settings.chunk_words,
            self.settings.chunk_overlap,
        )
        if not chunks:
            raise IngestionError("No extractable text. Scanned PDFs require OCR before upload.")
        document = Document(
            id=digest,
            name=name,
            sha256=digest,
            size=len(content),
            created_at=datetime.now(UTC).isoformat(),
            chunks=len(chunks),
            index_status="pending",
        )
        created = self.store.insert(document, chunks)
        return self.store.document(digest), created
