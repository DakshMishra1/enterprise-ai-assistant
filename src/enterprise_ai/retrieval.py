import hashlib
import math
import re
import threading
from collections import Counter

from rank_bm25 import BM25Okapi

from enterprise_ai.config import Settings
from enterprise_ai.models import Hit
from enterprise_ai.storage import Store


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Embedder:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self._lock = threading.RLock()

    def encode(self, texts: list[str]) -> list[list[float]]:
        # Lazy loading keeps health checks and BM25 usable without a model download.
        with self._lock:
            if self._model is None:
                from huggingface_hub import snapshot_download
                from sentence_transformers import SentenceTransformer

                def load(local_only):
                    snapshot = snapshot_download(
                        self.settings.embedding_model,
                        revision=self.settings.embedding_revision,
                        cache_dir=str(self.settings.model_cache_dir),
                        local_files_only=local_only,
                        allow_patterns=["*.json", "*.safetensors", "*.txt"],
                        max_workers=2,
                    )
                    # A real local path prevents optional Transformers processor probes to 'main'.
                    return SentenceTransformer(
                        snapshot, device="cpu", trust_remote_code=False, local_files_only=True
                    )

                try:
                    self._model = load(True)
                except OSError:
                    self._model = load(False)
            return self._model.encode(
                texts,
                batch_size=self.settings.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()


class Retriever:
    def __init__(self, store: Store, settings: Settings, embedder=None):
        self.store, self.settings = store, settings
        self.embedder = embedder or Embedder(settings)
        self.lock = threading.RLock()
        self._collection = None

    @property
    def collection(self):
        if self._collection is None:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self._client = chromadb.PersistentClient(
                path=str(self.settings.data_dir / "chroma"),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            signature = hashlib.sha256(
                f"{self.settings.embedding_model}@{self.settings.embedding_revision}".encode()
            ).hexdigest()[:16]
            self._collection = self._client.get_or_create_collection(
                f"chunks-{signature}",
                embedding_function=None,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def index_ids(self) -> set[str]:
        ids = set()
        for offset in range(0, self.collection.count(), 1000):
            ids.update(self.collection.get(limit=1000, offset=offset, include=[])["ids"])
        return ids

    def status(self) -> dict:
        with self.lock:
            canonical = {c.id for c in self.store.chunks()}
            indexed = self.index_ids()
            return {
                "canonical_chunks": len(canonical),
                "indexed_chunks": len(indexed),
                "missing": len(canonical - indexed),
                "stale": len(indexed - canonical),
                "model": self.settings.embedding_model,
                "revision": self.settings.embedding_revision,
            }

    def reconcile(self, rebuild: bool = False) -> dict:
        with self.lock:
            chunks = self.store.chunks()
            canonical = {c.id for c in chunks}
            indexed = self.index_ids()
            if stale := sorted(indexed - canonical):
                self.collection.delete(ids=stale)
            pending = chunks if rebuild else [c for c in chunks if c.id not in indexed]
            affected = {c.document_id for c in pending}
            try:
                for start in range(0, len(pending), self.settings.batch_size):
                    batch = pending[start : start + self.settings.batch_size]
                    self.collection.upsert(
                        ids=[c.id for c in batch],
                        embeddings=self.embedder.encode([c.text for c in batch]),
                        metadatas=[
                            {"document_id": c.document_id, "source": c.source} for c in batch
                        ],
                    )
            except Exception:
                for doc_id in affected:
                    self.store.set_index_status(doc_id, "error")
                raise
            # Atomic batches can be safely retried after interruption.
            indexed = self.index_ids()
            for doc in self.store.documents():
                ids = {c.id for c in chunks if c.document_id == doc.id}
                self.store.set_index_status(doc.id, "indexed" if ids <= indexed else "pending")
            return self.status()

    def delete(self, document_id: str) -> bool:
        with self.lock:
            # Commit canonical deletion first. Retrieval always filters through SQLite.
            deleted = self.store.delete(document_id)
            if deleted:
                self.collection.delete(where={"document_id": document_id})
            return deleted

    def search(self, question: str, method: str = "dense", top_k: int | None = None) -> list[Hit]:
        top_k = self.settings.top_k if top_k is None else top_k
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20.")
        if not question.strip():
            return []
        with self.lock:
            chunks = self.store.chunks()
            if not chunks:
                return []
            if method == "bm25":
                corpus = [tokenize(c.text) or ["_"] for c in chunks]
                index = BM25Okapi(corpus)
                frequencies = Counter(t for document in corpus for t in set(document))
                # Positive Robertson IDF avoids negative/zero scores on tiny corpora.
                index.idf = {
                    t: math.log(1 + (len(corpus) - df + 0.5) / (df + 0.5))
                    for t, df in frequencies.items()
                }
                scores = index.get_scores(tokenize(question))
                ranked = sorted(zip(chunks, scores, strict=True), key=lambda x: (-x[1], x[0].id))
                return [
                    Hit(chunk=c, score=float(s), method="bm25") for c, s in ranked[:top_k] if s > 0
                ]
            if method != "dense":
                raise ValueError("Unknown retrieval method.")
            if self.collection.count() == 0:
                return []
            lookup = {c.id: c for c in chunks}
            query_vector = self.embedder.encode([question])
            total = self.collection.count()
            count = min(top_k + 20, total)
            while True:
                result = self.collection.query(
                    query_embeddings=query_vector,
                    n_results=count,
                    include=["distances"],
                )
                hits = [
                    Hit(chunk=lookup[cid], score=float(1 - distance), method="dense")
                    for cid, distance in zip(result["ids"][0], result["distances"][0], strict=True)
                    if cid in lookup
                ]
                if len(hits) >= top_k or count == total:
                    return hits[:top_k]
                # Interrupted deletions must not hide valid evidence behind many stale vectors.
                count = min(total, count * 2)
