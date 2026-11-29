import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from enterprise_ai.config import Settings
from enterprise_ai.ingestion import IngestionError, Ingestor
from enterprise_ai.models import Answer, AskRequest, Document, Hit, SearchRequest
from enterprise_ai.rag import LOCAL_LLM_HOSTS, RAG
from enterprise_ai.retrieval import Retriever
from enterprise_ai.storage import Store

logger = logging.getLogger("enterprise_ai")


class UploadLimitMiddleware:
    """Bound multipart uploads even when the sender omits Content-Length."""

    def __init__(self, app, limit: int):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/documents":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        try:
            declared = int(headers.get(b"content-length", b"0"))
        except ValueError:
            response = JSONResponse(status_code=400, content={"detail": "Invalid Content-Length."})
            return await response(scope, receive, send)
        if declared > self.limit:
            response = JSONResponse(
                status_code=413, content={"detail": "Upload body is too large."}
            )
            return await response(scope, receive, send)
        consumed = 0

        async def bounded_receive():
            nonlocal consumed
            message = await receive()
            if message["type"] == "http.request":
                consumed += len(message.get("body", b""))
                if consumed > self.limit:
                    raise HTTPException(413, "Upload body is too large.")
            return message

        return await self.app(scope, bounded_receive, send)


def create_app(settings: Settings | None = None, embedder=None, provider=None) -> FastAPI:
    settings = settings or Settings()
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler())
    logger.setLevel(logging.INFO)
    logger.propagate = False

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.store = Store(settings.db_path)
        app.state.ingestor = Ingestor(app.state.store, settings)
        app.state.retriever = Retriever(app.state.store, settings, embedder)
        app.state.rag = RAG(settings, provider)
        yield
        # Connections and provider clients use scoped context managers; Chroma flushes writes.

    app = FastAPI(title="Enterprise AI Knowledge & Operations", version="0.1.0", lifespan=lifespan)
    app.add_middleware(UploadLimitMiddleware, limit=settings.max_upload_mb * 1024 * 1024 + 65536)

    @app.middleware("http")
    async def request_metrics(request: Request, call_next):
        start = time.perf_counter()
        request_id = uuid.uuid4().hex
        response = await call_next(request)
        elapsed = round((time.perf_counter() - start) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        response.headers["Server-Timing"] = f"total;dur={elapsed}"
        logger.info(
            json.dumps(
                {
                    "event": "request",
                    "request_id": request_id,
                    "method": request.method,
                    "path": getattr(request.scope.get("route"), "path", None),
                    "status": response.status_code,
                    "latency_ms": elapsed,
                }
            )
        )
        return response

    @app.exception_handler(IngestionError)
    async def ingestion_error(request, exc):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        detail = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.get("/health")
    def health():
        with app.state.store.connect() as conn:
            conn.execute("SELECT 1")
        return {
            "status": "ok",
            "generation_enabled": settings.llm_enabled,
            "llm_model": settings.llm_model,
            "scope": "local-single-user",
            "process_id": os.getpid(),
        }

    @app.get("/generation/status")
    def generation_status():
        if not settings.llm_enabled:
            return {"enabled": False, "ready": False, "detail": "Generation is disabled."}
        try:
            url = httpx.URL(settings.llm_base_url)
            if url.userinfo or url.query or url.fragment or not url.host:
                raise ValueError("Invalid provider URL.")
            if url.host not in LOCAL_LLM_HOSTS:
                return {
                    "enabled": True,
                    "ready": None,
                    "detail": "Remote provider configured; readiness is not probed.",
                }
            key = settings.llm_api_key.get_secret_value()
            response = httpx.get(
                settings.llm_base_url.rstrip("/") + "/models",
                headers={"Authorization": f"Bearer {key}"} if key else {},
                timeout=2,
                trust_env=False,
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                raise ValueError("Invalid model list.")
            models = payload["data"]
            if any(not isinstance(model, dict) for model in models):
                raise ValueError("Invalid model list entry.")
            ready = any(model.get("id") == settings.llm_model for model in models)
            return {
                "enabled": True,
                "ready": ready,
                "model": settings.llm_model,
                "detail": "Local model is ready." if ready else "Configured model is not loaded.",
            }
        except (httpx.HTTPError, httpx.InvalidURL, ValueError):
            return {
                "enabled": True,
                "ready": False,
                "detail": "Local runtime is unreachable or its model list is unavailable.",
            }

    @app.get("/documents", response_model=list[Document])
    def documents():
        return app.state.store.documents()

    @app.post("/documents", status_code=201)
    def upload(file: Annotated[UploadFile, File()]):
        # Read only one byte beyond the configured limit; never load an unbounded upload.
        try:
            content = file.file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        finally:
            file.file.close()
        with app.state.retriever.lock:
            document, created = app.state.ingestor.ingest(file.filename or "", content)
        return {
            "document": document,
            "created": created,
            "message": "Run index reconciliation to enable dense search for new chunks.",
        }

    @app.delete("/documents/{document_id}")
    def delete(document_id: str):
        try:
            deleted = app.state.retriever.delete(document_id)
        except Exception:
            if app.state.store.document(document_id) is None:
                return {
                    "deleted": True,
                    "warning": "Index cleanup pending; reconcile to remove stale vectors.",
                }
            raise HTTPException(503, "Document deletion failed; retry safely.") from None
        if not deleted:
            raise HTTPException(404, "Document not found.")
        return {"deleted": True}

    @app.get("/index/status")
    def index_status():
        try:
            return app.state.retriever.status()
        except Exception:
            raise HTTPException(503, "Vector index unavailable.") from None

    @app.post("/index/reconcile")
    def reconcile(rebuild: bool = False):
        try:
            return app.state.retriever.reconcile(rebuild)
        except Exception as exc:
            logger.error(json.dumps({"event": "index_failure", "type": type(exc).__name__}))
            raise HTTPException(
                503, "Indexing failed. Canonical documents are safe; retry reconciliation."
            ) from None

    def search(body: SearchRequest):
        try:
            return app.state.retriever.search(body.question, body.method, body.top_k)
        except Exception as exc:
            logger.error(json.dumps({"event": "retrieval_failure", "type": type(exc).__name__}))
            raise HTTPException(
                503, "Retrieval unavailable. Check model download and index status."
            ) from None

    @app.post("/retrieve", response_model=list[Hit])
    def retrieve(body: SearchRequest):
        return search(body)

    @app.post("/ask", response_model=Answer)
    def ask(body: AskRequest):
        if body.mode == "operations":
            from enterprise_ai.agent import OperationsAgent
            from enterprise_ai.sql_tool import SQLTool

            agent = OperationsAgent(
                app.state.retriever,
                app.state.rag,
                SQLTool(settings.data_dir / "operations.sqlite3"),
            )
            return agent.ask(body.question, body.method, body.top_k)
        return app.state.rag.answer(body.question, search(body))

    return app
