"""Real-process application verification; opt-in, local provider only."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pytest

from enterprise_ai.config import Settings
from enterprise_ai.sql_tool import seed_database

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def backend(directory, settings):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    env = os.environ.copy()
    env.update(
        {
            "EA_DATA_DIR": str(directory),
            "EA_LLM_ENABLED": "true",
            "EA_LLM_BASE_URL": settings.llm_base_url,
            "EA_LLM_MODEL": settings.llm_model,
            "EA_LLM_JSON_SCHEMA": str(settings.llm_json_schema).lower(),
            "EA_LLM_TIMEOUT_SECONDS": "120",
            "EA_LLM_RETRIES": "0",
        }
    )
    url = f"http://127.0.0.1:{port}"
    server_pid = None
    with (directory / "api-process.log").open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "enterprise_ai.api:create_app",
                "--factory",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                try:
                    response = httpx.get(url + "/health", timeout=1)
                    if response.status_code == 200:
                        server_pid = response.json()["process_id"]
                        break
                except httpx.RequestError:
                    pass
                if process.poll() is not None:
                    raise AssertionError("Backend exited during startup; inspect api-process.log")
                time.sleep(0.1)
            assert server_pid, "Backend did not become healthy."
            yield url, server_pid
        finally:
            # The Windows venv launcher creates a child interpreter. Stop the exact serving PID.
            # Termination also exercises durability after an abrupt process exit.
            if server_pid and process.poll() is None:
                os.kill(server_pid, signal.SIGTERM)
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=15)


@pytest.mark.live
def test_real_application_restart_and_citations(tmp_path, monkeypatch):
    if os.getenv("EA_RUN_LIVE_LLM") != "1":
        pytest.skip("Requires explicit local live-model opt-in.")
    settings = Settings()
    assert settings.llm_enabled
    assert urlparse(settings.llm_base_url).hostname in {"localhost", "127.0.0.1", "::1"}
    seed_database(tmp_path / "operations.sqlite3", ROOT / "data/sample_database/seed.sql")
    checks = []
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "model": settings.llm_model,
        "provider": "real local llama.cpp",
        "checks": checks,
        "status": "running",
    }

    def check(name, condition, **observed):
        checks.append({"name": name, "passed": bool(condition), "observed": observed})
        assert condition, name

    try:
        with backend(tmp_path, settings) as (url, first_pid), httpx.Client(timeout=180) as client:
            ready = client.get(url + "/generation/status").json()
            check("local_model_ready", ready["ready"], detail=ready["detail"])
            paths = sorted((ROOT / "data/sample_documents").glob("*.md"))
            documents = []
            for path in paths:
                response = client.post(
                    url + "/documents", files={"file": (path.name, path.read_bytes())}
                )
                assert response.status_code == 201
                documents.append(response.json()["document"])
            check("document_upload", len(client.get(url + "/documents").json()) == 6)
            duplicate = client.post(
                url + "/documents", files={"file": (paths[0].name, paths[0].read_bytes())}
            )
            check("duplicate_detection", not duplicate.json()["created"])
            index = client.post(url + "/index/reconcile").json()
            check("index_reconciliation", index["missing"] == index["stale"] == 0, **index)
            for method, question, source in [
                ("dense", "How much time off do employees get?", "people_policy.md"),
                ("bm25", "backup retention", "platform_guide.md"),
            ]:
                hits = client.post(
                    url + "/retrieve", json={"question": question, "method": method}
                ).json()
                check(
                    method + "_retrieval",
                    hits[0]["chunk"]["source"] == source,
                    top_source=hits[0]["chunk"]["source"],
                )
            vacation_question = "How many paid vacation days does a full-time employee receive?"
            for question in (
                vacation_question,
                "What is the yearly vacation allowance for full-time staff?",
                "How much paid time off for vacation does a full-time employee get each year?",
                vacation_question,
                vacation_question,
            ):
                answer = client.post(url + "/ask", json={"question": question}).json()
                assert not answer["abstained"], (question, answer["answer"])
                assert any(
                    c["source"] == "people_policy.md"
                    and "24 days of paid annual leave per calendar year" in c["quote"]
                    for c in answer["citations"]
                ), (question, answer)
            check(
                "real_llm_answer",
                not answer["abstained"] and "24 days" in answer["answer"],
                answer=answer,
            )
            passages = {h["chunk"]["id"]: h["chunk"]["text"] for h in answer["passages"]}
            check(
                "citation_inspection",
                bool(answer["citations"])
                and all(
                    c["chunk_id"] in passages and c["quote"] in passages[c["chunk_id"]]
                    for c in answer["citations"]
                ),
            )
            unknown = client.post(
                url + "/ask", json={"question": "Which cloud region hosts the order service?"}
            ).json()
            check("unsupported_abstention", unknown["abstained"] and not unknown["warnings"])
            parental = client.post(
                url + "/ask", json={"question": "What is the paid parental leave allowance?"}
            ).json()
            assert parental["abstained"] and not parental["citations"] and not parental["warnings"]
            sql = client.post(
                url + "/ask",
                json={"question": "How many open tickets by department?", "mode": "operations"},
            ).json()
            check(
                "sql_analytics",
                sql["route"] == "sql" and sum(row[1] for row in sql["sql"]["rows"]) == 6,
                result=sql,
            )
            combined = client.post(
                url + "/ask",
                json={
                    "question": (
                        "Which stock items are below the reorder level, "
                        "and what is the laptop reorder policy?"
                    ),
                    "mode": "operations",
                    "method": "bm25",
                },
            ).json()
            check(
                "combined_answer",
                combined["route"] == "both"
                and combined["sql"]
                and combined["citations"]
                and "12 units" in combined["answer"],
                result=combined,
            )
            check(
                "invalid_upload_error",
                client.post(url + "/documents", files={"file": ("invalid.exe", b"bad")}).status_code
                == 422,
            )
            from streamlit.testing.v1 import AppTest

            monkeypatch.setenv("EA_API_URL", url)
            page = AppTest.from_file(ROOT / "frontend/app.py", default_timeout=180).run()
            page.chat_input[0].set_value(vacation_question).run()
            assistant = next(
                message for message in page.chat_message if message.name == "assistant"
            )
            rendered = assistant.get("html")
            check(
                "streamlit_real_chat",
                not page.exception and bool(rendered) and "24 days" in rendered[0].proto.body,
            )
            check(
                "streamlit_expandable_citations",
                any("people_policy.md" in item.label for item in page.expander),
            )
            check(
                "streamlit_model_status",
                any("Local LLM ready" in item.value for item in page.success),
            )
            deleted = next(d for d in documents if d["name"] == "support_handbook.md")
            check(
                "document_deletion",
                client.delete(url + "/documents/" + deleted["id"]).status_code == 200,
            )
            after = client.get(url + "/index/status").json()
            check(
                "vector_deletion",
                after["canonical_chunks"] == after["indexed_chunks"] < index["indexed_chunks"],
                **after,
            )
        with backend(tmp_path, settings) as (url, second_pid), httpx.Client(timeout=180) as client:
            remaining = client.get(url + "/documents").json()
            after = client.get(url + "/index/status").json()
            check(
                "persistence_after_process_restart",
                first_pid != second_pid
                and len(remaining) == 5
                and all(d["id"] != deleted["id"] for d in remaining)
                and after["missing"] == after["stale"] == 0,
            )
            hits = client.post(
                url + "/retrieve", json={"question": "How much annual leave?"}
            ).json()
            check("persistent_semantic_retrieval", hits[0]["chunk"]["source"] == "people_policy.md")
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error_type"] = type(exc).__name__
        raise
    finally:
        if report_path := os.getenv("EA_LIVE_APPLICATION_REPORT"):
            with Path(report_path).open("x", encoding="utf-8") as output:
                json.dump(report, output, indent=2)
