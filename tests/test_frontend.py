import os
import socket
import threading
import time
from pathlib import Path

import httpx
import uvicorn
from streamlit.testing.v1 import AppTest

from enterprise_ai.api import create_app
from enterprise_ai.config import Settings


def test_streamlit_against_real_http_backend(tmp_path, monkeypatch):
    # Uses a real localhost API, not a second frontend implementation or HTTP mock.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    app = create_app(Settings(data_dir=tmp_path, _env_file=None))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    monkeypatch.setenv("EA_API_URL", url)
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        assert server.started
        response = httpx.post(
            url + "/documents",
            files={"file": ("backup.md", b"# Backups\nDatabase backups are retained thirty days.")},
        )
        assert response.status_code == 201
        page = AppTest.from_file(
            Path(__file__).resolve().parents[1] / "frontend" / "app.py",
            default_timeout=30,
        ).run()
        assert not page.exception
        assert "Backend connected" in [item.value for item in page.success]
        page.selectbox[1].select("bm25").run()
        page.text_input[0].set_value("backups")
        next(b for b in page.button if b.label == "Retrieve passages").click().run()
        assert not page.exception
        assert any(
            "Database backups" in item.proto.body and "<h" not in item.proto.body
            for item in page.get("html")
        )
        assert any(item.label == "backup.md" for item in page.expander)
        page.chat_input[0].set_value("backups").run()
        assert not page.exception
        assert any("could not be generated" in item.value for item in page.info)
        assert os.environ["EA_API_URL"] == url
    finally:
        server.should_exit = True
        thread.join(timeout=10)
