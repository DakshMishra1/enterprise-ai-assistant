FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    EA_DATA_DIR=/app/runtime \
    EA_MODEL_CACHE_DIR=/app/model-cache \
    ANONYMIZED_TELEMETRY=False

WORKDIR /app
RUN pip install --no-cache-dir uv==0.10.6
COPY pyproject.toml uv.lock ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-cache
COPY frontend ./frontend
COPY .streamlit ./.streamlit
COPY data ./data
RUN useradd --create-home appuser \
    && install -d -o appuser -g appuser /app/runtime /app/model-cache
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["uvicorn", "enterprise_ai.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
