from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EA_", env_file=".env", extra="ignore")

    data_dir: Path = Path("runtime")
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    model_cache_dir: Path = Path(".cache/huggingface/hub")
    batch_size: int = Field(32, ge=1, le=256)
    top_k: int = Field(5, ge=1, le=20)
    max_upload_mb: int = Field(10, ge=1, le=100)
    chunk_words: int = Field(150, ge=30, le=500)
    chunk_overlap: int = Field(25, ge=0, le=100)
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_model: str = "qwen2.5:3b"
    llm_api_key: SecretStr = SecretStr("")
    llm_enabled: bool = False
    llm_json_schema: bool = False
    llm_timeout_seconds: float = Field(60, gt=0, le=300)
    llm_retries: int = Field(1, ge=0, le=3)
    context_tokens: int = Field(3000, ge=256, le=16000)
    output_tokens: int = Field(700, ge=64, le=4000)

    @model_validator(mode="after")
    def validate_chunking(self):
        if self.chunk_overlap >= self.chunk_words:
            raise ValueError("Chunk overlap must be smaller than chunk size.")
        return self

    @property
    def db_path(self) -> Path:
        return self.data_dir / "documents.sqlite3"
