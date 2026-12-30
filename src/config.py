"""Centralized configuration managed via Pydantic BaseSettings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import quote_plus

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM / VLM providers
    gemini_api_key: str = ""
    gemini_model: str = ""  # Optional shorthand override for both primary and fast tiers
    gemini_primary_model: str = "gemini-3.1-flash-lite"
    gemini_fast_model: str = "gemini-3.1-flash-lite"
    # Stay safely under free-tier limits (15 RPM / 500 RPD)
    gemini_rpm_limit: int = Field(default=12, ge=1, le=1000)
    llm_provider: Literal["gemini", "ollama", "hybrid_router"] = "gemini"

    def effective_gemini_model(self, tier: Literal["primary", "fast"] = "primary") -> str:
        if self.gemini_model:
            return self.gemini_model
        return self.gemini_primary_model if tier == "primary" else self.gemini_fast_model

    # Local Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b-instruct"

    # PostgreSQL
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "doc_sql_agent"
    postgres_user: str = "postgres"
    postgres_password: str = "postgres_dev_password"
    postgres_readonly_user: str = "doc_sql_reader"
    postgres_readonly_password: str = "readonly_dev_password"

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "earnings_chunks"
    qdrant_api_key: str = ""

    # Retrieval / Chunking
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chunk_size_tokens: int = Field(default=512, ge=64, le=2048)
    chunk_overlap_tokens: int = Field(default=64, ge=0, le=512)
    rrf_k: int = Field(default=60, ge=1)
    top_k_dense: int = Field(default=20, ge=1)
    top_k_sparse: int = Field(default=20, ge=1)
    top_k_rerank: int = Field(default=15, ge=1)
    top_k_final: int = Field(default=5, ge=1)

    # Observability (Langfuse)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    # Paths & runtime
    raw_pdf_dir: Path = Path("data/raw_pdfs")
    processed_dir: Path = Path("data/processed")
    sql_max_retries: int = Field(default=3, ge=1, le=5)
    sql_statement_timeout_ms: int = Field(default=5000, ge=500, le=30000)
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    @property
    def postgres_dsn(self) -> str:
        """SQLAlchemy psycopg3 DSN with admin write privileges (ETL/schema setup)."""
        pwd = quote_plus(self.postgres_password)
        return (
            f"postgresql+psycopg://{self.postgres_user}:{pwd}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def postgres_psycopg_dsn(self) -> str:
        """Raw psycopg3 libpq URI for LangGraph AsyncPostgresSaver."""
        pwd = quote_plus(self.postgres_password)
        return (
            f"postgresql://{self.postgres_user}:{pwd}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def postgres_readonly_dsn(self) -> str:
        """SQLAlchemy psycopg3 DSN using the SELECT-only role for Text-to-SQL."""
        pwd = quote_plus(self.postgres_readonly_password)
        return (
            f"postgresql+psycopg://{self.postgres_readonly_user}:{pwd}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def bm25_index_path(self) -> Path:
        return self.processed_dir / "bm25_index.pkl"

    @property
    def pages_dir(self) -> Path:
        return self.processed_dir / "pages"

    @property
    def extractions_dir(self) -> Path:
        return self.processed_dir / "extractions"

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
