"""Typed application configuration using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    qdrant_api_key: SecretStr | None = None
    qdrant_collection_name: str = 'insightrag_chunks'
    qdrant_host: str | None = None
    qdrant_local_path: str | None = None
    qdrant_port: str | None = None
    qdrant_use_local: str | None = None
    """Centralized, validated configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application & Domain ---
    app_name: str = Field(default="InsightRAG")
    app_env: Literal["development", "staging", "production"] = Field(default="development")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")
    domain_name: str = Field(default="HR Policies & Employee Handbook")
    domain_assistant_role: str = Field(
        default=(
            "an HR Policy Assistant that answers employee questions strictly from "
            "approved HR policies, handbooks, and benefits documentation"
        )
    )
    refusal_message: str = Field(
        default=(
            "I cannot answer this based on the available HR policy documents. "
            "Please consult Human Resources directly or upload the relevant policy document."
        )
    )

    # --- OpenAI-Compatible LLM API ---
    llm_base_url: str = Field(default="https://api.openai.com/v1")
    llm_api_key: SecretStr = Field(default=SecretStr("sk-placeholder"))
    llm_model: str = Field(default="gpt-4o-mini")
    llm_rewrite_model: str = Field(default="gpt-4o-mini")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=64, le=16384)
    llm_timeout_seconds: float = Field(default=60.0, gt=1.0, le=300.0)

    # --- Embeddings & Cross-Encoder Reranker ---
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    embedding_dimension: int = Field(default=384, ge=64, le=4096)
    embedding_device: str = Field(default="cpu")
    reranker_model: str = Field(default="BAAI/bge-reranker-base")
    reranker_device: str = Field(default="cpu")

    # --- Vector Database (PostgreSQL + pgvector) ---
    vector_backend: Literal["postgres", "qdrant_local"] = Field(default="postgres")
    database_url: SecretStr = Field(
        default=SecretStr("postgresql://postgres:postgres@localhost:5432/insightrag")
    )
    pgvector_table_name: str = Field(default="insightrag_hr_chunks")

    # --- Local Storage Paths ---
    data_dir: Path = Field(default=Path("./data"))
    upload_dir: Path = Field(default=Path("./data/uploads"))
    bm25_index_path: Path = Field(default=Path("./data/bm25_index.pkl"))

    # --- Ingestion & Structure-Aware Chunking ---
    chunk_size: int = Field(default=750, ge=150, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    max_upload_size_mb: int = Field(default=25, ge=1, le=200)

    # --- Hybrid Retrieval, RRF & Evidence Gating ---
    dense_top_k: int = Field(default=15, ge=1, le=100)
    bm25_top_k: int = Field(default=15, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1, le=200)
    rerank_candidates_k: int = Field(default=12, ge=1, le=50)
    final_top_k: int = Field(default=5, ge=1, le=20)
    min_rerank_score: float = Field(default=0.25, ge=0.0, le=1.0)
    min_dense_score: float = Field(default=0.45, ge=0.0, le=1.0)

    # --- Conversation Memory ---
    max_history_turns: int = Field(default=6, ge=0, le=30)
    enable_query_rewrite: bool = Field(default=True)

    # --- CORS ---
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap_smaller_than_chunk(cls, overlap: int, info: object) -> int:
        chunk_size = getattr(info, "data", {}).get("chunk_size", 750)
        if overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size")
        return overlap

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Create required local storage directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.bm25_index_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings