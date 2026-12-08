"""Application settings, read from BITESMART_* environment variables or a .env file."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BITESMART_", env_file=".env", extra="ignore")

    # Embedding model. The model id and the file are never fixed in the code. They come from
    # BITESMART_MODEL_NAME and BITESMART_ONNX_FILE (Dockerfile, compose and .env.example set them).
    # onnx runs the model in this process, openai calls any OpenAI-compatible server over HTTP,
    # hash is a deterministic test double.
    embedder_backend: Literal["onnx", "openai", "hash"] = "onnx"
    model_name: str | None = None
    onnx_file: str | None = None
    embeddings_url: str | None = None  # base URL with /v1, like OPENAI_BASE_URL
    embeddings_api_key: str | None = None
    embeddings_timeout_s: float = 300.0
    embedding_dim: int = 384  # only the hash test double needs it, real models report their own
    max_input_tokens: int = 256
    default_prefix: str = "query: "

    # Dynamic batching
    max_batch_size: int = 32
    max_wait_ms: float = 10.0
    max_queue_size: int = 1024

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    api_key: str | None = None
    log_level: str = "INFO"

    # Catalog and index used by /v1/search and /v1/recommend
    catalog_path: str | None = None
    # Saved vectors (merged vectors.npy) for the catalog rows. They skip embedding at start-up.
    vectors_path: str | None = None
    index_backend: str = "faiss_hnsw"
    qdrant_url: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
