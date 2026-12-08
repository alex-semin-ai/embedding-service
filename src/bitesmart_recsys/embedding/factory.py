from __future__ import annotations

from bitesmart_recsys.settings import Settings

from .base import Embedder
from .hash_embedder import HashEmbedder


class EmbedderConfigError(ValueError):
    """A required setting for the chosen embedder backend is missing."""


def _need(value: str | None, setting: str, backend: str) -> str:
    if not value:
        raise EmbedderConfigError(
            f"The {backend} embedder needs BITESMART_{setting.upper()}. "
            "Set it as an environment variable or in a .env file (see .env.example)."
        )
    return value


def create_embedder(settings: Settings) -> Embedder:
    """Build the embedder chosen by BITESMART_EMBEDDER_BACKEND (onnx, openai or hash).

    The model id and the server address are never fixed here, they come from the settings.
    """
    backend = settings.embedder_backend
    if backend == "hash":
        return HashEmbedder(
            dim=settings.embedding_dim, model_name=settings.model_name or "hash-embedder"
        )
    if backend == "openai":
        from .openai_embedder import OpenAIEmbedder

        return OpenAIEmbedder(
            base_url=_need(settings.embeddings_url, "embeddings_url", "openai"),
            model=_need(settings.model_name, "model_name", "openai"),
            api_key=settings.embeddings_api_key,
            timeout_s=settings.embeddings_timeout_s,
        )
    from .onnx_embedder import OnnxEmbedder

    return OnnxEmbedder(
        model_name=_need(settings.model_name, "model_name", "onnx"),
        onnx_file=_need(settings.onnx_file, "onnx_file", "onnx"),
        max_tokens=settings.max_input_tokens,
    )
