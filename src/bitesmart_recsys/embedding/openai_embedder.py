"""Embedder that calls any OpenAI-compatible /v1/embeddings server over HTTP.

This is how the application reaches a model it does not run itself. The server can be another
copy of this project, vLLM on Kaggle or Colab, llama.cpp, or a cloud provider. Only environment
variables change when the server changes.
"""

from __future__ import annotations

import logging

import httpx
import numpy as np

from .base import Matrix, l2_normalize

logger = logging.getLogger(__name__)

PROBE_TEXT_FOR_DIM = "query: dimension check"


class OpenAIEmbedder:
    """Embeds texts with POST {base_url}/embeddings. Safe to call from worker threads."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_s: float = 300.0,
        batch_size: int = 16,
        client: httpx.Client | None = None,
    ) -> None:
        self.model_name = model
        self.batch_size = batch_size
        self._url = base_url.rstrip("/") + "/embeddings"
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(timeout=timeout_s, headers=headers)
        self._headers = headers
        # the dimension comes from the server, so it never has to be configured twice
        self.dim = int(self._request([PROBE_TEXT_FOR_DIM]).shape[1])
        logger.info(
            "openai embedder ready", extra={"url": self._url, "model": model, "dim": self.dim}
        )

    def _request(self, texts: list[str]) -> Matrix:
        response = self._client.post(
            self._url,
            headers=self._headers,
            json={"model": self.model_name, "input": texts, "encoding_format": "float"},
        )
        response.raise_for_status()
        data = response.json()["data"]
        if len(data) != len(texts):
            raise RuntimeError(f"the server returned {len(data)} vectors for {len(texts)} texts")
        rows = sorted(data, key=lambda item: item["index"])
        return l2_normalize(np.array([r["embedding"] for r in rows], dtype=np.float32))

    def embed(self, texts: list[str]) -> Matrix:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        chunks = [
            self._request(texts[i : i + self.batch_size])
            for i in range(0, len(texts), self.batch_size)
        ]
        return np.concatenate(chunks)

    def count_tokens(self, texts: list[str]) -> int:
        """Estimate, about 4 characters per token. Providers do not share their tokenizer."""
        return sum(max(1, -(-len(t) // 4)) for t in texts)
