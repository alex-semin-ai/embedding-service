"""Integration tests that call the real compact model. Deselected by default.

Run them with:  uv run pytest -m slow --no-cov
They download the int8 multilingual-e5-small model (about 120 MB) once. When the download is not
possible (no network) they are skipped, they never fail because of it.
"""

from __future__ import annotations

import concurrent.futures as cf
from collections.abc import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient

from bitesmart_recsys.api import create_app
from bitesmart_recsys.settings import Settings

pytestmark = pytest.mark.slow

MODEL = "intfloat/multilingual-e5-small"
INT8_FILE = "onnx/model_qint8_avx512_vnni.onnx"


@pytest.fixture(scope="module")
def real_client() -> Iterator[TestClient]:
    from huggingface_hub import hf_hub_download

    try:
        for name in (INT8_FILE, "onnx/tokenizer.json"):
            hf_hub_download(MODEL, name)
    except Exception as exc:  # no network or the hub is unreachable
        pytest.skip(f"the real model cannot be downloaded here ({type(exc).__name__})")
    settings = Settings(
        _env_file=None,  # a local .env must not change this test
        index_backend="numpy_exact",
        embedder_backend="onnx",
        model_name=MODEL,
        onnx_file=INT8_FILE,
        catalog_path=None,
        api_key=None,
    )
    with TestClient(create_app(settings)) as client:
        yield client


def embed(client: TestClient, texts: list[str]) -> np.ndarray:
    response = client.post("/v1/embeddings", json={"model": MODEL, "input": texts})
    assert response.status_code == 200
    return np.array([row["embedding"] for row in response.json()["data"]], dtype=np.float32)


def test_real_model_returns_unit_vectors_of_the_right_size(real_client: TestClient) -> None:
    vectors = embed(real_client, ["greek yogurt", "oat drink"])
    assert vectors.shape == (2, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)


def test_real_model_puts_similar_products_closer(real_client: TestClient) -> None:
    a, b, c = embed(real_client, ["yogurt", "yoghurt", "chocolate bar"])
    assert float(a @ b) > float(a @ c)


def test_real_model_is_multilingual(real_client: TestClient) -> None:
    ru, en, other = embed(
        real_client, ["шоколадный батончик", "chocolate bar", "motor oil for cars"]
    )
    assert float(ru @ en) > float(ru @ other)


def test_real_model_batches_concurrent_requests(real_client: TestClient) -> None:
    texts = [f"product number {i}" for i in range(12)]
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda t: embed(real_client, [t])[0], texts))
    assert len(results) == 12
    batches = real_client.get("/metrics").json()["batcher"]
    assert batches["items"] >= 12
