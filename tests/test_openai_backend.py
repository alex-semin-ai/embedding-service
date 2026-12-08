"""The openai backend, required model settings and the saved-vector probe."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from bitesmart_recsys.api import create_app
from bitesmart_recsys.cli import app as cli_app
from bitesmart_recsys.embedding import (
    EmbedderConfigError,
    HashEmbedder,
    create_embedder,
)
from bitesmart_recsys.embedding.openai_embedder import OpenAIEmbedder
from bitesmart_recsys.embedding.probe import (
    PROBE_TEXT,
    check_probe,
    mean_cosine,
    probe_path,
    write_probe,
)
from bitesmart_recsys.recsys import Catalog, Product, load_saved_catalog
from bitesmart_recsys.settings import Settings

MODEL = "hash-embedder"
runner = CliRunner()


def fake_server(calls: list[dict[str, object]], dim: int = 8) -> httpx.Client:
    """An OpenAI-compatible /v1/embeddings server that returns the items in reverse order."""
    hash_model = HashEmbedder(dim=dim)

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append({"auth": request.headers.get("authorization"), "body": body})
        vectors = hash_model.embed(body["input"])
        data = [
            {"object": "embedding", "index": i, "embedding": v.tolist()}
            for i, v in enumerate(vectors)
        ]
        return httpx.Response(200, json={"data": data[::-1], "model": body["model"]})

    return httpx.Client(transport=httpx.MockTransport(handle))


# ---- OpenAIEmbedder itself
def test_embedder_finds_the_dimension_and_restores_the_order() -> None:
    calls: list[dict[str, object]] = []
    embedder = OpenAIEmbedder("http://x/v1/", "some-model", client=fake_server(calls))
    assert embedder.dim == 8
    assert embedder.model_name == "some-model"
    texts = ["greek yogurt", "oat drink", "chocolate"]
    expected = HashEmbedder(dim=8).embed(texts)
    assert np.allclose(embedder.embed(texts), expected, atol=1e-6)
    assert calls[-1]["body"] == {  # type: ignore[comparison-overlap]
        "model": "some-model",
        "input": texts,
        "encoding_format": "float",
    }


def test_embedder_splits_large_inputs_into_batches() -> None:
    calls: list[dict[str, object]] = []
    embedder = OpenAIEmbedder("http://x/v1", "m", batch_size=4, client=fake_server(calls))
    calls.clear()
    out = embedder.embed([f"text {i}" for i in range(10)])
    assert out.shape == (10, 8)
    assert [len(c["body"]["input"]) for c in calls] == [4, 4, 2]  # type: ignore[index]


def test_embedder_sends_the_api_key_and_handles_empty_input() -> None:
    calls: list[dict[str, object]] = []
    embedder = OpenAIEmbedder("http://x/v1", "m", api_key="secret", client=fake_server(calls))
    assert calls[0]["auth"] == "Bearer secret"
    assert embedder.embed([]).shape == (0, 8)


def test_embedder_reports_http_errors_and_wrong_counts() -> None:
    def broken(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    with pytest.raises(httpx.HTTPStatusError):
        OpenAIEmbedder(
            "http://x/v1", "m", client=httpx.Client(transport=httpx.MockTransport(broken))
        )

    def short(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": []})

    with pytest.raises(RuntimeError, match="0 vectors for 1 texts"):
        OpenAIEmbedder(
            "http://x/v1", "m", client=httpx.Client(transport=httpx.MockTransport(short))
        )


def test_count_tokens_is_an_estimate() -> None:
    embedder = OpenAIEmbedder("http://x/v1", "m", client=fake_server([]))
    assert embedder.count_tokens(["abcdefgh", ""]) == 3  # 2 for the text, at least 1 for each


# ---- settings and factory
def test_factory_needs_model_settings_instead_of_hidden_defaults() -> None:
    for backend, missing in (("onnx", "MODEL_NAME"), ("openai", "EMBEDDINGS_URL")):
        settings = Settings(_env_file=None, embedder_backend=backend)  # type: ignore[arg-type]
        with pytest.raises(EmbedderConfigError, match=missing):
            create_embedder(settings)
    no_file = Settings(_env_file=None, embedder_backend="onnx", model_name="m")
    with pytest.raises(EmbedderConfigError, match="ONNX_FILE"):
        create_embedder(no_file)


def test_factory_builds_the_openai_embedder_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    created: dict[str, object] = {}

    class Recorder:
        def __init__(self, **kwargs: object) -> None:
            created.update(kwargs)

    monkeypatch.setattr("bitesmart_recsys.embedding.openai_embedder.OpenAIEmbedder", Recorder)
    settings = Settings(
        _env_file=None,
        embedder_backend="openai",
        embeddings_url="http://vllm:8000/v1",
        embeddings_api_key="k",
        model_name="some/model",
    )
    create_embedder(settings)
    assert created == {
        "base_url": "http://vllm:8000/v1",
        "model": "some/model",
        "api_key": "k",
        "timeout_s": 300.0,
    }


def test_settings_come_from_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BITESMART_EMBEDDER_BACKEND", "openai")
    monkeypatch.setenv("BITESMART_EMBEDDINGS_URL", "http://somewhere/v1")
    monkeypatch.setenv("BITESMART_MODEL_NAME", "another-model")
    settings = Settings(_env_file=None)
    assert (settings.embedder_backend, settings.embeddings_url, settings.model_name) == (
        "openai",
        "http://somewhere/v1",
        "another-model",
    )


def test_cli_explains_a_missing_model_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # so that no .env file is found
    for name in ("BITESMART_MODEL_NAME", "BITESMART_ONNX_FILE", "BITESMART_EMBEDDER_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    result = runner.invoke(cli_app, ["embed", "yogurt"])
    assert result.exit_code == 2
    assert "BITESMART_MODEL_NAME" in result.output
    assert "Traceback" not in result.output


# ---- the application works the same through a remote model server
def test_search_gives_the_same_answer_through_an_openai_compatible_server(
    settings: Settings, embedder: HashEmbedder
) -> None:
    model_server = create_app(
        Settings(_env_file=None, embedder_backend="hash", embedding_dim=64, model_name=MODEL),
        embedder,
    )
    with TestClient(model_server) as remote:
        over_http = OpenAIEmbedder("http://testserver/v1", MODEL, client=remote)
        assert over_http.dim == 64
        with (
            TestClient(create_app(settings, embedder)) as local_app,
            TestClient(create_app(settings, over_http)) as remote_app,
        ):
            query = {"query": "greek yogurt", "k": 5}
            local = local_app.post("/v1/search", json=query).json()
            via_http = remote_app.post("/v1/search", json=query).json()
    assert via_http["hits"]
    assert [h["id"] for h in via_http["hits"]] == [h["id"] for h in local["hits"]]


# ---- probe for saved vectors
class OtherModel(HashEmbedder):
    """A different model of the same size. Its vectors point in other directions."""

    def embed(self, texts: list[str]):  # type: ignore[no-untyped-def]
        flipped = np.roll(super().embed(texts), 7, axis=1)
        return flipped / np.linalg.norm(flipped, axis=1, keepdims=True)


def test_probe_accepts_the_same_model_and_rejects_another(tmp_path: Path) -> None:
    vectors = tmp_path / "vectors.npy"
    model = HashEmbedder(dim=64)
    assert check_probe(vectors, model) is None  # no probe yet, only a warning
    assert write_probe(vectors, model) == probe_path(vectors)
    assert check_probe(vectors, model) == pytest.approx(1.0, abs=1e-4)
    with pytest.raises(ValueError, match="does not match the configured model"):
        check_probe(vectors, OtherModel(dim=64))
    with pytest.raises(ValueError, match="dimensional model"):
        check_probe(vectors, HashEmbedder(dim=32))
    with pytest.raises(FileExistsError):
        write_probe(vectors, model)
    assert json.loads(probe_path(vectors).read_text(encoding="utf-8"))["text"] == PROBE_TEXT


def test_load_saved_catalog_stops_when_the_model_changed(
    tmp_path: Path, products: list[Product], embedder: HashEmbedder
) -> None:
    subset = products[:30]
    vectors = embedder.embed([p.to_passage_text() for p in subset])
    path = tmp_path / "vectors.npy"
    np.save(path, vectors)
    write_probe(path, embedder)
    assert len(load_saved_catalog(subset, path, embedder.dim, embedder)) == 30
    with pytest.raises(ValueError, match="does not match the configured model"):
        load_saved_catalog(subset, path, embedder.dim, OtherModel(dim=64))
    # without a probe nothing is checked and nothing breaks
    probe_path(path).unlink()
    assert len(load_saved_catalog(subset, path, embedder.dim, OtherModel(dim=64))) == 30


def test_server_refuses_to_start_with_vectors_of_another_model(
    tmp_path: Path, settings: Settings, catalog: Catalog, embedder: HashEmbedder
) -> None:
    path = tmp_path / "vectors.npy"
    np.save(path, catalog.vectors)
    write_probe(path, OtherModel(dim=64))
    bad = settings.model_copy(update={"vectors_path": str(path)})
    with (
        pytest.raises(ValueError, match="does not match the configured model"),
        TestClient(create_app(bad, embedder)),
    ):
        pass


def test_mean_cosine() -> None:
    a = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    assert mean_cosine(a, a) == pytest.approx(1.0)
    assert mean_cosine(a, a[::-1]) == pytest.approx(0.0)


# ---- stamping vectors that were made earlier, without embedding them again
def test_stamp_vectors_adds_a_probe_only_for_matching_vectors(tmp_path: Path) -> None:
    from bitesmart_recsys.recsys import generate_products, write_products

    subset = tmp_path / "subset.jsonl"
    write_products(generate_products(40, seed=3), subset)
    shards = tmp_path / "emb"
    args = ["--subset", str(subset), "--embedder", "hash"]
    done = runner.invoke(
        cli_app,
        ["embed-subset", *args, "--variant", "E2", "--out-dir", str(shards), "--shard-size", "20"],
    )
    assert done.exit_code == 0, done.output
    vectors = shards / "vectors.npy"
    assert probe_path(vectors).exists()  # embed-subset writes the probe itself

    probe_path(vectors).unlink()  # act like vectors made before the probe existed
    stamped = runner.invoke(cli_app, ["stamp-vectors", "--vectors", str(vectors), *args])
    assert stamped.exit_code == 0, stamped.output
    assert "mean cosine" in stamped.output
    assert probe_path(vectors).exists()

    again = runner.invoke(cli_app, ["stamp-vectors", "--vectors", str(vectors), *args])
    assert again.exit_code == 1  # never replaces a probe
    assert "refusing to overwrite" in again.output

    probe_path(vectors).unlink()
    wrong_rows = np.load(vectors)[::-1].copy()  # same model, but the rows belong to others
    np.save(tmp_path / "other.npy", wrong_rows)
    (tmp_path / "meta.json").write_text(json.dumps({"variant": "E2"}), encoding="utf-8")
    refused = runner.invoke(
        cli_app, ["stamp-vectors", "--vectors", str(tmp_path / "other.npy"), *args]
    )
    assert refused.exit_code == 1
    assert "were not made by this model" in refused.output
    assert not probe_path(tmp_path / "other.npy").exists()
