from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI

from bitesmart_recsys.api import create_app
from bitesmart_recsys.embedding import HashEmbedder
from bitesmart_recsys.settings import Settings

MODEL = "hash-embedder"


def post_embed(client: TestClient, **body: object):  # type: ignore[no-untyped-def]
    return client.post("/v1/embeddings", json={"model": MODEL, **body})


def test_embeddings_single_and_batch(client: TestClient) -> None:
    one = post_embed(client, input="greek yogurt").json()
    assert one["object"] == "list"
    assert one["data"][0]["index"] == 0
    assert len(one["data"][0]["embedding"]) == 64
    assert one["usage"]["prompt_tokens"] == one["usage"]["total_tokens"] > 0

    many = post_embed(client, input=["a", "b", "c"]).json()
    assert [d["index"] for d in many["data"]] == [0, 1, 2]


def test_default_prefix_matches_explicit_query_prefix(client: TestClient) -> None:
    plain = post_embed(client, input="yogurt").json()["data"][0]["embedding"]
    explicit = post_embed(client, input="query: yogurt").json()["data"][0]["embedding"]
    assert plain == explicit


def test_base64_encoding_roundtrip(client: TestClient) -> None:
    floats = post_embed(client, input="yogurt").json()["data"][0]["embedding"]
    b64 = post_embed(client, input="yogurt", encoding_format="base64").json()["data"][0][
        "embedding"
    ]
    decoded = np.frombuffer(base64.b64decode(b64), dtype="<f4")
    assert np.allclose(decoded, floats, atol=1e-6)


@pytest.mark.parametrize(
    ("body", "status", "param"),
    [
        ({"model": "other", "input": "x"}, 404, "model"),
        ({"model": MODEL, "input": ""}, 400, "input"),
        ({"model": MODEL, "input": []}, 400, "input"),
        ({"model": MODEL, "input": ["ok", "  "]}, 400, "input"),
        ({"model": MODEL, "input": "x", "dimensions": 8}, 400, "dimensions"),
        ({"model": MODEL, "input": [1, 2, 3]}, 400, None),  # token ids are not supported
        ({"input": "x"}, 400, None),
    ],
)
def test_embeddings_errors_use_openai_format(
    client: TestClient, body: dict[str, object], status: int, param: str | None
) -> None:
    response = client.post("/v1/embeddings", json=body)
    assert response.status_code == status
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["message"]
    if param:
        assert error["param"] == param


def test_models_health_and_metrics(client: TestClient) -> None:
    assert client.get("/v1/models").json()["data"][0]["id"] == MODEL
    health = client.get("/healthz").json()
    assert health["status"] == "ok"
    assert health["catalog_size"] == 400
    assert health["index"] == "faiss_flat"
    post_embed(client, input="x")
    metrics = client.get("/metrics").json()
    assert metrics["batcher"]["items"] >= 1
    assert metrics["requests"] >= 3


def test_api_key_is_enforced(settings: Settings, embedder: HashEmbedder) -> None:
    secured = settings.model_copy(update={"api_key": "secret"})
    with TestClient(create_app(secured, embedder)) as c:
        denied = c.post("/v1/embeddings", json={"model": MODEL, "input": "x"})
        assert denied.status_code == 401
        assert denied.json()["error"]["type"] == "authentication_error"
        ok = c.post(
            "/v1/embeddings",
            json={"model": MODEL, "input": "x"},
            headers={"Authorization": "Bearer secret"},
        )
        assert ok.status_code == 200
        assert c.get("/healthz").status_code == 200  # health stays open for orchestrators


def test_official_openai_client_works_against_the_server(client: TestClient) -> None:
    """The point of OpenAI compatibility, the stock SDK talks to us unchanged."""
    sdk = OpenAI(api_key="unused", base_url="http://testserver/v1", http_client=client)
    result = sdk.embeddings.create(model=MODEL, input=["one", "two"])
    assert len(result.data) == 2
    assert len(result.data[0].embedding) == 64
    assert result.usage.prompt_tokens > 0
    # Without encoding_format the SDK asks for base64 and decodes it, so the call above
    # already covers the base64 path. An explicit value is passed through untouched.
    raw = sdk.embeddings.create(model=MODEL, input="one", encoding_format="base64")
    decoded = np.frombuffer(base64.b64decode(str(raw.data[0].embedding)), dtype="<f4")
    assert np.allclose(decoded, result.data[0].embedding, atol=1e-6)


def test_search_respects_constraints(client: TestClient) -> None:
    body = {
        "query": "yogurt",
        "k": 8,
        "constraints": {"forbidden_allergens": ["en:milk"], "dietary": {"vegan": True}},
    }
    hits = client.post("/v1/search", json=body).json()["hits"]
    assert hits
    products = {h["id"] for h in hits}
    payloads = {p["id"]: p for p in client.app.state.s.recommender.catalog.payloads}  # type: ignore[attr-defined]
    for pid in products:
        assert "en:milk" not in payloads[pid]["allergens_hierarchy"]


def test_recommend_endpoint_and_errors(client: TestClient) -> None:
    recommender = client.app.state.s.recommender  # type: ignore[attr-defined]
    source = recommender.catalog.products[0].id
    ok = client.post("/v1/recommend", json={"source_id": source, "top_n": 3})
    assert ok.status_code == 200
    data = ok.json()
    assert data["source_id"] == source
    assert len(data["items"]) <= 3
    assert source not in {i["id"] for i in data["items"]}

    missing = client.post("/v1/recommend", json={"source_id": "nope"})
    assert missing.status_code == 404
    assert missing.json()["error"]["param"] == "source_id"


def test_get_search_matches_post_search_and_applies_filters(client: TestClient) -> None:
    got = client.get(
        "/search", params={"q": "yogurt", "k": 8, "vegan": True, "exclude_allergen": ["en:milk"]}
    )
    assert got.status_code == 200
    hits = got.json()["hits"]
    assert hits
    payloads = {p["id"]: p for p in client.app.state.s.recommender.catalog.payloads}  # type: ignore[attr-defined]
    assert all("en:milk" not in payloads[h["id"]]["allergens_hierarchy"] for h in hits)
    assert client.get("/search", params={"q": ""}).status_code == 400
    assert client.get("/search", params={"q": "x", "k": 0}).status_code == 400


def test_similar_route_and_unknown_id(client: TestClient) -> None:
    source = client.app.state.s.recommender.catalog.products[0].id  # type: ignore[attr-defined]
    ok = client.get(f"/similar/{source}", params={"k": 3})
    assert ok.status_code == 200
    assert source not in {i["id"] for i in ok.json()["items"]}
    missing = client.get("/similar/nope")
    assert missing.status_code == 404
    assert missing.json()["error"]["param"] == "product_id"


def test_index_add_makes_new_product_findable_and_rejects_duplicates(client: TestClient) -> None:
    before = client.get("/healthz").json()["catalog_size"]
    product = {"id": "new-1", "product_name": "Quantum Oat Bar", "brand": "Zed"}
    added = client.post("/index/add", json={"products": [product]})
    assert added.status_code == 200
    assert added.json()["added"] == 1
    assert added.json()["catalog_size"] == before + 1
    assert client.get("/healthz").json()["catalog_size"] == before + 1
    assert "new-1" in {
        h["id"] for h in client.get("/search", params={"q": "Quantum Oat Bar"}).json()["hits"]
    }
    assert client.get("/similar/new-1").status_code == 200
    again = client.post("/index/add", json={"products": [product]})
    assert again.status_code == 409
    assert client.post("/index/add", json={"products": []}).status_code == 400
    twin = [{"id": "t", "product_name": "a"}, {"id": "t", "product_name": "b"}]
    assert client.post("/index/add", json={"products": twin}).status_code == 409


def test_products_lookup_and_web_page(client: TestClient) -> None:
    everything = client.get("/products", params={"limit": 5}).json()
    assert everything["total"] > 5
    assert len(everything["items"]) == 5
    first = everything["items"][0]
    assert {"id", "product_name", "categories", "allergens", "nutriments"} <= set(first)
    word = first["product_name"].split()[0].upper()  # matching ignores case
    found = client.get("/products", params={"q": word, "limit": 100}).json()
    assert first["id"] in {i["id"] for i in found["items"]}
    assert client.get("/products", params={"q": "zzzz-no-such-product"}).json()["items"] == []
    shifted = client.get("/products", params={"limit": 2, "offset": 2}).json()["items"]
    assert shifted[0]["id"] == client.get("/products", params={"limit": 3}).json()["items"][2]["id"]
    for path in ("/", "/ui"):
        page = client.get(path)
        assert page.status_code == 200
        assert "smarter food swaps" in page.text


def test_products_without_catalog_returns_503(settings: Settings, embedder: HashEmbedder) -> None:
    bare = settings.model_copy(update={"catalog_path": None})
    with TestClient(create_app(bare, embedder)) as c:
        assert c.get("/products").status_code == 503


def test_search_without_catalog_returns_503(settings: Settings, embedder: HashEmbedder) -> None:
    bare = settings.model_copy(update={"catalog_path": None})
    with TestClient(create_app(bare, embedder)) as c:
        response = c.post("/v1/search", json={"query": "x"})
        assert response.status_code == 503
        assert c.get("/healthz").json()["index"] is None


def test_saved_vectors_are_used_and_validated(
    settings: Settings, embedder: HashEmbedder, tmp_path: Path
) -> None:
    import json

    from bitesmart_recsys.recsys import load_saved_catalog, read_products

    products = read_products(settings.catalog_path or "")
    vectors = embedder.embed([p.to_passage_text() for p in products])
    np.save(tmp_path / "vectors.npy", vectors)
    (tmp_path / "ids.json").write_text(json.dumps([p.id for p in products]), encoding="utf-8")

    cat = load_saved_catalog(products, tmp_path / "vectors.npy", embedder.dim)
    assert np.array_equal(cat.vectors, vectors.astype(np.float32))

    with pytest.raises(ValueError, match="expected"):
        load_saved_catalog(products[:-1], tmp_path / "vectors.npy")
    with pytest.raises(ValueError, match="dimension"):
        load_saved_catalog(products, tmp_path / "vectors.npy", expected_dim=7)
    (tmp_path / "ids.json").write_text(json.dumps(list(reversed([p.id for p in products]))))
    with pytest.raises(ValueError, match="does not match"):
        load_saved_catalog(products, tmp_path / "vectors.npy")

    (tmp_path / "ids.json").unlink()  # without ids.json the order is trusted, with a warning
    served = settings.model_copy(update={"vectors_path": str(tmp_path / "vectors.npy")})
    with TestClient(create_app(served, embedder)) as c:
        assert c.get("/healthz").json()["catalog_size"] == len(products)
        assert c.get("/search", params={"q": "yogurt"}).status_code == 200


def test_product_detail_lookup_and_assets(client: TestClient) -> None:
    first = client.get("/products", params={"limit": 2}).json()["items"]
    for field in ("traces", "countries", "ingredients", "nova", "nutriscore", "labels"):
        assert field in first[0]
    detail = client.get(f"/products/{first[0]['id']}")
    assert detail.status_code == 200
    assert detail.json()["id"] == first[0]["id"]
    missing = client.get("/products/nope")
    assert missing.status_code == 404
    assert missing.json()["error"]["param"] == "product_id"

    ids = [first[1]["id"], "nope", first[0]["id"]]
    looked = client.post("/products/lookup", json={"ids": ids}).json()
    assert [i["id"] for i in looked["items"]] == [first[1]["id"], first[0]["id"]]  # order kept
    assert looked["missing"] == ["nope"]
    assert client.post("/products/lookup", json={"ids": []}).status_code == 400

    for name, marker in (("app.js", "BiteSmart web app"), ("app.css", "--brand")):
        asset = client.get(f"/assets/{name}")
        assert asset.status_code == 200
        assert marker in asset.text
    assert client.get("/assets/missing.js").status_code == 404


def test_request_larger_than_the_queue_is_a_400_not_a_429(
    settings: Settings, embedder: HashEmbedder
) -> None:
    small = settings.model_copy(update={"max_queue_size": 4})
    with TestClient(create_app(small, embedder)) as c:
        r = c.post("/v1/embeddings", json={"model": MODEL, "input": ["x"] * 5})
    assert r.status_code == 400
    assert "1 to 4 items" in r.json()["error"]["message"]


def test_very_long_input_is_rejected(client: TestClient) -> None:
    r = client.post("/v1/embeddings", json={"model": MODEL, "input": "a" * 20_001})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "input"


def test_model_failure_gives_openai_style_500(
    settings: Settings, embedder: HashEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(create_app(settings, embedder)) as c:
        monkeypatch.setattr(embedder, "embed", lambda texts: (_ for _ in ()).throw(OSError("x")))
        r = c.post("/v1/embeddings", json={"model": MODEL, "input": "yogurt"})
    assert r.status_code == 500
    body = r.json()["error"]
    assert body["type"] == "server_error"
    assert "OSError" not in body["message"]


def test_unknown_route_and_wrong_method_use_the_openai_error_format(client: TestClient) -> None:
    assert client.get("/v1/nothing").json()["error"]["type"] == "invalid_request_error"
    r = client.get("/v1/embeddings")
    assert r.status_code == 405
    assert "error" in r.json()


def test_token_id_input_names_the_input_field(client: TestClient) -> None:
    r = client.post("/v1/embeddings", json={"model": MODEL, "input": [[1, 2, 3]]})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "input"


def test_allergen_without_prefix_is_still_excluded(client: TestClient) -> None:
    catalog = client.app.state.s.recommender.catalog  # type: ignore[attr-defined]

    def has_milk(hit: dict[str, str]) -> bool:
        payload = catalog.payloads[catalog.row_of(hit["id"])]
        return "en:milk" in payload.get("allergens_hierarchy", [])

    plain = client.get("/search", params={"q": "milk yogurt", "k": 30}).json()["hits"]
    assert any(has_milk(h) for h in plain)  # so the check below is not empty
    r = client.get("/search", params={"q": "milk yogurt", "k": 30, "exclude_allergen": "Milk"})
    assert r.status_code == 200
    assert r.json()["hits"]
    assert not any(has_milk(h) for h in r.json()["hits"])
