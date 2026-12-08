"""Nutrient minimums and NOVA group filters, from the model to the HTTP API."""

from __future__ import annotations

import statistics
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from bitesmart_recsys.indexes.base import MASK_CACHE_SIZE
from bitesmart_recsys.indexes.filters import Condition, Filter, matches
from bitesmart_recsys.indexes.numpy_exact import NumpyExactIndex
from bitesmart_recsys.recsys import Product, RecommendationConfig
from bitesmart_recsys.recsys.config import HardConstraints
from bitesmart_recsys.recsys.constraints import build_filter


def hard_filter(**kwargs: Any) -> Filter:
    cfg = RecommendationConfig()
    cfg.candidate_search.hard_constraints = HardConstraints(**kwargs)
    return build_filter(cfg, None)


def test_filter_has_nova_and_floor_conditions() -> None:
    flt = hard_filter(nova_groups=[3, 1, 1], nutrient_floors={"protein": 10})
    assert Condition("nova_group", "any", (1, 3)) in flt.must
    assert Condition("nutriments.proteins_100g", "gte", 10.0) in flt.must
    assert hard_filter().is_empty


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"nova_groups": [0]}, "NOVA groups are 1, 2, 3 and 4"),
        ({"nova_groups": [5]}, "NOVA groups are 1, 2, 3 and 4"),
        ({"nutrient_caps": {"sugars_100g": -1}}, "zero or more"),
        ({"nutrient_floors": {"proteins_100g": float("nan")}}, "zero or more"),
        ({"nutrient_floors": {"proteins_100g": float("inf")}}, "zero or more"),
    ],
)
def test_invalid_limits_are_rejected(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        HardConstraints(**kwargs)


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"nova_group": 1, "nutriments": {"proteins_100g": 12.0}}, True),
        ({"nova_group": 2, "nutriments": {"proteins_100g": 10.0}}, True),  # the limit itself passes
        ({"nova_group": 4, "nutriments": {"proteins_100g": 12.0}}, False),  # wrong group
        ({"nova_group": 1, "nutriments": {"proteins_100g": 9.9}}, False),  # below the minimum
        ({"nova_group": None, "nutriments": {"proteins_100g": 12.0}}, False),  # no group, unknown
        ({"nova_group": 1, "nutriments": {}}, False),  # no protein value, unknown
    ],
)
def test_unknown_values_never_pass_a_rule(payload: dict[str, Any], expected: bool) -> None:
    flt = hard_filter(nova_groups=[1, 2], nutrient_floors={"proteins_100g": 10})
    assert matches(payload, flt) is expected


def test_mask_cache_stays_small_when_many_limits_are_tried() -> None:
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(30, 8)).astype(np.float32)
    payloads = [{"nutriments": {"sugars_100g": float(i)}} for i in range(30)]
    index = NumpyExactIndex()
    index.build(vectors, payloads)
    for limit in range(MASK_CACHE_SIZE * 2):
        flt = Filter(must=(Condition("nutriments.sugars_100g", "lte", float(limit)),))
        index.search(vectors[:1], 3, flt)
    assert len(index._mask_cache) <= MASK_CACHE_SIZE


def lookup(client: TestClient, ids: list[str]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = client.post("/products/lookup", json={"ids": ids}).json()["items"]
    return items


def test_search_applies_nova_and_protein_rules(client: TestClient, products: list[Product]) -> None:
    proteins = [p.nutriments["proteins_100g"] for p in products if "proteins_100g" in p.nutriments]
    floor = statistics.median(proteins)
    body = {
        "query": "yogurt",
        "k": 50,
        "constraints": {"nova_groups": [1, 2], "nutrient_floors": {"proteins_100g": floor}},
    }
    hits = client.post("/v1/search", json=body).json()["hits"]
    assert hits
    for item in lookup(client, [h["id"] for h in hits]):
        assert item["nova"] in (1, 2)
        assert item["nutriments"]["proteins_100g"] >= floor


def test_search_applies_a_nutrient_cap_together_with_a_floor(
    client: TestClient, products: list[Product]
) -> None:
    body = {
        "query": "snack",
        "k": 50,
        "constraints": {
            "nutrient_caps": {"salt_100g": 0.5},
            "nutrient_floors": {"sugars_100g": 1.0},
        },
    }
    for item in lookup(
        client, [h["id"] for h in client.post("/v1/search", json=body).json()["hits"]]
    ):
        assert item["nutriments"]["salt_100g"] <= 0.5
        assert item["nutriments"]["sugars_100g"] >= 1.0


def test_recommend_keeps_only_the_chosen_nova_groups(
    client: TestClient, products: list[Product]
) -> None:
    body = {
        "source_id": products[0].id,
        "top_n": 10,
        "config": {"candidate_search": {"hard_constraints": {"nova_groups": [1, 2]}}},
    }
    result = client.post("/v1/recommend", json=body)
    assert result.status_code == 200
    ids = [i["id"] for i in result.json()["items"]]
    assert ids
    assert {item["nova"] for item in lookup(client, ids)} <= {1, 2}


def test_api_rejects_an_unknown_nova_group(client: TestClient) -> None:
    body = {"query": "yogurt", "constraints": {"nova_groups": [9]}}
    response = client.post("/v1/search", json=body)
    assert response.status_code == 400
    assert "NOVA" in response.text


def test_web_page_has_the_new_controls(client: TestClient) -> None:
    script = client.get("/assets/app.js").text
    for marker in ("What is NOVA?", "nova_groups", "nutrient_floors", "nutrient_caps", "NOVA_INFO"):
        assert marker in script
