from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from bitesmart_recsys.ui.client import ApiClient


def test_client_health_search_and_similar(client: TestClient) -> None:
    ui = ApiClient("http://testserver", http=client)  # TestClient is an httpx.Client
    assert ui.health()["catalog_size"] > 0
    hits = ui.search("yogurt", k=4, vegan=True, exclude_allergens=["en:milk"])
    assert 0 < len(hits) <= 4
    source = client.app.state.s.recommender.catalog.products[0].id  # type: ignore[attr-defined]
    assert ui.similar(source, k=2)["source_id"] == source
    with pytest.raises(Exception, match="404"):
        ui.similar("missing-id")


def test_client_builds_its_own_session_with_key() -> None:
    ui = ApiClient("http://example.test/", api_key="k")
    assert ui._http.headers["Authorization"] == "Bearer k"
    assert str(ui._http.base_url) == "http://example.test"
    ui.close()
