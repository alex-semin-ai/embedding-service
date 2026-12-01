"""HTTP calls used by the Streamlit page. Kept apart from Streamlit so they can be tested."""

from __future__ import annotations

from typing import Any

import httpx


class ApiClient:
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        http: httpx.Client | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = http or httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout
        )

    def _get(self, path: str, **params: Any) -> dict[str, Any]:
        response = self._http.get(path, params={k: v for k, v in params.items() if v is not None})
        response.raise_for_status()
        data: dict[str, Any] = response.json()
        return data

    def health(self) -> dict[str, Any]:
        return self._get("/healthz")

    def search(
        self,
        query: str,
        k: int = 10,
        vegan: bool = False,
        lactose_free: bool = False,
        exclude_allergens: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        data = self._get(
            "/search",
            q=query,
            k=k,
            vegan=vegan or None,
            lactose_free=lactose_free or None,
            exclude_allergen=exclude_allergens or None,
        )
        hits: list[dict[str, Any]] = data["hits"]
        return hits

    def similar(self, product_id: str, k: int = 7) -> dict[str, Any]:
        return self._get(f"/similar/{product_id}", k=k)

    def close(self) -> None:
        self._http.close()
