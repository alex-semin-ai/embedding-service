"""Product catalog with embeddings, loadable from JSONL."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from bitesmart_recsys.embedding import Embedder
from bitesmart_recsys.indexes.base import Matrix

from .models import Product

logger = logging.getLogger(__name__)


class Catalog:
    def __init__(self, products: list[Product], vectors: Matrix) -> None:
        if len(products) != len(vectors):
            raise ValueError("products and vectors must have the same length")
        self.products = products
        self.vectors = vectors
        self.payloads: list[dict[str, Any]] = [p.to_payload() for p in products]
        self._row_by_id = {p.id: i for i, p in enumerate(products)}
        self._search_text: list[str] | None = None

    def __len__(self) -> int:
        return len(self.products)

    def __contains__(self, product_id: object) -> bool:
        return product_id in self._row_by_id

    def find(self, text: str, limit: int, offset: int = 0) -> tuple[int, list[Product]]:
        """Case insensitive substring lookup in name and brand. Returns (total, one page)."""
        if self._search_text is None:  # built once, a catalog is never changed in place
            self._search_text = [f"{p.product_name} {p.brand or ''}".lower() for p in self.products]
        needle = text.strip().lower()
        rows = [i for i, t in enumerate(self._search_text) if needle in t] if needle else None
        total = len(self.products) if rows is None else len(rows)
        picked = (
            range(offset, min(offset + limit, total))
            if rows is None
            else rows[offset : offset + limit]
        )
        return total, [self.products[i] for i in picked]

    def row_of(self, product_id: str) -> int:
        try:
            return self._row_by_id[product_id]
        except KeyError:
            raise KeyError(f"unknown product id {product_id}") from None

    @classmethod
    def from_products(
        cls, products: list[Product], embedder: Embedder, batch_size: int = 64
    ) -> Catalog:
        texts = [p.to_passage_text() for p in products]
        chunks = [
            embedder.embed(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)
        ]
        vectors = np.concatenate(chunks) if chunks else np.zeros((0, embedder.dim), np.float32)
        logger.info("catalog embedded", extra={"products": len(products), "dim": embedder.dim})
        return cls(products, vectors.astype(np.float32))


def load_saved_catalog(
    products: list[Product],
    vectors_path: str | Path,
    expected_dim: int | None = None,
    embedder: Embedder | None = None,
) -> Catalog:
    """Catalog from vectors computed earlier (for example by `embed-subset`).

    Row i of the vectors must belong to products[i]. A sibling `ids.json` is used to check
    that, and a mismatch is an error, because wrong vectors would give wrong neighbours silently.
    With an `embedder`, a sibling `probe.json` also proves that the vectors come from the model
    that is configured now, so switching the model server cannot silently ruin the search.
    """
    path = Path(vectors_path)
    vectors = np.load(path)
    if vectors.ndim != 2 or len(vectors) != len(products):
        raise ValueError(f"{path} has shape {vectors.shape}, expected {len(products)} rows")
    if expected_dim is not None and vectors.shape[1] != expected_dim:
        raise ValueError(f"{path} has dimension {vectors.shape[1]}, the model has {expected_dim}")
    ids_file = path.with_name("ids.json")
    if ids_file.exists():
        ids = json.loads(ids_file.read_text(encoding="utf-8"))
        if ids != [p.id for p in products]:
            raise ValueError(
                f"{ids_file} does not match the catalog ids, wrong vectors for this file"
            )
    else:
        logger.warning("no ids.json next to the vectors, row order is not verified")
    if embedder is not None:
        from bitesmart_recsys.embedding.probe import check_probe

        check_probe(path, embedder)
    return Catalog(products, np.ascontiguousarray(vectors, dtype=np.float32))


def read_products(path: str | Path) -> list[Product]:
    with Path(path).open(encoding="utf-8") as fh:
        return [Product.model_validate_json(line) for line in fh if line.strip()]


def write_products(products: Iterable[Product], path: str | Path) -> int:
    count = 0
    with Path(path).open("w", encoding="utf-8") as fh:
        for product in products:
            fh.write(json.dumps(product.model_dump(), ensure_ascii=False) + "\n")
            count += 1
    return count
