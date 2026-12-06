"""End to end substitution pipeline.

Index search (constraints pushed down) -> hard constraint verification -> scoring ->
rerank (category transition, diversity) -> explanations.
"""

from __future__ import annotations

import copy
import logging
import time
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from bitesmart_recsys.indexes.base import Matrix, VectorIndex

from .catalog import Catalog
from .config import RecommendationConfig
from .constraints import build_filter, verify_hard_constraints
from .explain import ExplanationBuilder
from .models import Product
from .rerank import Reranker
from .scoring import Candidate, CandidateScorer

logger = logging.getLogger(__name__)


class Recommendation(BaseModel):
    id: str
    product_name: str
    brand: str | None
    score: float
    similarity: float
    reasons: list[str]
    penalties: dict[str, float] = Field(default_factory=dict)
    nutriments: dict[str, float] = Field(default_factory=dict)


class RecommendationResult(BaseModel):
    source_id: str
    source_name: str
    items: list[Recommendation]
    stats: dict[str, Any]


class Recommender:
    def __init__(self, catalog: Catalog, index: VectorIndex) -> None:
        # catalog and index always change together, as one tuple, so a search running in
        # another thread never sees a new index with an old catalog
        self._state = (catalog, index)

    @property
    def catalog(self) -> Catalog:
        return self._state[0]

    @property
    def index(self) -> VectorIndex:
        return self._state[1]

    @classmethod
    def build(cls, catalog: Catalog, index: VectorIndex) -> Recommender:
        index.build(catalog.vectors, catalog.payloads)
        return cls(catalog, index)

    def add_products(self, products: list[Product], vectors: Matrix) -> int:
        """Append products and rebuild the index. Returns the new catalog size.

        The index classes are build-once, so this costs O(n). That is fine for a demo catalog
        and is stated in the README. Existing ids are rejected, never overwritten.
        """
        if len(products) != len(vectors):
            raise ValueError("products and vectors must have the same length")
        seen = {p.id for p in products}
        clashes = sorted(i for i in seen if i in self.catalog)
        if clashes or len(seen) != len(products):
            raise ValueError(f"duplicate product ids: {clashes or 'inside the request'}")
        merged = Catalog(
            [*self.catalog.products, *products],
            np.concatenate([self.catalog.vectors, np.asarray(vectors, np.float32)]),
        )
        # build a copy, so searches keep using the old index until the swap below
        index = copy.copy(self.index)
        index._mask_cache = {}
        index.build(merged.vectors, merged.payloads)
        self._state = (merged, index)
        return len(merged)

    def search_vector(
        self, vector: Matrix, k: int, config: RecommendationConfig | None = None
    ) -> list[Candidate]:
        """Plain filtered similarity search for a query vector (no source product)."""
        config = config or RecommendationConfig()
        catalog, index = self._state
        flt = build_filter(config, None)
        ids, scores = index.search(np.asarray(vector, np.float32)[None, :], k, flt)
        raw = self._candidates(catalog, ids[0], scores[0], config.similarity.min_score)
        # same defence in depth as recommend(), the index filter is never trusted alone
        return verify_hard_constraints(raw, config, None)

    @staticmethod
    def _candidates(catalog: Catalog, ids: Any, scores: Any, min_score: float) -> list[Candidate]:
        out: list[Candidate] = []
        for row, score in zip(ids, scores, strict=True):
            if row < 0 or row >= len(catalog) or score < min_score:
                continue
            out.append(
                Candidate(
                    id=catalog.products[row].id,
                    similarity=float(score),
                    payload=catalog.payloads[row],
                )
            )
        return out

    def recommend(
        self,
        source_id: str,
        config: RecommendationConfig | None = None,
        top_n: int = 7,
    ) -> RecommendationResult:
        config = config or RecommendationConfig()
        started = time.perf_counter()
        catalog, index = self._state
        row = catalog.row_of(source_id)
        source = catalog.payloads[row]

        flt = build_filter(config, source, source_id)
        ids, scores = index.search(
            catalog.vectors[row : row + 1], config.candidate_search.limit, flt
        )
        raw = self._candidates(catalog, ids[0], scores[0], config.similarity.min_score)
        verified = verify_hard_constraints(raw, config, source, source_id)
        scored = CandidateScorer(config).score(verified)
        scored = Reranker(config).apply(scored, source)
        scored = ExplanationBuilder(config).build(scored)

        items = [
            Recommendation(
                id=s.id,
                product_name=s.payload["product_name"],
                brand=s.payload.get("brand"),
                score=round(s.score, 6),
                similarity=round(s.features.similarity, 6),
                reasons=s.debug.get("reasons", []),
                penalties=s.penalties,
                nutriments=s.payload.get("nutriments", {}),
            )
            for s in scored[:top_n]
        ]
        elapsed_ms = round(1000 * (time.perf_counter() - started), 3)
        stats = {
            "index": index.name,
            "retrieved": len(raw),
            "after_verification": len(verified),
            "returned": len(items),
            "latency_ms": elapsed_ms,
        }
        logger.info("recommendation built", extra={"source_id": source_id, **stats})
        return RecommendationResult(
            source_id=source_id, source_name=source["product_name"], items=items, stats=stats
        )
