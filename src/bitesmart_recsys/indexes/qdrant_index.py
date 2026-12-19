"""Qdrant backend, either a real server (url) or the embedded local mode (':memory:').

The embedded mode is exact brute force, so only a server gives a fair HNSW comparison.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from .base import IdMatrix, Matrix, VectorIndex
from .filters import AnyOf, Condition, Filter, Node

logger = logging.getLogger(__name__)

# The default client timeout is 5 s, too short for building a payload index on 100K points.
CLIENT_TIMEOUT_S = 600
MAX_POLL_FAILURES = 5

_RANGE = {"gte": "gte", "lte": "lte"}


def _condition(cond: Condition) -> qm.FieldCondition:
    if cond.op == "eq":
        return qm.FieldCondition(key=cond.field, match=qm.MatchValue(value=cond.value))
    if cond.op == "any":
        return qm.FieldCondition(key=cond.field, match=qm.MatchAny(any=list(cond.value)))
    return qm.FieldCondition(key=cond.field, range=qm.Range(**{_RANGE[cond.op]: cond.value}))


def _node(node: Node) -> qm.Condition:
    if isinstance(node, AnyOf):
        return qm.Filter(should=[_condition(c) for c in node.conditions])
    return _condition(node)


def to_qdrant_filter(flt: Filter | None) -> qm.Filter | None:
    """Translate the neutral filter into a Qdrant filter."""
    if flt is None or flt.is_empty:
        return None
    return qm.Filter(
        must=[_node(n) for n in flt.must] or None,
        must_not=[_node(n) for n in flt.must_not] or None,
    )


class QdrantIndex(VectorIndex):
    name = "qdrant"

    def __init__(
        self,
        url: str | None = None,
        collection: str = "bitesmart_bench",
        m: int = 16,
        ef_construct: int = 128,
        hnsw_ef: int = 64,
        payload_schema: Mapping[str, str] | None = None,
        client: QdrantClient | None = None,
        recreate: bool = True,
        on_disk_payload: bool = False,
        indexing_threshold_kb: int = 1000,
        segments: int | None = None,
        full_scan_threshold_kb: int | None = None,
    ) -> None:
        super().__init__()
        self.url = url
        self.collection = collection
        self.m, self.ef_construct, self.hnsw_ef = m, ef_construct, hnsw_ef
        self.payload_schema = dict(payload_schema or {})
        self.recreate = recreate
        self.on_disk_payload = on_disk_payload
        self.indexing_threshold_kb = indexing_threshold_kb
        # The threshold applies to each segment, and Qdrant splits a collection over several
        # segments. Small collections stay below it in every segment and are never indexed,
        # so use segments=1 for them. None keeps the server default.
        self.segments = segments
        # Below this size of matching vectors (per segment) the planner scans instead of using HNSW.
        # None keeps the server default.
        self.full_scan_threshold_kb = full_scan_threshold_kb
        self.exact = False
        self.indexed_share: float | None = None
        if client is None:
            client = (
                QdrantClient(url=url, timeout=CLIENT_TIMEOUT_S) if url else QdrantClient(":memory:")
            )
        self._client = client

    @property
    def is_server(self) -> bool:
        return self.url is not None

    def _build(self, vectors: Matrix, payloads: Sequence[Mapping[str, Any]]) -> None:
        if self._client.collection_exists(self.collection):
            if not self.recreate:
                raise FileExistsError(f"collection {self.collection} already exists")
            self._client.delete_collection(self.collection)
        self._client.create_collection(
            self.collection,
            vectors_config=qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE),
            hnsw_config=qm.HnswConfigDiff(
                m=self.m,
                ef_construct=self.ef_construct,
                full_scan_threshold=self.full_scan_threshold_kb,
            ),
            on_disk_payload=self.on_disk_payload,
            # the server default (20 MB) would leave small collections as plain scans
            optimizers_config=qm.OptimizersConfigDiff(
                indexing_threshold=self.indexing_threshold_kb,
                default_segment_number=self.segments,
            ),
        )
        if self.is_server:
            for field, schema in self.payload_schema.items():
                self._client.create_payload_index(
                    self.collection, field_name=field, field_schema=qm.PayloadSchemaType(schema)
                )
        self._client.upload_collection(
            self.collection,
            vectors=vectors,
            payload=[dict(p) for p in payloads],
            ids=range(self.n),
            batch_size=256,
        )
        if self.is_server:
            self._wait_until_indexed()
        logger.info("qdrant collection built", extra={"collection": self.collection, "n": self.n})

    def _wait_until_indexed(self, timeout_s: float = 1800.0, poll_s: float = 2.0) -> None:
        """Block until the server has built the HNSW index in the background.

        Qdrant indexes after the upload returns. Searching before that measures a plain scan,
        not HNSW. The wait ends after two green status polls in a row. When most vectors
        are still unindexed afterwards the build fails loudly instead of benchmarking a scan.
        """
        if self.n * self.dim * 4 / 1024 < 2 * self.indexing_threshold_kb:
            return  # too small to be indexed at all
        deadline = time.monotonic() + timeout_s
        greens = 0
        failures = 0
        while True:
            try:
                info = self._client.get_collection(self.collection)
            except Exception:
                # one dropped connection must not throw away a build that took an hour
                failures += 1
                if failures > MAX_POLL_FAILURES:
                    raise
                logger.warning(
                    "status poll failed, retrying",
                    extra={"collection": self.collection, "failures": failures},
                    exc_info=True,
                )
                greens = 0
                time.sleep(poll_s)
                continue
            failures = 0
            greens = greens + 1 if info.status == qm.CollectionStatus.GREEN else 0
            if greens >= 2:
                self.indexed_share = (info.indexed_vectors_count or 0) / max(self.n, 1)
                if self.indexed_share < 0.9:
                    raise RuntimeError(
                        f"only {self.indexed_share:.0%} of {self.collection} is indexed, "
                        "the benchmark would measure a scan"
                    )
                return
            if time.monotonic() > deadline:
                raise TimeoutError(f"{self.collection} was not indexed within {timeout_s:.0f} s")
            time.sleep(poll_s)

    def search(self, queries: Matrix, k: int, flt: Filter | None = None) -> tuple[IdMatrix, Matrix]:
        qfilter = to_qdrant_filter(flt)
        params = qm.SearchParams(hnsw_ef=self.hnsw_ef, exact=self.exact) if self.is_server else None
        ids_out, scores_out = self.empty_result(len(queries), k)
        for row, q in enumerate(queries):
            response = self._client.query_points(
                self.collection,
                query=np.asarray(q, dtype=np.float32).tolist(),
                limit=k,
                query_filter=qfilter,
                search_params=params,
                with_payload=False,
            )
            for col, point in enumerate(response.points):
                ids_out[row, col] = int(point.id)
                scores_out[row, col] = point.score
        return ids_out, scores_out

    def set_search_params(self, **params: Any) -> None:
        accepted = self._accept_params(params, {"hnsw_ef", "exact"})
        self.hnsw_ef = accepted.get("hnsw_ef", self.hnsw_ef)
        self.exact = bool(accepted.get("exact", int(self.exact)))  # exact=1 makes the server scan

    def collection_facts(self) -> dict[str, Any]:
        """What the server built, for experiments that depend on how the planner sees it."""
        info = self._client.get_collection(self.collection)
        hnsw = info.config.hnsw_config
        return {
            "status": str(info.status),
            "points": info.points_count,
            "indexed_vectors": info.indexed_vectors_count,
            "segments": info.segments_count,
            "full_scan_threshold_kb": hnsw.full_scan_threshold,
            "m": hnsw.m,
            "ef_construct": hnsw.ef_construct,
        }

    def describe(self) -> dict[str, Any]:
        mode = "server" if self.is_server else "embedded-exact"
        return {
            "index": self.name,
            "mode": mode,
            "m": self.m,
            "hnsw_ef": self.hnsw_ef,
            "exact": self.exact,
            "indexed_share": self.indexed_share,
        }

    def close(self) -> None:
        self._client.close()
