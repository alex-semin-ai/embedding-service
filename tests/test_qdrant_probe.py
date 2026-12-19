"""Figure F8 helpers that do not need a Qdrant server."""

from __future__ import annotations

from qdrant_client import QdrantClient

from bitesmart_recsys.bench.qdrant_probe import EF_VALUES, summary_table
from bitesmart_recsys.indexes.qdrant_index import QdrantIndex


def test_summary_table_has_a_row_per_filter_and_an_exact_column() -> None:
    rows = []
    for flt, share in (("none", 1.0), ("category_50pct", 0.3172)):
        for ef in EF_VALUES:
            rows.append(
                {
                    "variant": "v",
                    "filter": flt,
                    "share": share,
                    "ef": ef,
                    "exact": False,
                    "recall_at_10": 0.9,
                    "p50_ms": 1.0,
                }
            )
        rows.append(
            {
                "variant": "v",
                "filter": flt,
                "share": share,
                "ef": 16,
                "exact": True,
                "recall_at_10": 1.0,
                "p50_ms": 5.0,
            }
        )
    table = summary_table(rows)
    assert "### v" in table
    assert "| category_50pct | 31.7% | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 | 1.000 |" in table


def test_qdrant_index_takes_exact_and_threshold_settings() -> None:
    index = QdrantIndex(client=QdrantClient(":memory:"), full_scan_threshold_kb=10)
    assert index.full_scan_threshold_kb == 10 and index.exact is False
    index.set_search_params(hnsw_ef=64, exact=1)
    assert index.hnsw_ef == 64 and index.exact is True
    index.set_search_params(exact=0)
    assert index.exact is False and index.describe()["exact"] is False
