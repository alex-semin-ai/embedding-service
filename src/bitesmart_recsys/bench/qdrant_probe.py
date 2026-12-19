"""Figure F8, why does Qdrant lose recall on the 31.7% category filter?

In F3 the Qdrant server had recall 1.000 on seven filters and 0.847 on the category filter that
passes 31.7% of products (ef 16). The working explanation is the query planner. Qdrant compares
the estimated number of matching points with `full_scan_threshold`. Below it, it scans the
matching points, which is exact. Above it, it walks the HNSW graph, which can miss answers.

This stage tests that explanation. It builds the same collection under three settings and
measures recall for six filters and five values of ef, plus Qdrant's own exact search.

four_segments   four segments, the server default of the F3 machine (4 CPU cores)
one_segment     one segment, so the threshold is compared with the whole collection
never_scan      four segments and full_scan_threshold of 10 KB (the minimum), so the planner
                almost never scans

Each collection is deleted after its variant, only collections this stage created.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient

from bitesmart_recsys.indexes import create_index
from bitesmart_recsys.indexes.qdrant_index import QdrantIndex

from .real import REAL_PAYLOAD_SCHEMA, RealData, environment_info, selectivity_ladder
from .runner import _timed_queries, tie_aware_recall

K = 10
EF_VALUES = (16, 32, 64, 128, 256)
FILTER_NAMES = (
    "none",
    "random_50pct",
    "random_10pct",
    "category_50pct",  # the tag closest to 50%, in fact 31.7% (en:snacks)
    "category_10pct",  # 9.7% (en:frozen-foods)
    "category_1pct",
)
VARIANTS: dict[str, dict[str, Any]] = {
    "four_segments": {"segments": 4},
    "one_segment": {"segments": 1},
    "never_scan": {"segments": 4, "full_scan_threshold_kb": 10},  # 10 KB is the allowed minimum
}


def run_qdrant_probe(
    data: RealData,
    url: str,
    out_dir: str | Path,
    variants: dict[str, dict[str, Any]] | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    say = progress or (lambda _m: None)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=False)
    (root / "environment.json").write_text(
        json.dumps(environment_info(), indent=2), encoding="utf-8"
    )
    full = data.prefix(data.n)
    ladder = selectivity_ladder(full.payloads)
    filters = {name: ladder[name] for name in FILTER_NAMES}

    exact = create_index("numpy_exact")
    exact.build(full.vectors, full.payloads)
    truth = {name: exact.search(full.queries, K, flt) for name, flt in filters.items()}
    masks = {name: exact.allowed_mask(flt) for name, flt in filters.items()}
    share = {name: 1.0 if m is None else float(m.mean()) for name, m in masks.items()}

    rows: list[dict[str, Any]] = []
    facts: dict[str, Any] = {}
    for variant, extra in (variants or VARIANTS).items():
        collection = f"probe_{root.name}_{variant}"
        say(f"build {variant} {extra}")
        index = create_index(
            "qdrant",
            url=url,
            m=16,
            ef_construct=200,
            payload_schema=REAL_PAYLOAD_SCHEMA,
            recreate=False,
            on_disk_payload=True,
            collection=collection,
            **extra,
        )
        assert isinstance(index, QdrantIndex)
        index.build(full.vectors, full.payloads)
        facts[variant] = {"settings": extra, **index.collection_facts()}
        say(f"  {facts[variant]}")
        sweep = [{"hnsw_ef": ef, "exact": 0} for ef in EF_VALUES] + [{"hnsw_ef": 16, "exact": 1}]
        for params in sweep:
            index.set_search_params(**params)
            for name, flt in filters.items():
                found, lat, _ = _timed_queries(index, full.queries, K, flt)
                recall = tie_aware_recall(
                    found, *truth[name], full.queries, full.vectors, masks[name]
                )
                rows.append(
                    {
                        "variant": variant,
                        "filter": name,
                        "share": round(share[name], 4),
                        "ef": params["hnsw_ef"],
                        "exact": bool(params["exact"]),
                        "recall_at_10": round(recall, 4),
                        "p50_ms": round(float(np.percentile(lat, 50)), 2),
                    }
                )
                ef, ex, rec = params["hnsw_ef"], params["exact"], rows[-1]["recall_at_10"]
                say(f"  {variant} ef={ef} exact={ex} {name} {rec}")
        index.close()
        _save(root, rows, facts)  # keep what is measured so far, a later variant may fail
        client = QdrantClient(url=url, timeout=600)
        client.delete_collection(collection)  # a collection this stage created
        client.close()

    return rows


def _save(root: Path, rows: list[dict[str, Any]], facts: dict[str, Any]) -> None:
    (root / "collections.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
    with (root / "results.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "summary.md").write_text(summary_table(rows), encoding="utf-8")


def summary_table(rows: list[dict[str, Any]]) -> str:
    """One table per variant. Rows are filters, columns are ef, the last column is exact search."""
    out: list[str] = []
    for variant in dict.fromkeys(r["variant"] for r in rows):
        out.append(f"### {variant}\n")
        out.append("| filter | share | " + " | ".join(f"ef {e}" for e in EF_VALUES) + " | exact |")
        out.append("|---|---|" + "---|" * (len(EF_VALUES) + 1))
        for name in dict.fromkeys(r["filter"] for r in rows):
            mine = [r for r in rows if r["variant"] == variant and r["filter"] == name]
            by_ef = {r["ef"]: r["recall_at_10"] for r in mine if not r["exact"]}
            exact_row = next(r for r in mine if r["exact"])
            cells = " | ".join(f"{by_ef[e]:.3f}" for e in EF_VALUES)
            out.append(
                f"| {name} | {mine[0]['share']:.1%} | {cells} | {exact_row['recall_at_10']:.3f} |"
            )
        out.append("")
    return "\n".join(out)
