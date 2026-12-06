"""Data preparation for the Benchmarks tab. Plain Python, so it is easy to test.

It reads the CSV files written by `bitesmart real-bench` and `bitesmart quality-bench`.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any

from bitesmart_recsys.bench.tracking import NOISE_KEYS, parse_params

DEFAULT_DIR = "docs/benchmarks/kaggle_20261122"
STAGES = {
    "recall": "f1_recall_latency",
    "scaling": "f2_scaling",
    "filters": "f3_filters",
    "quality": "f5_quality",
}

Row = dict[str, Any]


def benchmark_dir() -> Path:
    return Path(os.environ.get("BITESMART_BENCH_DIR", DEFAULT_DIR))


def _convert(value: str) -> Any:
    if value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return value


def load_stage(stage: str, root: Path | None = None) -> list[Row]:
    """Read results.csv of one stage. Returns an empty list when the file does not exist."""
    path = (root or benchmark_dir()) / STAGES[stage] / "results.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return [{k: _convert(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def _label(row: Row) -> str:
    """Short name of one setting, for example 'faiss_hnsw m=16 ef_construction=200 ef_search=64'."""
    build = {k: v for k, v in parse_params(row.get("build_params")).items() if k not in NOISE_KEYS}
    search = parse_params(row.get("search_params"))
    parts = [str(row["index"])]
    parts += [f"{k}={v}" for k, v in {**build, **search}.items()]
    return " ".join(parts)


def recall_latency(rows: list[Row]) -> list[Row]:
    """Points for the figure recall@10 against p50 latency, without a filter."""
    return [
        {
            "index": r["index"],
            "setting": _label(r),
            "recall@10": r["recall_at_k"],
            "p50 ms": r["p50_ms"],
            "index MB": r["index_mb"],
        }
        for r in rows
        if r["filter"] == "none"
    ]


def best_per_index(points: list[Row], min_recall: float = 0.95) -> list[Row]:
    """The fastest setting of each index that reaches min_recall. Indexes below it are left out."""
    best: dict[str, Row] = {}
    for p in points:
        if p["recall@10"] is None or p["p50 ms"] is None or p["recall@10"] < min_recall:
            continue
        current = best.get(p["index"])
        if current is None or p["p50 ms"] < current["p50 ms"]:
            best[p["index"]] = p
    return sorted(best.values(), key=lambda p: p["p50 ms"])


def scaling(rows: list[Row]) -> list[Row]:
    """Latency against corpus size, one line per index and setting."""
    points = [
        {
            "setting": _label(r),
            "n": int(r["n"]),
            "p50 ms": r["p50_ms"],
            "recall@10": r["recall_at_k"],
        }
        for r in rows
        if r["filter"] == "none"
    ]
    return sorted(points, key=lambda p: (p["setting"], p["n"]))


def filter_effect(rows: list[Row], kind: str = "random") -> list[Row]:
    """Latency and recall against filter selectivity. kind is 'random' or 'category'."""
    points = [
        {
            "setting": _label(r),
            "selectivity %": round(100 * r["selectivity"], 2),
            "p50 ms": r["p50_ms"],
            "recall@10": r["recall_at_k"],
        }
        for r in rows
        if str(r["filter"]).startswith(kind) or r["filter"] == "none"
    ]
    return sorted(points, key=lambda p: (p["setting"], p["selectivity %"]))


def to_series(points: list[Row], x: str, y: str, group: str) -> dict[str, list[Any]]:
    """Long format columns (x, y, group) that Streamlit charts accept."""
    return {x: [p[x] for p in points], y: [p[y] for p in points], group: [p[group] for p in points]}


def quality_table(rows: list[Row]) -> list[Row]:
    """Search quality rows (MRR, recall@10) of both tasks, best MRR first."""
    table = [
        {
            "setting": _label(r),
            "A MRR@10": r.get("A_mrr@10"),
            "A recall@10": r.get("A_recall@10"),
            "B MRR@10": r.get("B_mrr@10"),
            "B recall@10": r.get("B_recall@10"),
        }
        for r in rows
    ]
    return sorted(table, key=lambda p: -(p["A MRR@10"] or 0.0))
