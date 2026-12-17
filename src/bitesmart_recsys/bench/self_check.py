"""Self-retrieval check. Does a product come back first when its own vector is the query?

For an exact index the answer is yes, with one catch. Products with the same text have the
same vector, so they tie with each other and the product itself may be second or third. An
approximate index can also miss the product (graph walk too short, wrong cluster opened).
So the check reports three numbers for every index and setting.

hit@1 strict      the first result is the product itself
hit@1 tie aware   the first result scores as high as the product itself (a twin counts)
in top 10         the product is somewhere in the first ten

The queries are rows of the corpus, so there is no held-out set and no filter here.
Nothing is deleted or overwritten, the check writes a new folder.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bitesmart_recsys.indexes import create_index
from bitesmart_recsys.indexes.base import Matrix

from .runner import IndexSpec

TIE_TOLERANCE = 1e-4
TOP = 10


def default_specs(include_qdrant_local: bool = False) -> list[IndexSpec]:
    """Exact indexes, then each approximate index at a weak, the F3 and a strong setting."""
    specs = [
        IndexSpec("numpy_exact"),
        IndexSpec("faiss_flat"),
        IndexSpec(
            "faiss_hnsw",
            {"m": 16, "ef_construction": 200},
            [{"ef_search": e} for e in (16, 32, 128)],
        ),
        IndexSpec("faiss_ivf", {"nlist": 1024}, [{"nprobe": p} for p in (1, 16, 64)]),
    ]
    if include_qdrant_local:
        # the embedded mode, not the server, so it is not a replacement for the F1 numbers
        specs.append(IndexSpec("qdrant", {"m": 16, "ef_construct": 200}, [{"hnsw_ef": 16}]))
    return specs


def duplicate_counts(vectors: Matrix, rows: np.ndarray, chunk: int = 200) -> np.ndarray:
    """For each chosen row, how many other corpus rows have the same vector."""
    out = np.zeros(len(rows), dtype=np.int64)
    for start in range(0, len(rows), chunk):
        part = rows[start : start + chunk]
        scores = vectors[part] @ vectors.T
        self_score = np.einsum("ij,ij->i", vectors[part], vectors[part])
        out[start : start + chunk] = (scores >= (self_score - TIE_TOLERANCE)[:, None]).sum(1) - 1
    return out


def self_check(
    vectors: Matrix,
    specs: Sequence[IndexSpec],
    n_queries: int = 1000,
    seed: int = 0,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    say = progress or (lambda _m: None)
    n = len(vectors)
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(n, size=min(n_queries, n), replace=False))
    queries = np.ascontiguousarray(vectors[rows], dtype=np.float32)
    self_score = np.einsum("ij,ij->i", queries, queries)
    twins = duplicate_counts(vectors, rows)
    has_twin = twins > 0
    summary = {
        "corpus": n,
        "queries": len(rows),
        "queries_with_twin": int(has_twin.sum()),
        "share_with_twin": round(float(has_twin.mean()), 4),
        "max_twins": int(twins.max()),
    }
    results: list[dict[str, Any]] = []
    payloads: list[dict[str, Any]] = [{} for _ in range(n)]
    for spec in specs:
        say(f"build {spec.name} {spec.build}")
        index = create_index(spec.name, **spec.build)
        index.build(vectors, payloads)
        for params in spec.sweep:
            index.set_search_params(**params)
            ids, scores = index.search(queries, TOP)
            strict = ids[:, 0] == rows
            tie = scores[:, 0] >= self_score - TIE_TOLERANCE
            found = (ids == rows[:, None]).any(axis=1)
            unique = ~has_twin
            results.append(
                {
                    "index": spec.name,
                    "build_params": str(spec.build),
                    "search_params": str(params),
                    "hit1_strict": round(float(strict.mean()), 4),
                    "hit1_tie_aware": round(float(tie.mean()), 4),
                    "in_top10": round(float(found.mean()), 4),
                    "hit1_strict_no_twin": round(float(strict[unique].mean()), 4),
                    "hit1_strict_with_twin": (
                        round(float(strict[has_twin].mean()), 4) if has_twin.any() else None
                    ),
                }
            )
            say(f"  {spec.name} {params} strict {results[-1]['hit1_strict']}")
    return results, summary


def write_self_check(
    out_dir: str | Path, results: list[dict[str, Any]], summary: dict[str, Any]
) -> Path:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=False)
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (root / "results.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    return root
