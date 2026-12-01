"""Figure F5, search quality with exact search and with approximate indexes side by side.

The two quality tasks (see quality.py) run over the whole 100K corpus, not only the labelled
products, so the labelled products are mixed with about 89,000 unlabelled distractors. Every
index answers the same queries and the same metrics are computed from its result lists.

The tasks are built once on the machine that has the embedding model, and saved to a folder.
That folder holds the query vectors, so a machine without the model can run the comparison.
Nothing is overwritten and every run writes into a new folder.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bitesmart_recsys.data.off import Pair, normalize_code
from bitesmart_recsys.embedding.base import Embedder
from bitesmart_recsys.embedding.shards import embed_texts
from bitesmart_recsys.indexes import IndexUnavailableError, create_index
from bitesmart_recsys.recsys.models import Product

from .quality import (
    NameTask,
    SubstituteTask,
    build_name_task,
    build_substitute_task,
    ranking_metrics,
)
from .runner import IndexSpec

logger = logging.getLogger(__name__)

TOP = 10
EF_GRID = (16, 32, 128)
NPROBE_GRID = (1, 4, 16, 64)
COLUMNS = ("mrr@10", "hit@1", "hit@5", "hit@10", "recall@10", "ndcg@10")


def ids_digest(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def save_quality_tasks(
    products: Sequence[Product],
    pairs: Sequence[Pair],
    embedder: Embedder,
    out_dir: str | Path,
    n_name_queries: int = 1000,
    seed: int = 42,
    batch_size: int = 64,
) -> Path:
    """Build both tasks over `products` and save them, with the task A vectors, to a new folder."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    names = [p.product_name for p in products]
    ids = [p.id for p in products]
    row_of = {normalize_code(i): r for r, i in enumerate(ids)}
    name_task = build_name_task(names, n_name_queries, seed)
    sub_task = build_substitute_task(row_of, pairs)
    vectors = embed_texts(embedder, ["query: " + t for t in name_task.texts], batch_size)
    np.save(out / "task_a_vectors.npy", vectors, allow_pickle=False)
    task_a = {
        "rows": name_task.rows,
        "texts": name_task.texts,
        "relevant": [sorted(rel) for rel in name_task.relevant],
    }
    task_b = {
        "rows": sub_task.rows,
        "min_grade": sub_task.min_grade,
        "relevant": [sorted(rel.items()) for rel in sub_task.relevant],
    }
    (out / "task_a.json").write_text(json.dumps(task_a, ensure_ascii=False), encoding="utf-8")
    (out / "task_b.json").write_text(json.dumps(task_b), encoding="utf-8")
    (out / "tasks.json").write_text(
        json.dumps(
            {
                "corpus": len(products),
                "ids_sha256": ids_digest(ids),
                "task_a_queries": len(name_task.rows),
                "task_b_queries": len(sub_task.rows),
                "seed": seed,
                "model": embedder.model_name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out


def load_quality_tasks(
    folder: str | Path, n_corpus: int, ids: Sequence[str] | None = None
) -> tuple[NameTask, np.ndarray, SubstituteTask]:
    """Read the saved tasks and check that they belong to a corpus of this size and order."""
    base = Path(folder)
    meta = json.loads((base / "tasks.json").read_text(encoding="utf-8"))
    if meta["corpus"] != n_corpus:
        raise ValueError(f"tasks were built for {meta['corpus']} products, corpus has {n_corpus}")
    if ids is not None and ids_digest(ids) != meta["ids_sha256"]:
        raise ValueError("the product ids differ from the ones the tasks were built for")
    a = json.loads((base / "task_a.json").read_text(encoding="utf-8"))
    b = json.loads((base / "task_b.json").read_text(encoding="utf-8"))
    vectors = np.load(base / "task_a_vectors.npy")
    if len(vectors) != len(a["rows"]):
        raise ValueError("task A vectors and queries do not match")
    name_task = NameTask(
        rows=a["rows"], texts=a["texts"], relevant=[{r: 1 for r in rel} for rel in a["relevant"]]
    )
    sub_task = SubstituteTask(
        rows=b["rows"],
        relevant=[{int(r): int(g) for r, g in rel} for rel in b["relevant"]],
        min_grade=int(b["min_grade"]),
    )
    return name_task, vectors, sub_task


def quality_specs(indexes: Sequence[str], qdrant_url: str | None, run_id: str) -> list[IndexSpec]:
    """The exact reference first, then each requested family at several search efforts."""
    unknown = sorted(set(indexes) - {"faiss", "hnswlib", "qdrant"})
    if unknown or not indexes:
        raise ValueError(
            f"indexes must be a non-empty list of faiss, hnswlib, qdrant, got {indexes}"
        )
    specs = [IndexSpec("numpy_exact")]
    if "faiss" in indexes:
        specs.append(
            IndexSpec(
                "faiss_hnsw",
                {"m": 16, "ef_construction": 200},
                [{"ef_search": e} for e in EF_GRID],
            )
        )
        specs.append(IndexSpec("faiss_ivf", {"nlist": 1024}, [{"nprobe": p} for p in NPROBE_GRID]))
    if "hnswlib" in indexes:
        specs.append(
            IndexSpec(
                "hnswlib", {"m": 16, "ef_construction": 200}, [{"ef_search": e} for e in EF_GRID]
            )
        )
    if "qdrant" in indexes:
        if not qdrant_url:
            raise ValueError("the qdrant index needs a server url")
        build = {
            "url": qdrant_url,
            "m": 16,
            "ef_construct": 200,
            "recreate": False,  # never drop an existing collection
            "on_disk_payload": True,
            "collection": f"quality_{run_id}",
        }
        specs.append(IndexSpec("qdrant", build, [{"hnsw_ef": e} for e in EF_GRID]))
    return specs


def _rank(index: Any, queries: np.ndarray, exclude: Sequence[int] | None) -> np.ndarray:
    """Top 10 ids per query. A query row hidden from itself is dropped from its own list."""
    k = TOP + (1 if exclude is not None else 0)
    ids, _ = index.search(queries, k)
    if exclude is None:
        return np.asarray(ids[:, :TOP], dtype=np.int64)
    out = np.full((len(queries), TOP), -1, dtype=np.int64)
    for row, (found, hidden) in enumerate(zip(ids, exclude, strict=True)):
        kept = [int(x) for x in found if x != hidden][:TOP]
        out[row, : len(kept)] = kept
    return out


def run_quality_benchmark(
    vectors: np.ndarray,
    name_task: NameTask,
    name_vectors: np.ndarray,
    sub_task: SubstituteTask,
    specs: Sequence[IndexSpec],
    out_dir: str | Path,
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate Tasks A and B with every index setting. Writes CSV, JSON and a report."""
    say = progress or (lambda _m: None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    docs = np.ascontiguousarray(vectors, dtype=np.float32)
    payloads: list[dict[str, Any]] = [{} for _ in range(len(docs))]
    sub_queries = np.ascontiguousarray(docs[sub_task.rows])
    strong = [
        {r: g for r, g in rel.items() if g >= sub_task.min_grade} for rel in sub_task.relevant
    ]

    rows: list[dict[str, Any]] = []
    log_path = out / "partial.jsonl"
    for spec in specs:
        try:
            index = create_index(spec.name, **spec.build)
        except IndexUnavailableError as exc:
            logger.warning("backend skipped", extra={"index": spec.name, "reason": str(exc)})
            continue
        started = time.perf_counter()
        index.build(docs, payloads)
        build_s = time.perf_counter() - started
        say(f"{spec.name} built in {build_s:.1f}s")
        for params in spec.sweep:
            index.set_search_params(**params)
            a = ranking_metrics(_rank(index, name_vectors, None), name_task.relevant)
            ranked_b = _rank(index, sub_queries, sub_task.rows)
            b = ranking_metrics(ranked_b, strong)
            b["ndcg@10"] = ranking_metrics(ranked_b, sub_task.relevant)["ndcg@10"]
            row: dict[str, Any] = {
                "index": spec.name,
                "build_params": str(
                    {k: v for k, v in spec.build.items() if k not in ("url", "payload_schema")}
                ),
                "search_params": str(params),
                "build_s": round(build_s, 2),
                "task_a_queries": int(a["queries"]),
                "task_b_queries": int(b["queries"]),
            }
            row.update({f"A_{c}": round(a[c], 4) for c in COLUMNS if c in a})
            row.update({f"B_{c}": round(b[c], 4) for c in COLUMNS if c in b})
            rows.append(row)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            say(f"{spec.name} {params} A mrr {row['A_mrr@10']} B ndcg {row['B_ndcg@10']}")
        index.close()
    if not rows:
        raise RuntimeError("no index produced a result")
    _write_reports(rows, out, len(docs))
    return rows


def _write_reports(rows: list[dict[str, Any]], out: Path, corpus: int) -> None:
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    reference = next((r for r in rows if r["index"] == "numpy_exact"), None)
    lines = [
        "# Search quality with exact and approximate indexes",
        "",
        f"Corpus of {corpus} products. Task A finds a product from a noisy name,"
        f" task B finds alternatives rated better or best.",
        "Definitions are in `bitesmart_recsys/bench/quality.py`.",
        "",
        "| index | build params | search params | A MRR@10 | A hit@1 | A hit@10 "
        "| B MRR@10 | B hit@10 | B recall@10 | B nDCG@10 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        cells = [
            r["index"],
            r["build_params"],
            r["search_params"],
            f"{r['A_mrr@10']:.3f}",
            f"{r['A_hit@1']:.3f}",
            f"{r['A_hit@10']:.3f}",
            f"{r['B_mrr@10']:.3f}",
            f"{r['B_hit@10']:.3f}",
            f"{r['B_recall@10']:.3f}",
            f"{r['B_ndcg@10']:.3f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if reference:
        lines += [
            "",
            f"Exact search reference. A MRR@10 {reference['A_mrr@10']:.3f},"
            f" B nDCG@10 {reference['B_ndcg@10']:.3f}.",
        ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
