"""Compare text variants (E1 to E4) on the labelled products with exact search.

The corpus is the set of labelled products, because only there do both ends of a substitution
pair exist. A random 10K sample would hold almost no complete pairs. The same queries are used
for every variant, only the document text changes.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bitesmart_recsys.data.off import Pair, normalize_code
from bitesmart_recsys.data.text_variants import Variant, build_text
from bitesmart_recsys.embedding.base import Embedder
from bitesmart_recsys.embedding.shards import embed_texts
from bitesmart_recsys.recsys.models import Product

from .quality import (
    build_name_task,
    build_substitute_task,
    evaluate_name_search,
    evaluate_substitutes,
)

logger = logging.getLogger(__name__)

_COLUMNS = ["mrr@10", "hit@1", "hit@5", "hit@10", "recall@10", "ndcg@10"]


def run_text_ablation(
    products: Sequence[Product],
    pairs: Sequence[Pair],
    embedder: Embedder,
    variants: Sequence[Variant],
    out_dir: str | Path,
    n_name_queries: int = 1000,
    seed: int = 42,
    batch_size: int = 64,
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Embed every variant, evaluate Tasks A and B, and write the results to a new folder."""
    say = progress or (lambda _m: None)
    if not variants or len(set(variants)) != len(variants):
        raise ValueError(f"variants must be a non-empty list without repeats, got {list(variants)}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)  # never reuse or overwrite an earlier run

    names = [p.product_name for p in products]
    row_of = {normalize_code(p.id): i for i, p in enumerate(products)}
    name_task = build_name_task(names, n_name_queries, seed)
    sub_task = build_substitute_task(row_of, pairs)
    say(
        f"corpus {len(products)} products, task A {len(name_task.rows)} queries, "
        f"task B {len(sub_task.rows)} sources"
    )
    query_vectors = embed_texts(embedder, ["query: " + t for t in name_task.texts], batch_size)

    rows: list[dict[str, Any]] = []
    log_path = out / "results.jsonl"
    for variant in variants:
        texts = ["passage: " + build_text(p.to_payload(), variant) for p in products]
        started = time.perf_counter()
        vectors = embed_texts(embedder, texts, batch_size)
        seconds = time.perf_counter() - started
        np.save(out / f"vectors_{variant}.npy", vectors, allow_pickle=False)
        sample = texts[:: max(1, len(texts) // 1000)]
        a = evaluate_name_search(name_task, query_vectors, vectors)
        b = evaluate_substitutes(sub_task, vectors)
        row: dict[str, Any] = {
            "variant": variant,
            "docs": len(texts),
            "seconds": round(seconds, 1),
            "texts_per_s": round(len(texts) / seconds, 1),
            "mean_tokens": round(embedder.count_tokens(sample) / len(sample), 1),
            "example": texts[0],
            "task_a_queries": int(a["queries"]),
            "task_b_queries": int(b["queries"]),
        }
        row.update({f"A_{k}": round(a[k], 4) for k in _COLUMNS if k in a})
        row.update({f"B_{k}": round(b[k], 4) for k in _COLUMNS if k in b})
        rows.append(row)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        say(f"{variant} done in {seconds:.0f}s, A mrr {row['A_mrr@10']}, B mrr {row['B_mrr@10']}")
        logger.info(
            "variant evaluated",
            extra={k: row[k] for k in ("variant", "seconds", "A_mrr@10", "B_mrr@10")},
        )

    _write_reports(rows, out, embedder.model_name)
    return rows


def _write_reports(rows: list[dict[str, Any]], out: Path, model: str) -> None:
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Text variant comparison",
        "",
        f"Model `{model}`, exact search. Corpus is the labelled products,"
        f" {rows[0]['docs']} documents.",
        "Task A finds a product from a noisy name.",
        "Task B finds alternatives rated better or best.",
        "Definitions are in `bitesmart_recsys/bench/quality.py`.",
        "",
        "| variant | tokens | texts/s | A queries | A MRR@10 | A hit@1 | A hit@5 | A hit@10 "
        "| B queries | B MRR@10 | B hit@1 | B hit@10 | B recall@10 | B nDCG@10 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        cells = [
            r["variant"],
            r["mean_tokens"],
            r["texts_per_s"],
            r["task_a_queries"],
            f"{r['A_mrr@10']:.3f}",
            f"{r['A_hit@1']:.3f}",
            f"{r['A_hit@5']:.3f}",
            f"{r['A_hit@10']:.3f}",
            r["task_b_queries"],
            f"{r['B_mrr@10']:.3f}",
            f"{r['B_hit@1']:.3f}",
            f"{r['B_hit@10']:.3f}",
            f"{r['B_recall@10']:.3f}",
            f"{r['B_ndcg@10']:.3f}",
        ]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    lines += ["", "Example texts", ""]
    lines += [f"- {r['variant']}: `{r['example']}`" for r in rows]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
