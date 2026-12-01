"""Benchmark on real embeddings, figures F1 to F3.

F1  recall@10 against latency for every index and parameter, no filter, full size
F2  latency, build time and memory against dataset size at one operating point per index
F3  latency and recall against filter selectivity, two filter families

Nothing is deleted or overwritten. Every run writes into a new folder and every Qdrant
collection gets a unique name.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bitesmart_recsys.indexes import Condition, Filter
from bitesmart_recsys.indexes.base import Matrix
from bitesmart_recsys.indexes.filters import compute_mask
from bitesmart_recsys.recsys import read_products
from bitesmart_recsys.recsys.models import PAYLOAD_SCHEMA

from .dataset import BenchData
from .report import write_report
from .runner import IndexSpec, Result, run_benchmark

logger = logging.getLogger(__name__)

BUCKETS = 10_000
TARGETS = (0.5, 0.1, 0.01, 0.001)
M_GRID = (16, 32, 64)
EF_GRID = (16, 32, 64, 128, 256)
NLIST_GRID = (256, 1024, 4096)
NPROBE_GRID = (1, 4, 16, 64)
QDRANT_M_GRID = (16, 32)
RECALL_TARGET = 0.95
# The random filter field needs a payload index, or Qdrant would scan every payload for it
REAL_PAYLOAD_SCHEMA = {**PAYLOAD_SCHEMA, "bucket": "integer"}


def _bucket(product_id: str) -> int:
    digest = hashlib.blake2b(product_id.encode(), digest_size=4).digest()
    return int.from_bytes(digest, "little") % BUCKETS


@dataclass
class RealData:
    """Corpus vectors and payloads, plus held-out query vectors that are not in the corpus."""

    vectors: Matrix
    payloads: list[dict[str, Any]]
    queries: Matrix

    @property
    def n(self) -> int:
        return len(self.vectors)

    def prefix(self, n: int) -> BenchData:
        """The first n corpus rows. Because the subset is shuffled, prefixes are nested samples."""
        return BenchData(
            vectors=np.ascontiguousarray(self.vectors[:n]),
            payloads=self.payloads[:n],
            queries=self.queries,
        )


def load_real_data(
    vectors_path: str | Path, subset_path: str | Path, n_queries: int = 1000
) -> RealData:
    """Corpus is every row but the last `n_queries`, which become the held-out queries."""
    vectors = np.load(vectors_path, mmap_mode="r")
    products = read_products(subset_path)
    if len(products) != len(vectors):
        raise ValueError(f"{len(vectors)} vectors but {len(products)} products")
    payloads = [{**p.to_payload(), "bucket": _bucket(p.id)} for p in products]
    split = len(products) - n_queries
    return RealData(
        vectors=np.array(vectors[:split], dtype=np.float32),  # a copy in RAM, not a lazy memmap
        payloads=payloads[:split],
        queries=np.array(vectors[split:], dtype=np.float32),
    )


def selectivity_ladder(
    payloads: Sequence[dict[str, Any]], targets: Sequence[float] = TARGETS
) -> dict[str, Filter | None]:
    """Filters from no filter down to very selective, in two families.

    random_*    a hash bucket, so the filter is unrelated to the vectors
    category_*  the category tag whose share is closest to the target, so it is aligned with
                the vector clusters, which is the hard case for filtered ANN
    """
    n = len(payloads)
    ladder: dict[str, Filter | None] = {"none": None}
    for target in targets:
        limit = max(round(target * BUCKETS) - 1, 0)
        ladder[f"random_{target * 100:g}pct"] = Filter(
            must=(Condition("bucket", "lte", float(limit)),)
        )
    counts = Counter(tag for p in payloads for tag in set(p["categories_hierarchy"]))
    for target in targets:
        tag, _ = min(counts.items(), key=lambda kv: abs(kv[1] / n - target))
        ladder[f"category_{target * 100:g}pct"] = Filter(
            must=(Condition("categories_hierarchy", "eq", tag),)
        )
    return ladder


def describe_ladder(
    ladder: dict[str, Filter | None], payloads: Sequence[dict[str, Any]] | None = None
) -> dict[str, str]:
    """Readable filter descriptions, with the real share of products that pass when known.

    The names carry the target share, but a category filter uses the nearest available tag,
    so the real share can differ.
    """
    out: dict[str, str] = {}
    for name, flt in ladder.items():
        if flt is None:
            out[name] = "no filter"
            continue
        text = repr(flt.must[0])
        if payloads is not None:
            text += f" passes {float(compute_mask(payloads, flt).mean()):.2%} of products"
        out[name] = text
    return out


def _jsonl_sink(path: Path) -> Callable[[Result], None]:
    """Append each finished row to a file, so a crash keeps what was measured so far."""

    def write(row: Result) -> None:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row.as_dict()) + chr(10))

    return write


def grid_specs(indexes: Sequence[str], qdrant_url: str | None, run_id: str) -> list[IndexSpec]:
    unknown = sorted(set(indexes) - {"faiss", "hnswlib", "qdrant"})
    if unknown or not indexes:
        raise ValueError(
            f"indexes must be a non-empty list of faiss, hnswlib, qdrant, got {list(indexes)}"
        )
    specs: list[IndexSpec] = []
    if "faiss" in indexes:
        specs += [IndexSpec("numpy_exact"), IndexSpec("faiss_flat")]
        for m in M_GRID:
            sweep = [{"ef_search": e} for e in EF_GRID]
            specs.append(IndexSpec("faiss_hnsw", {"m": m, "ef_construction": 200}, sweep))
        for nlist in NLIST_GRID:
            specs.append(
                IndexSpec("faiss_ivf", {"nlist": nlist}, [{"nprobe": p} for p in NPROBE_GRID])
            )
    if "hnswlib" in indexes:
        for m in M_GRID:
            sweep = [{"ef_search": e} for e in EF_GRID]
            specs.append(IndexSpec("hnswlib", {"m": m, "ef_construction": 200}, sweep))
    if "qdrant" in indexes:
        if not qdrant_url:
            raise ValueError("the qdrant index needs a server url")
        for m in QDRANT_M_GRID:
            build = {
                "url": qdrant_url,
                "m": m,
                "ef_construct": 200,
                "payload_schema": REAL_PAYLOAD_SCHEMA,
                "recreate": False,  # never drop an existing collection
                "on_disk_payload": True,  # collections are kept, so keep their payloads out of RAM
                "collection": f"bench_{run_id}_f1_m{m}",
            }
            specs.append(IndexSpec("qdrant", build, [{"hnsw_ef": e} for e in EF_GRID]))
    return specs


def pick_operating_points(
    results: Sequence[Result], run_id: str, stage: str, target: float = RECALL_TARGET
) -> list[IndexSpec]:
    """One spec per index family, the fastest setting that reaches the recall target.

    When no setting reaches it, the setting with the highest recall is used.
    """
    best: dict[str, Result] = {}
    for row in (r for r in results if r.filter == "none"):
        current = best.get(row.index)
        if current is None:
            best[row.index] = row
            continue
        ok_new, ok_old = row.recall_at_k >= target, current.recall_at_k >= target
        if (ok_new, -row.p50_ms if ok_new else row.recall_at_k) > (
            ok_old,
            -current.p50_ms if ok_old else current.recall_at_k,
        ):
            best[row.index] = row
    specs: list[IndexSpec] = []
    for name, row in best.items():
        build: dict[str, Any] = ast.literal_eval(row.build_params)
        sweep: list[dict[str, Any]] = [ast.literal_eval(row.search_params)]
        if name == "qdrant":
            build["payload_schema"] = REAL_PAYLOAD_SCHEMA
            build["collection"] = f"bench_{run_id}_{stage}"
        specs.append(IndexSpec(name, build, sweep))
    return specs


def environment_info() -> dict[str, Any]:
    """Machine and library versions, saved with every run.

    Latency, build time and memory depend on the machine, so a result without it cannot be
    compared with a result from another computer.
    """
    import importlib.metadata as md
    import os
    import platform

    import psutil

    libraries: dict[str, str | None] = {}
    for name in ("numpy", "faiss-cpu", "hnswlib", "qdrant-client"):
        try:
            libraries[name] = md.version(name)
        except md.PackageNotFoundError:
            libraries[name] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "libraries": libraries,
    }


def _stage_dir(root: Path, name: str) -> Path:
    path = root / name
    if path.exists():
        raise FileExistsError(f"refusing to reuse {path}")
    return path


def run_real_benchmark(
    data: RealData,
    indexes: Sequence[str],
    out_dir: str | Path,
    sizes: Sequence[int] = (10_000, 50_000),
    qdrant_url: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, list[Result]]:
    """Run F1, then F3 and F2 at the operating points found in F1. Returns results per stage."""
    say = progress or (lambda _m: None)
    too_big = [s for s in sizes if not 0 < s < data.n]
    if too_big:
        raise ValueError(f"sizes must be between 1 and {data.n - 1}, got {too_big}")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=False)
    run_id = root.name
    (root / "environment.json").write_text(
        json.dumps(environment_info(), indent=2), encoding="utf-8"
    )
    full = data.prefix(data.n)
    stages: dict[str, list[Result]] = {}

    say(f"F1 recall against latency, {full.n} vectors")
    stages["f1_recall_latency"] = run_benchmark(
        full,
        grid_specs(indexes, qdrant_url, run_id),
        {"none": None},
        progress=say,
        mem_dir=root / "mem_data",
        sink=_jsonl_sink(root / "partial_f1.jsonl"),
    )
    write_report(stages["f1_recall_latency"], _stage_dir(root, "f1_recall_latency"))

    operating = pick_operating_points(stages["f1_recall_latency"], run_id, "op")
    (root / "operating_points.json").write_text(
        json.dumps(
            [
                {
                    "index": s.name,
                    "build": {k: v for k, v in s.build.items() if k != "payload_schema"},
                    "search": s.sweep[0],
                }
                for s in operating
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    ladder = selectivity_ladder(full.payloads)
    (root / "filters.json").write_text(
        json.dumps(describe_ladder(ladder, full.payloads), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    say("F3 latency and recall under filters")
    f3_specs = pick_operating_points(stages["f1_recall_latency"], run_id, "f3")
    stages["f3_filters"] = run_benchmark(
        full,
        f3_specs,
        ladder,
        progress=say,
        measure_memory=False,
        sink=_jsonl_sink(root / "partial_f3.jsonl"),
    )
    write_report(stages["f3_filters"], _stage_dir(root, "f3_filters"))

    say("F2 size scaling")
    scaling: list[Result] = []
    for n in [*sizes, data.n]:
        subset = full if n == data.n else data.prefix(n)  # no second full-size copy
        specs = pick_operating_points(stages["f1_recall_latency"], run_id, f"f2_{n}")
        mem_dir = root / ("mem_data" if n == data.n else f"mem_data_{n}")  # same files as F1
        scaling += run_benchmark(
            subset,
            specs,
            {"none": None},
            progress=say,
            mem_dir=mem_dir,
            sink=_jsonl_sink(root / "partial_f2.jsonl"),
        )
    stages["f2_scaling"] = scaling
    write_report(scaling, _stage_dir(root, "f2_scaling"))

    try:
        from .plots import plot_recall_latency, plot_scaling, plot_selectivity

        plot_recall_latency(stages["f1_recall_latency"], root / "f1_recall_latency")
        plot_selectivity(stages["f3_filters"], root / "f3_filters")
        plot_scaling(scaling, root / "f2_scaling")
    except ImportError:
        logger.warning("matplotlib is not installed, plots skipped")
    return stages
