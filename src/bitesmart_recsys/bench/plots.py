"""Recall vs latency plots (needs the optional 'report' extra: matplotlib)."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

from .runner import Result

# One colour per index family in every figure, so the same index looks the same everywhere.
INDEX_COLORS = {
    "numpy_exact": "#7f7f7f",
    "faiss_flat": "#222222",
    "faiss_hnsw": "#1f77b4",
    "faiss_ivf": "#d62728",
    "hnswlib": "#2ca02c",
    "qdrant": "#9467bd",
}
_LINESTYLES = ("-", "--", ":")
_MARKERS = ("o", "s", "^")
QDRANT_NOTE = "qdrant is called over HTTP, its latency includes the network round trip"


def _color(index: str) -> str:
    return INDEX_COLORS.get(index, "#8c564b")


def _build_label(r: Result) -> str:
    """Index name plus its build parameter that matters (M or nlist), for plot legends."""
    try:
        build = ast.literal_eval(r.build_params)
    except (ValueError, SyntaxError):
        return r.index
    shown = [f"{k}={build[k]}" for k in ("m", "nlist") if k in build]
    return " ".join([r.index, *shown])


def plot_recall_latency(results: list[Result], out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_filter: dict[str, list[Result]] = defaultdict(list)
    for r in results:
        by_filter[r.filter].append(r)

    paths: list[Path] = []
    for fname, rows in by_filter.items():
        fig, ax = plt.subplots(figsize=(6, 4))
        by_index: dict[str, list[Result]] = defaultdict(list)
        for r in rows:
            by_index[_build_label(r)].append(r)
        seen: dict[str, int] = defaultdict(int)  # builds of one family differ by line style
        for name, points in by_index.items():
            points.sort(key=lambda r: r.p50_ms)
            family = points[0].index
            rank = seen[family]
            seen[family] += 1
            ax.plot(
                [p.p50_ms for p in points],
                [p.recall_at_k for p in points],
                color=_color(family),
                linestyle=_LINESTYLES[rank % len(_LINESTYLES)],
                marker=_MARKERS[rank % len(_MARKERS)],
                label=name,
            )
        ax.set_xscale("log")
        ax.set_xlabel("p50 latency, ms (log)")
        ax.set_ylabel("recall@10")
        ax.set_title(f"filter {fname}, selectivity {rows[0].selectivity:.1%}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        if any(r.index == "qdrant" for r in rows):
            fig.text(0.5, 0.005, QDRANT_NOTE, ha="center", fontsize=7)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        path = out_dir / f"recall_latency_{fname}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_selectivity(results: list[Result], out_dir: Path) -> list[Path]:
    """Recall and p50 latency against filter selectivity, one panel per filter family."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    families = {
        "random": "filter unrelated to the vectors",
        "category": "filter aligned with categories",
    }
    paths: list[Path] = []
    for metric, label, name in (
        ("recall_at_k", "recall@10", "recall"),
        ("p50_ms", "p50 latency, ms (log)", "latency"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, (family, title) in zip(axes, families.items(), strict=True):
            rows = [r for r in results if r.filter == "none" or r.filter.startswith(family)]
            by_index: dict[str, list[Result]] = defaultdict(list)
            for r in rows:
                by_index[r.index].append(r)
            for index, points in by_index.items():
                points.sort(key=lambda r: r.selectivity)
                ax.plot(
                    [p.selectivity for p in points],
                    [getattr(p, metric) for p in points],
                    "o-",
                    color=_color(index),
                    label=index,
                )
            ax.set_xscale("log")
            if metric == "p50_ms":
                ax.set_yscale("log")
            ax.set_xlabel("filter selectivity, share of products that pass (log)")
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel(label)
        axes[0].legend(fontsize=8)
        if name == "latency" and any(r.index == "qdrant" for r in results):
            fig.text(0.5, 0.005, QDRANT_NOTE, ha="center", fontsize=7)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        path = out_dir / f"{name}_vs_selectivity.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_scaling(results: list[Result], out_dir: Path) -> list[Path]:
    """p50 latency, build time and memory against dataset size, one line per index."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_index: dict[str, list[Result]] = defaultdict(list)
    for r in results:
        by_index[r.index].append(r)
    panels = (
        ("p50_ms", "p50 latency, ms (log)", True),
        ("build_s", "build time, s (log)", True),
        ("index_mb", "index size, MB (log)", True),
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (metric, label, log) in zip(axes, panels, strict=True):
        for index, points in by_index.items():
            points.sort(key=lambda r: r.n)
            values = [getattr(p, metric) for p in points]
            if any(v is None for v in values):
                continue
            ax.plot([p.n for p in points], values, "o-", color=_color(index), label=index)
        ax.set_xscale("log")
        if log:
            ax.set_yscale("log")
        ax.set_xlabel("number of indexed products (log)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    note = QDRANT_NOTE + ". Index size is not available for qdrant."
    if any(r.index == "qdrant" for r in results):
        fig.text(0.5, 0.005, note, ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = out_dir / "scaling.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return [path]
