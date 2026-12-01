"""Combine the results of separate benchmark runs into shared reports and figures.

The in-process indexes, hnswlib (inside a Linux container) and Qdrant (a server) run in
separate processes, so each run writes its own folder. This reads the `results.json` of each
stage from every run and writes one combined report and one set of plots into a new folder.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path

from .report import write_report
from .runner import Result

logger = logging.getLogger(__name__)

STAGES = ("f1_recall_latency", "f3_filters", "f2_scaling")


def load_stage(run_dirs: Sequence[Path], stage: str) -> list[Result]:
    rows: list[Result] = []
    for run in run_dirs:
        path = run / stage / "results.json"
        if path.exists():
            rows += [Result(**row) for row in json.loads(path.read_text(encoding="utf-8"))]
    return rows


def combine_runs(run_dirs: Sequence[str | Path], out_dir: str | Path) -> dict[str, list[Result]]:
    """Write combined reports and plots for every stage into the new folder `out_dir`."""
    runs = [Path(r) for r in run_dirs]
    missing = [str(r) for r in runs if not r.is_dir()]
    if missing:
        raise FileNotFoundError(f"run folders not found {missing}")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=False)
    combined = {stage: load_stage(runs, stage) for stage in STAGES}
    for stage, rows in combined.items():
        if rows:
            write_report(rows, root / stage)
    try:
        from .plots import plot_recall_latency, plot_scaling, plot_selectivity

        if combined["f1_recall_latency"]:
            plot_recall_latency(combined["f1_recall_latency"], root / "f1_recall_latency")
        if combined["f3_filters"]:
            plot_selectivity(combined["f3_filters"], root / "f3_filters")
        if combined["f2_scaling"]:
            plot_scaling(combined["f2_scaling"], root / "f2_scaling")
    except ImportError:
        logger.warning("matplotlib is not installed, plots skipped")
    return combined
