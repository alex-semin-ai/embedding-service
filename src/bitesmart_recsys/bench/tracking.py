"""Optional result storage, Parquet files and MLflow experiment tracking.

Both need extra packages (pyarrow for Parquet, mlflow for tracking). They are imported only when
used, so the server and the plain benchmark work without them.
"""

from __future__ import annotations

import ast
import hashlib
import logging
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .runner import Result

logger = logging.getLogger(__name__)

METRIC_FIELDS = ("recall_at_k", "p50_ms", "p95_ms", "p99_ms", "qps", "index_mb", "build_s")


def write_parquet(results: list[Result], path: Path) -> Path | None:
    """Write the result rows to a Parquet file. Returns None when pyarrow is not installed."""
    if not results:
        return None
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        logger.warning("pyarrow is not installed, skipping %s (uv sync --extra report)", path.name)
        return None
    table = pa.Table.from_pylist([r.as_dict() for r in results])
    pq.write_table(table, path)
    return path


# connection and storage details, they say nothing about the index setting
NOISE_KEYS = ("url", "collection", "recreate", "on_disk_payload", "payload_schema", "segments")


def parse_params(text: object) -> dict[str, Any]:
    """Parse a params cell like "{'m': 16}" into a dict. Unknown formats give an empty dict."""
    try:
        value = ast.literal_eval(str(text))
    except (ValueError, SyntaxError):
        return {}
    return value if isinstance(value, dict) else {}


def setting_key(row: Mapping[str, Any]) -> str:
    """Short, readable key of one benchmark row, unique per index, params, filter and size."""
    build = {k: v for k, v in parse_params(row["build_params"]).items() if k not in NOISE_KEYS}
    parts = [str(row["index"])]
    parts += [f"{k}={v}" for k, v in build.items()]
    parts += [f"{k}={v}" for k, v in parse_params(row["search_params"]).items()]
    parts += [str(row["filter"]), f"n={int(row['n'])}"]
    raw = ".".join(parts)
    # MLflow allows letters, digits and _ - . space / only, and no "//" or "./" path tricks
    name = "".join(c if c.isalnum() or c in "_-.=" else "_" for c in raw).replace("=", "_")
    if len(name) > 200:  # MLflow limit is 250 with the metric field appended
        digest = hashlib.sha1(name.encode()).hexdigest()[:8]
        name = f"{name[:190]}.{digest}"
    return name


def log_to_mlflow(
    results: Iterable[Result],
    run_name: str,
    experiment: str = "bitesmart-recsys",
    params: Mapping[str, Any] | None = None,
    artifacts: Iterable[Path] = (),
) -> bool:
    """Log one benchmark run to MLflow. Returns False when mlflow is not installed.

    The tracking server comes from MLFLOW_TRACKING_URI (a local ./mlruns folder by default).
    """
    try:
        import mlflow
    except ImportError:
        logger.warning("mlflow is not installed, skipping tracking (uv sync --extra tracking)")
        return False
    mlflow.set_experiment(experiment)
    # nested, so a run started by the caller (or MLFLOW_RUN_ID) is not overwritten
    with mlflow.start_run(run_name=run_name, nested=mlflow.active_run() is not None):
        if params:
            mlflow.log_params({k: str(v) for k, v in params.items()})
        for r in results:
            row = r.as_dict()
            for field in METRIC_FIELDS:
                value = row.get(field)
                if isinstance(value, int | float):
                    mlflow.log_metric(f"{setting_key(row)}.{field}", float(value))
        for path in artifacts:
            if path.exists():
                mlflow.log_artifact(str(path))
    return True
