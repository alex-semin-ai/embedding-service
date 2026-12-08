"""Check that saved vectors come from the model that is configured now.

Vectors computed by one model are meaningless next to a query vector from another model. The
check stores one embedded sentence (the probe) in `probe.json` next to `vectors.npy`. At start
the server embeds the same sentence with the model it is configured to use and compares.
The int8 and fp32 files of one model score about 0.996, a different model scores far lower.

The probe is a small new file. The vectors themselves are never touched or recomputed.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from .base import Embedder, Matrix, l2_normalize

logger = logging.getLogger(__name__)

PROBE_TEXT = "passage: Greek yogurt with honey, 150 g"
MIN_COSINE = 0.98


def probe_path(vectors_path: str | Path) -> Path:
    return Path(vectors_path).with_name("probe.json")


def write_probe(vectors_path: str | Path, embedder: Embedder) -> Path:
    """Embed the probe sentence and save it. Refuses to replace an existing probe."""
    path = probe_path(vectors_path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    vector = embedder.embed([PROBE_TEXT])[0]
    info: dict[str, Any] = {
        "text": PROBE_TEXT,
        "model": embedder.model_name,
        "dim": int(embedder.dim),
        "vector": [round(float(x), 6) for x in vector],
    }
    tmp = path.with_name(".probe.tmp.json")
    tmp.write_text(json.dumps(info), encoding="utf-8")
    os.replace(tmp, path)
    return path


def check_probe(
    vectors_path: str | Path, embedder: Embedder, min_cosine: float = MIN_COSINE
) -> float | None:
    """Compare the saved probe with a fresh one. Returns the cosine, or None without a probe.

    Raises ValueError when the vectors do not belong to the configured model.
    """
    path = probe_path(vectors_path)
    if not path.exists():
        logger.warning(
            "no probe.json next to the vectors, the model cannot be verified "
            "(run `bitesmart stamp-vectors` to add one)",
            extra={"vectors": str(vectors_path)},
        )
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    if int(saved["dim"]) != embedder.dim:
        raise ValueError(
            f"{vectors_path} was made by a {saved['dim']} dimensional model "
            f"({saved['model']}), the configured one has {embedder.dim}"
        )
    old = l2_normalize(np.array([saved["vector"]], dtype=np.float32))[0]
    new = embedder.embed([saved["text"]])[0]
    cosine = float(old @ new)
    if cosine < min_cosine:
        raise ValueError(
            f"{vectors_path} does not match the configured model. The probe sentence gives cosine "
            f"{cosine:.3f} (needs {min_cosine}). The vectors were made by {saved['model']}. "
            "Use that model, or embed the catalog again with the new one."
        )
    logger.info("saved vectors match the model", extra={"probe_cosine": round(cosine, 4)})
    return cosine


def mean_cosine(saved: Matrix, fresh: Matrix) -> float:
    """Mean row-wise cosine of two matrices of normalised vectors."""
    return float(np.mean(np.sum(saved * fresh, axis=1)))
