"""Embed many texts in resumable shards. Existing files are never overwritten or deleted.

Each shard of `shard_size` texts is written once as `part_00000.npy` (float32, L2 normalised).
A stopped run continues from the first missing shard. When all shards exist they can be merged
into one memory-mappable `vectors.npy`. `meta.json` is created once at the start, and
`manifest.json` once at the end, so no file is ever replaced.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .base import Embedder, Matrix

logger = logging.getLogger(__name__)


def embed_texts(
    embedder: Embedder,
    texts: Sequence[str],
    batch_size: int = 64,
    progress: Callable[[int, int], None] | None = None,
) -> Matrix:
    """Embed texts in length-sorted batches (less padding), returning rows in input order."""
    n = len(texts)
    out = np.zeros((n, embedder.dim), dtype=np.float32)
    order = np.argsort([len(t) for t in texts], kind="stable")
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        out[idx] = embedder.embed([texts[i] for i in idx])
        if progress:
            progress(min(start + batch_size, n), n)
    return out


def _write_new(path: Path, writer: Callable[[Path], object]) -> None:
    """Write through a temporary file and rename, refusing to replace an existing file."""
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")  # np.save needs the .npy suffix
    if tmp.exists():  # a crash left it behind, keep it under another name and carry on
        stale = tmp.with_name(f"{tmp.name}.stale-{time.strftime('%Y%m%d%H%M%S')}")
        os.rename(tmp, stale)
        logger.warning(
            "moved a leftover temp file aside", extra={"from": str(tmp), "to": str(stale)}
        )
    writer(tmp)
    os.rename(tmp, path)


def _shard_path(out_dir: Path, index: int) -> Path:
    return out_dir / f"part_{index:05d}.npy"


def embed_to_shards(
    embedder: Embedder,
    texts: Sequence[str],
    out_dir: str | Path,
    shard_size: int = 5000,
    batch_size: int = 64,
    meta: dict[str, Any] | None = None,
    progress: Callable[[str], None] | None = None,
) -> int:
    """Embed `texts` into shards under `out_dir`. Returns the number of shards computed now."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    description: dict[str, Any] = {
        "model": embedder.model_name,
        "dim": embedder.dim,
        "rows": len(texts),
        "shard_size": shard_size,
        "text_sha256": hashlib.sha256("\n".join(texts).encode()).hexdigest(),
        "onnx_file": getattr(embedder, "onnx_file", None),
        **(meta or {}),
    }
    meta_path = out / "meta.json"
    if meta_path.exists():
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        for key in description:  # every key identifies the vectors, so all must match
            if previous.get(key) != description[key]:
                raise ValueError(f"{meta_path} was made with a different {key}, use a new folder")
    else:
        _write_new(
            meta_path, lambda p: p.write_text(json.dumps(description, indent=2), encoding="utf-8")
        )

    say = progress or (lambda _m: None)
    shards = (len(texts) + shard_size - 1) // shard_size
    computed = 0
    for i in range(shards):
        path = _shard_path(out, i)
        rows = min(shard_size, len(texts) - i * shard_size)
        if path.exists():
            existing = np.load(path, mmap_mode="r")
            if existing.shape != (rows, embedder.dim):
                raise ValueError(
                    f"{path} has shape {existing.shape}, expected {(rows, embedder.dim)}"
                )
            continue
        started = time.perf_counter()
        chunk = texts[i * shard_size : i * shard_size + rows]
        vectors = embed_texts(embedder, chunk, batch_size)
        _write_new(path, lambda p, v=vectors: np.save(p, v, allow_pickle=False))  # type: ignore[misc]
        computed += 1
        speed = rows / (time.perf_counter() - started)
        say(f"shard {i + 1}/{shards} done, {speed:.1f} texts/s")
        logger.info(
            "shard written", extra={"shard": i, "rows": rows, "texts_per_s": round(speed, 1)}
        )
    return computed


def merge_shards(out_dir: str | Path) -> Path:
    """Merge all shards into `vectors.npy` (once) and write `manifest.json` (once)."""
    out = Path(out_dir)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    rows, dim, shard_size = int(meta["rows"]), int(meta["dim"]), int(meta["shard_size"])
    shards = (rows + shard_size - 1) // shard_size
    missing = [i for i in range(shards) if not _shard_path(out, i).exists()]
    if missing:
        raise FileNotFoundError(f"missing shards {missing[:5]} in {out}")

    target = out / "vectors.npy"
    if not target.exists():

        def fill(tmp: Path) -> None:
            merged = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(rows, dim))
            for i in range(shards):
                part = np.load(_shard_path(out, i), mmap_mode="r")
                merged[i * shard_size : i * shard_size + len(part)] = part
            merged.flush()
            del merged

        _write_new(target, fill)

    manifest = out / "manifest.json"
    if not manifest.exists():
        digest = hashlib.sha256()
        with target.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
        info = {
            **meta,
            "shards": shards,
            "vectors_sha256": digest.hexdigest(),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        _write_new(manifest, lambda p: p.write_text(json.dumps(info, indent=2), encoding="utf-8"))
    return target
