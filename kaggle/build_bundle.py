"""Build the folder that you upload to Kaggle as a dataset.

It only copies. Nothing is deleted or overwritten, and an existing target folder stops it.
The folder holds the code, the 100K product subset, the embeddings, a hash list, the runner
script and a ready notebook.

    uv run python kaggle/build_bundle.py --owner YOUR_KAGGLE_NAME \
        --subset D:/.../off_100k.jsonl --vectors-dir data/real/emb_E2 --variant E2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CODE_FILES = ("pyproject.toml", "README.md")
SLUG = "bitesmart-recsys-bundle"
TITLE = "BiteSmart RecSys bundle"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def count_lines(path: Path) -> int:
    with path.open("rb") as fh:
        return sum(1 for line in fh if line.strip())


def notebook_json(extra_args: str = "") -> dict[str, object]:
    """A notebook with three cells. The runner script does the work."""

    def cell(source: str) -> dict[str, object]:
        return {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": source.splitlines(keepends=True),
        }

    return {
        "cells": [
            cell(
                "# 1. Check the machine. Settings > Internet must be ON, accelerator can be None.\n"
                "import os, shutil\n"
                "free = shutil.disk_usage('/kaggle/working').free // 2**30\n"
                "print('cpus', os.cpu_count(), 'free disk GB', free)\n"
            ),
            cell(
                "# 2. Run everything. It takes a while, so use Save Version > Save & Run All.\n"
                "import glob\n"
                "script = glob.glob('/kaggle/input/**/run_on_kaggle.py', recursive=True)[0]\n"
                f"!python {{script}}{extra_args}\n"
            ),
            cell(
                "# 3. The results are in /kaggle/working (a folder and a zip).\n"
                "!ls -la /kaggle/working\n"
            ),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_bundle(
    out_dir: Path,
    subset: Path,
    vectors_dir: Path,
    variant: str,
    owner: str,
    repo: Path = REPO,
    pairs: Path | None = None,
    quality_dir: Path | None = None,
) -> Path:
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"refusing to reuse {out}")
    vectors_path = vectors_dir / "vectors.npy"
    ids_path = vectors_dir / "ids.json"
    for needed in (subset, vectors_path, ids_path):
        if not needed.is_file():
            raise FileNotFoundError(needed)

    vectors = np.load(vectors_path, mmap_mode="r")
    rows = count_lines(subset)
    ids = json.loads(ids_path.read_text(encoding="utf-8"))
    if vectors.ndim != 2 or vectors.dtype != np.float32:
        raise ValueError(f"vectors must be a float32 matrix, got {vectors.dtype} {vectors.shape}")
    if not (len(vectors) == rows == len(ids)):
        raise ValueError(f"{len(vectors)} vectors, {rows} products and {len(ids)} ids must match")

    out.mkdir(parents=True)
    shutil.copytree(
        repo / "src",
        out / "code" / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".ruff_cache", ".mypy_cache"),
    )
    for name in CODE_FILES:
        shutil.copy2(repo / name, out / "code" / name)
    (out / "data").mkdir()
    shutil.copy2(subset, out / "data" / "off_100k.jsonl")
    manifest = subset.with_suffix(".manifest.json")
    if manifest.is_file():
        shutil.copy2(manifest, out / "data" / "off_100k.manifest.json")
    if pairs is not None:
        shutil.copy2(pairs, out / "data" / "pairs.jsonl")
    (out / "vectors").mkdir()
    shutil.copy2(vectors_path, out / "vectors" / "vectors.npy")
    shutil.copy2(ids_path, out / "vectors" / "ids.json")
    vector_manifest = vectors_dir / "manifest.json"
    if vector_manifest.is_file():
        shutil.copy2(vector_manifest, out / "vectors" / "manifest.json")
    shutil.copy2(HERE / "run_on_kaggle.py", out / "run_on_kaggle.py")
    if quality_dir is not None:
        for needed in ("tasks.json", "task_a.json", "task_b.json", "task_a_vectors.npy"):
            if not (quality_dir / needed).is_file():
                raise FileNotFoundError(quality_dir / needed)
        shutil.copytree(quality_dir, out / "quality")
        (out / "bitesmart_kaggle_quality.ipynb").write_text(
            json.dumps(notebook_json(" --mode quality"), indent=1), encoding="utf-8"
        )
    (out / "bitesmart_kaggle.ipynb").write_text(
        json.dumps(notebook_json(), indent=1), encoding="utf-8"
    )

    (out / "dataset-metadata.json").write_text(
        json.dumps(
            {"title": TITLE, "id": f"{owner}/{SLUG}", "licenses": [{"name": "other"}]}, indent=2
        ),
        encoding="utf-8",
    )
    (out / "BUNDLE.json").write_text(
        json.dumps(
            {
                "format": 1,
                "variant": variant,
                "rows": rows,
                "dim": int(vectors.shape[1]),
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    skip = {"MANIFEST.sha256", "dataset-metadata.json"}
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name not in skip)
    lines = [f"{sha256_of(p)}  {p.relative_to(out).as_posix()}" for p in files]
    (out / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--owner", required=True, help="your Kaggle user name")
    parser.add_argument("--subset", type=Path, default=Path("data/real/off_100k.jsonl"))
    parser.add_argument("--vectors-dir", type=Path, default=Path("data/real/emb_E2"))
    parser.add_argument("--variant", default="E2")
    parser.add_argument("--pairs", type=Path, help="also include the thesis pairs file")
    parser.add_argument(
        "--quality-dir", type=Path, help="folder from build-quality-task, for figure F5"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    out = args.out or Path("bench_out") / "kaggle" / f"bundle_{time.strftime('%Y%m%d_%H%M%S')}"
    built = build_bundle(
        out,
        args.subset,
        args.vectors_dir,
        args.variant,
        args.owner,
        pairs=args.pairs,
        quality_dir=args.quality_dir,
    )
    sys.stdout.write(f"bundle written to {built}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
