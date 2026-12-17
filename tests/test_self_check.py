"""The self-retrieval check."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bitesmart_recsys.bench.self_check import (
    default_specs,
    duplicate_counts,
    self_check,
    write_self_check,
)


def corpus_with_twins() -> np.ndarray:
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(60, 16)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors[11] = vectors[10]  # rows 10 and 11 are twins
    return vectors


def test_duplicate_counts_find_the_twins() -> None:
    counts = duplicate_counts(corpus_with_twins(), np.array([3, 10, 11]))
    assert counts.tolist() == [0, 1, 1]


def test_exact_indexes_find_themselves_unless_a_twin_ties(tmp_path: Path) -> None:
    vectors = corpus_with_twins()
    specs = [s for s in default_specs() if s.name in {"numpy_exact", "faiss_flat"}]
    results, summary = self_check(vectors, specs, n_queries=60)
    assert summary["queries_with_twin"] == 2
    for row in results:
        assert row["hit1_tie_aware"] == 1.0
        assert row["in_top10"] == 1.0
        assert row["hit1_strict_no_twin"] == 1.0
    out = write_self_check(tmp_path / "run", results, summary)
    assert (out / "results.csv").exists() and (out / "summary.json").exists()
