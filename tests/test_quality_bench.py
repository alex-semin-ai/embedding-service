from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from bitesmart_recsys.bench.quality_bench import (
    _rank,
    ids_digest,
    load_quality_tasks,
    quality_specs,
    run_quality_benchmark,
    save_quality_tasks,
)
from bitesmart_recsys.bench.runner import IndexSpec
from bitesmart_recsys.cli import app
from bitesmart_recsys.data.off import normalize_code, write_pairs
from bitesmart_recsys.embedding import HashEmbedder
from bitesmart_recsys.indexes import create_index
from bitesmart_recsys.recsys import Product, generate_products, write_products

DIM = 64


@pytest.fixture(scope="module")
def products() -> list[Product]:
    # unique names, so no two products share a vector and the order of results is not a coin toss
    return [
        p.model_copy(update={"product_name": f"{p.product_name} item{i}"})
        for i, p in enumerate(generate_products(300, seed=5))
    ]


@pytest.fixture(scope="module")
def pairs(products: list[Product]) -> list[tuple[str, str, int]]:
    ids = [normalize_code(p.id) for p in products]
    # every tenth product is a source with a best, a good and a bad alternative
    return [
        (ids[i], ids[i + j], grade)
        for i in range(0, 200, 10)
        for j, grade in ((1, 3), (2, 1), (3, 0))
    ]


@pytest.fixture(scope="module")
def embedder() -> HashEmbedder:
    return HashEmbedder(dim=DIM)


@pytest.fixture(scope="module")
def corpus(products: list[Product], embedder: HashEmbedder) -> np.ndarray:
    return embedder.embed(["passage: " + p.product_name for p in products])


def test_tasks_round_trip_and_are_checked(
    products: list[Product],
    pairs: list[tuple[str, str, int]],
    embedder: HashEmbedder,
    tmp_path: Path,
) -> None:
    out = save_quality_tasks(products, pairs, embedder, tmp_path / "tasks", n_name_queries=50)
    meta = json.loads((out / "tasks.json").read_text(encoding="utf-8"))
    assert meta["corpus"] == 300
    assert meta["task_a_queries"] == 50
    assert meta["task_b_queries"] == 20  # the sources that have a strong alternative
    ids = [p.id for p in products]
    name_task, vectors, sub_task = load_quality_tasks(out, 300, ids)
    assert vectors.shape == (50, DIM)
    assert len(name_task.rows) == len(name_task.texts) == len(name_task.relevant) == 50
    assert all(row in rel for row, rel in zip(name_task.rows, name_task.relevant, strict=True))
    assert sub_task.min_grade == 2
    assert all(any(g >= 2 for g in rel.values()) for rel in sub_task.relevant)
    with pytest.raises(ValueError, match="corpus has 299"):
        load_quality_tasks(out, 299)
    with pytest.raises(ValueError, match="ids differ"):
        load_quality_tasks(out, 300, ids[::-1])
    with pytest.raises(FileExistsError):  # a finished folder is never reused
        save_quality_tasks(products, pairs, embedder, out)


def test_a_query_never_finds_itself_in_task_b(corpus: np.ndarray) -> None:
    index = create_index("numpy_exact")
    index.build(corpus, [{} for _ in corpus])
    rows = [3, 40, 150]
    ranked = _rank(index, corpus[rows], rows)
    assert ranked.shape == (3, 10)
    assert all(r not in ranked[i] for i, r in enumerate(rows))
    plain = _rank(index, corpus[rows], None)
    assert [int(plain[i, 0]) for i in range(3)] == rows  # without exclusion each finds itself


def test_exact_and_flat_agree_and_files_are_written(
    products: list[Product],
    pairs: list[tuple[str, str, int]],
    embedder: HashEmbedder,
    corpus: np.ndarray,
    tmp_path: Path,
) -> None:
    tasks = save_quality_tasks(products, pairs, embedder, tmp_path / "tasks", n_name_queries=60)
    name_task, name_vectors, sub_task = load_quality_tasks(tasks, len(corpus))
    specs = [
        IndexSpec("numpy_exact"),
        IndexSpec("faiss_flat"),
        IndexSpec("faiss_hnsw", {"m": 8, "ef_construction": 40}, [{"ef_search": 64}]),
    ]
    out = tmp_path / "run"
    rows = run_quality_benchmark(corpus, name_task, name_vectors, sub_task, specs, out)
    assert [r["index"] for r in rows] == ["numpy_exact", "faiss_flat", "faiss_hnsw"]
    exact, flat = rows[0], rows[1]
    for key in ("A_mrr@10", "A_hit@10", "B_mrr@10", "B_recall@10", "B_ndcg@10"):
        # two exact searches can order equal scores differently, so allow a tiny difference
        assert exact[key] == pytest.approx(flat[key], abs=0.03)
    assert exact["A_hit@10"] > 0.7  # a hash embedder still finds most lightly misspelled names
    assert exact["task_b_queries"] == 20
    for name in ("results.csv", "results.json", "report.md", "partial.jsonl"):
        assert (out / name).exists()
    assert "Exact search reference" in (out / "report.md").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_quality_benchmark(corpus, name_task, name_vectors, sub_task, specs, out)


def test_quality_specs() -> None:
    specs = quality_specs(["faiss", "hnswlib", "qdrant"], "http://q:6333", "run1")
    assert [s.name for s in specs] == [
        "numpy_exact",
        "faiss_hnsw",
        "faiss_ivf",
        "hnswlib",
        "qdrant",
    ]
    qdrant = specs[-1]
    assert qdrant.build["collection"] == "quality_run1"
    assert qdrant.build["recreate"] is False
    assert [s.name for s in quality_specs(["faiss"], None, "r")] == [
        "numpy_exact",
        "faiss_hnsw",
        "faiss_ivf",
    ]
    with pytest.raises(ValueError, match="needs a server url"):
        quality_specs(["qdrant"], None, "r")
    with pytest.raises(ValueError, match="non-empty list"):
        quality_specs([], None, "r")
    with pytest.raises(ValueError, match="non-empty list"):
        quality_specs(["nope"], None, "r")


def test_ids_digest_depends_on_order() -> None:
    assert ids_digest(["a", "b"]) != ids_digest(["b", "a"])
    assert ids_digest(["a", "b"]) == ids_digest(["a", "b"])


def test_cli_builds_tasks_and_runs_the_comparison(
    products: list[Product],
    pairs: list[tuple[str, str, int]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    subset = tmp_path / "subset.jsonl"
    write_products(products, subset)
    pairs_path = tmp_path / "pairs.jsonl"
    write_pairs(pairs, pairs_path)
    tasks = tmp_path / "tasks"
    built = CliRunner().invoke(
        app,
        [
            "build-quality-task",
            "--subset",
            str(subset),
            "--pairs",
            str(pairs_path),
            "--out-dir",
            str(tasks),
            "--queries",
            "40",
            "--embedder",
            "hash",
        ],
    )
    assert built.exit_code == 0, built.output
    assert (tasks / "task_a_vectors.npy").exists()
    again = CliRunner().invoke(app, ["build-quality-task", "--out-dir", str(tasks)])
    assert again.exit_code == 1  # refuses to reuse the folder

    dim = int(np.load(tasks / "task_a_vectors.npy").shape[1])
    corpus = HashEmbedder(dim=dim).embed(["passage: " + p.product_name for p in products])
    vectors_path = tmp_path / "vectors.npy"
    np.save(vectors_path, corpus)
    ids_path = tmp_path / "ids.json"
    ids_path.write_text(json.dumps([p.id for p in products]), encoding="utf-8")
    out = tmp_path / "quality_run"
    ran = CliRunner().invoke(
        app,
        [
            "quality-bench",
            "--vectors",
            str(vectors_path),
            "--tasks",
            str(tasks),
            "--ids",
            str(ids_path),
            "--out-dir",
            str(out),
        ],
    )
    assert ran.exit_code == 0, ran.output
    assert (out / "report.md").exists()
    rows = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert {r["index"] for r in rows} >= {"numpy_exact", "faiss_hnsw", "faiss_ivf"}
    taken = CliRunner().invoke(
        app,
        [
            "quality-bench",
            "--vectors",
            str(vectors_path),
            "--tasks",
            str(tasks),
            "--out-dir",
            str(out),
        ],
    )
    assert taken.exit_code == 1  # an existing output folder stops the run before any work
