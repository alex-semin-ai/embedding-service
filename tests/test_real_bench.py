from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from bitesmart_recsys.bench import real, to_markdown, write_report
from bitesmart_recsys.bench.combine import combine_runs
from bitesmart_recsys.bench.real import (
    RealData,
    describe_ladder,
    grid_specs,
    load_real_data,
    pick_operating_points,
    run_real_benchmark,
    selectivity_ladder,
)
from bitesmart_recsys.bench.runner import IndexSpec, Result, run_benchmark, tie_aware_recall
from bitesmart_recsys.cli import app
from bitesmart_recsys.indexes.filters import compute_mask
from bitesmart_recsys.recsys import generate_products, write_products


def make_files(tmp_path: Path, n: int = 150, dim: int = 16) -> tuple[Path, Path]:
    products = generate_products(n, seed=3)
    subset = tmp_path / "subset.jsonl"
    write_products(products, subset)
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(n, dim)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors_path = tmp_path / "vectors.npy"
    np.save(vectors_path, vectors)
    return vectors_path, subset


@pytest.fixture
def data(tmp_path: Path) -> RealData:
    vectors_path, subset = make_files(tmp_path)
    return load_real_data(vectors_path, subset, n_queries=20)


def result(
    index: str, build: str, search: str, recall: float, p50: float, flt: str = "none"
) -> Result:
    return Result(index, build, search, flt, 1.0, 100, 1.0, recall, p50, p50, p50, 100.0, 1.0, 1.0)


def test_load_real_data_holds_queries_out_of_the_corpus(data: RealData) -> None:
    assert data.n == 130
    assert data.queries.shape == (20, 16)
    assert all("bucket" in p for p in data.payloads)
    assert all(0 <= p["bucket"] < 10_000 for p in data.payloads)
    small, bigger = data.prefix(40), data.prefix(80)
    assert np.array_equal(small.vectors, bigger.vectors[:40])  # nested subsets
    assert small.payloads == bigger.payloads[:40]


def test_load_real_data_checks_lengths(tmp_path: Path) -> None:
    vectors_path, subset = make_files(tmp_path)
    np.save(tmp_path / "short.npy", np.load(vectors_path)[:10])
    with pytest.raises(ValueError, match="vectors but"):
        load_real_data(tmp_path / "short.npy", subset)


def test_selectivity_ladder_hits_its_targets() -> None:
    payloads = [
        {**p.to_payload(), "bucket": real._bucket(p.id)} for p in generate_products(3000, 1)
    ]
    ladder = selectivity_ladder(payloads, targets=(0.5, 0.1, 0.01))
    assert list(ladder) == [
        "none",
        "random_50pct",
        "random_10pct",
        "random_1pct",
        "category_50pct",
        "category_10pct",
        "category_1pct",
    ]
    for name, target in (("random_50pct", 0.5), ("random_10pct", 0.1), ("random_1pct", 0.01)):
        share = float(compute_mask(payloads, ladder[name]).mean())  # type: ignore[arg-type]
        assert share == pytest.approx(target, rel=0.3)
    # a category share is as close as the data allows, and the filter is never empty
    for name in ("category_50pct", "category_10pct", "category_1pct"):
        assert compute_mask(payloads, ladder[name]).any()  # type: ignore[arg-type]
    descriptions = describe_ladder(ladder)
    assert descriptions["none"] == "no filter"
    assert "categories_hierarchy" in descriptions["category_10pct"]


def test_grid_specs() -> None:
    faiss = grid_specs(["faiss"], None, "run1")
    assert [s.name for s in faiss] == ["numpy_exact", "faiss_flat"] + ["faiss_hnsw"] * 3 + [
        "faiss_ivf"
    ] * 3
    assert {s.build["m"] for s in faiss if s.name == "faiss_hnsw"} == {16, 32, 64}
    assert len(grid_specs(["hnswlib"], None, "run1")) == 3
    qdrant = grid_specs(["qdrant"], "http://localhost:6333", "run1")
    collections = [s.build["collection"] for s in qdrant]
    assert len(set(collections)) == len(collections) == 2  # unique, so nothing is ever dropped
    assert all(s.build["recreate"] is False for s in qdrant)
    assert all(
        s.build["payload_schema"]["bucket"] == "integer" for s in qdrant
    )  # indexed filter field
    with pytest.raises(ValueError, match="server url"):
        grid_specs(["qdrant"], None, "run1")


def test_pick_operating_points_prefers_fast_settings_above_the_recall_target() -> None:
    rows = [
        result("faiss_hnsw", "{'m': 16}", "{'ef_search': 16}", 0.80, 0.2),
        result("faiss_hnsw", "{'m': 32}", "{'ef_search': 64}", 0.97, 0.5),
        result("faiss_hnsw", "{'m': 32}", "{'ef_search': 256}", 0.99, 1.5),
        result("faiss_ivf", "{'nlist': 256}", "{'nprobe': 1}", 0.30, 0.1),
        result("faiss_ivf", "{'nlist': 256}", "{'nprobe': 4}", 0.60, 0.2),  # target never reached
        result("faiss_flat", "{}", "{}", 1.0, 3.0),
        result("faiss_hnsw", "{'m': 32}", "{'ef_search': 64}", 0.10, 0.1, flt="random_1pct"),
    ]
    by_name = {s.name: s for s in pick_operating_points(rows, "r", "op")}
    assert by_name["faiss_hnsw"].build == {"m": 32}
    assert by_name["faiss_hnsw"].sweep == [{"ef_search": 64}]
    assert by_name["faiss_ivf"].sweep == [{"nprobe": 4}]  # best recall when nothing reaches 0.95
    assert by_name["faiss_flat"].build == {}


def test_pick_operating_points_names_qdrant_collections_uniquely() -> None:
    row = result("qdrant", "{'url': 'http://q:6333', 'm': 16}", "{'hnsw_ef': 64}", 1.0, 5.0)
    first = pick_operating_points([row], "r", "f3")[0]
    second = pick_operating_points([row], "r", "f2_10000")[0]
    assert first.build["collection"] != second.build["collection"]
    assert "payload_schema" in first.build


def quick_benchmark(monkeypatch: pytest.MonkeyPatch) -> None:
    """Small grid and no subprocess memory measurement, so the test stays fast."""
    monkeypatch.setattr(
        real,
        "grid_specs",
        lambda *_a, **_k: [
            IndexSpec("numpy_exact"),
            IndexSpec("faiss_flat"),
            IndexSpec(
                "faiss_hnsw",
                {"m": 8, "ef_construction": 40},
                [{"ef_search": 16}, {"ef_search": 64}],
            ),
        ],
    )

    def fast(*args: Any, **kwargs: Any) -> list[Result]:
        kwargs["measure_memory"] = False
        return run_benchmark(*args, **kwargs)

    monkeypatch.setattr(real, "run_benchmark", fast)


def test_run_real_benchmark_writes_every_stage(
    data: RealData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    quick_benchmark(monkeypatch)
    out = tmp_path / "run"
    stages = run_real_benchmark(data, ["faiss"], out, sizes=(40, 80))
    assert set(stages) == {"f1_recall_latency", "f3_filters", "f2_scaling"}
    for folder in ("f1_recall_latency", "f3_filters", "f2_scaling"):
        assert (out / folder / "report.md").exists()
        assert (out / folder / "results.csv").exists()
    assert {r.n for r in stages["f2_scaling"]} == {40, 80, 130}
    assert {r.filter for r in stages["f3_filters"]} >= {"none", "random_50pct", "category_10pct"}
    assert (out / "operating_points.json").exists()
    assert (out / "filters.json").exists()
    assert all(r.p99_ms >= r.p95_ms >= r.p50_ms for r in stages["f1_recall_latency"])
    with pytest.raises(FileExistsError):  # a finished run is never reused or overwritten
        run_real_benchmark(data, ["faiss"], out, sizes=(40,))


def test_plots_are_written(data: RealData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("matplotlib")
    quick_benchmark(monkeypatch)
    out = tmp_path / "run"
    run_real_benchmark(data, ["faiss"], out, sizes=(40,))
    assert (out / "f3_filters" / "recall_vs_selectivity.png").exists()
    assert (out / "f3_filters" / "latency_vs_selectivity.png").exists()
    assert (out / "f2_scaling" / "scaling.png").exists()
    assert list((out / "f1_recall_latency").glob("*.png"))


def test_cli_real_bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    quick_benchmark(monkeypatch)
    vectors_path, subset = make_files(tmp_path)
    out = tmp_path / "cli_run"
    result_ = CliRunner().invoke(
        app,
        [
            "real-bench",
            "--vectors",
            str(vectors_path),
            "--subset",
            str(subset),
            "--queries",
            "20",
            "--sizes",
            "40",
            "--out-dir",
            str(out),
        ],
    )
    assert result_.exit_code == 0, result_.output
    assert "f1_recall_latency" in result_.output
    again = CliRunner().invoke(
        app,
        [
            "real-bench",
            "--vectors",
            str(vectors_path),
            "--subset",
            str(subset),
            "--queries",
            "20",
            "--sizes",
            "40",
            "--out-dir",
            str(out),
        ],
    )
    assert again.exit_code == 1  # refuses to reuse the folder


# ---- regression tests for review 2
def test_grid_specs_rejects_unknown_or_empty_index_names() -> None:
    for bad in (["fais"], []):
        with pytest.raises(ValueError, match="indexes must be"):
            grid_specs(bad, None, "r")


def test_describe_ladder_reports_real_shares(data: RealData) -> None:
    ladder = selectivity_ladder(data.payloads, targets=(0.5,))
    text = describe_ladder(ladder, data.payloads)
    assert "passes" in text["random_50pct"]
    assert "%" in text["category_50pct"]


def test_corpus_is_loaded_into_ram_not_a_lazy_memmap(data: RealData) -> None:
    assert not isinstance(data.vectors, np.memmap)
    assert not isinstance(data.queries, np.memmap)
    assert not isinstance(data.prefix(40).vectors, np.memmap)


def test_markdown_table_shows_build_params() -> None:
    rows = [
        result("faiss_hnsw", "{'m': 16}", "{'ef_search': 64}", 0.9, 0.2),
        result("faiss_hnsw", "{'m': 64}", "{'ef_search': 64}", 0.99, 0.6),
    ]
    text = to_markdown(rows)
    assert "build params" in text
    assert "{'m': 16}" in text
    assert "{'m': 64}" in text


def test_plot_labels_separate_builds() -> None:
    pytest.importorskip("matplotlib")
    from bitesmart_recsys.bench.plots import _build_label

    assert _build_label(result("faiss_hnsw", "{'m': 32, 'ef_construction': 200}", "{}", 1, 1)) == (
        "faiss_hnsw m=32"
    )
    assert _build_label(result("faiss_ivf", "{'nlist': 256}", "{}", 1, 1)) == "faiss_ivf nlist=256"
    assert _build_label(result("faiss_flat", "{}", "{}", 1, 1)) == "faiss_flat"


def test_partial_results_are_written_as_rows_finish(
    data: RealData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    quick_benchmark(monkeypatch)
    out = tmp_path / "run"
    stages = run_real_benchmark(data, ["faiss"], out, sizes=(40,))
    lines = (out / "partial_f1.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(stages["f1_recall_latency"])
    assert json.loads(lines[0])["index"] == "numpy_exact"
    assert (out / "partial_f3.jsonl").exists()
    assert (out / "partial_f2.jsonl").exists()


# ---- tie aware recall
def tie_case() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Docs 0 and 1 are identical and best, doc 2 is worse, doc 3 is unrelated."""
    docs = np.array([[1, 0], [1, 0], [0.6, 0.8], [0, 1]], dtype=np.float32)
    query = np.array([[1, 0]], dtype=np.float32)
    return docs, query, docs @ query[0]


def test_tie_aware_recall_accepts_an_identical_product() -> None:
    docs, query, scores = tie_case()
    truth_ids = np.array([[0, 2]])  # exact search happened to pick doc 0 first
    truth_scores = np.array([[scores[0], scores[2]]], dtype=np.float32)
    # doc 1 is identical to doc 0 and doc 2 is the second exact result
    assert tie_aware_recall(np.array([[1, 2]]), truth_ids, truth_scores, query, docs) == 1.0
    # one good result, one clearly worse than the last exact result
    assert tie_aware_recall(np.array([[0, 3]]), truth_ids, truth_scores, query, docs) == 0.5


def test_tie_aware_recall_rejects_filter_violations_and_handles_padding() -> None:
    docs, query, scores = tie_case()
    truth_ids = np.array([[0, -1]])  # only one product passes the filter
    truth_scores = np.array([[scores[0], -np.inf]], dtype=np.float32)
    allowed = np.array([True, False, False, False])
    assert (
        tie_aware_recall(np.array([[0, -1]]), truth_ids, truth_scores, query, docs, allowed) == 1.0
    )
    # doc 1 ties with doc 0 but is filtered out, so a backend that returns it is wrong
    assert (
        tie_aware_recall(np.array([[1, -1]]), truth_ids, truth_scores, query, docs, allowed) == 0.0
    )
    empty = np.array([[-1, -1]])
    assert np.isnan(
        tie_aware_recall(empty, empty, np.full((1, 2), -np.inf, np.float32), query, docs)
    )


def test_an_exact_search_scores_one_even_with_duplicate_vectors() -> None:
    rng = np.random.default_rng(1)
    base = rng.normal(size=(30, 8)).astype(np.float32)
    vectors = np.concatenate([base, base[:10], base[:10]])  # many exact duplicates
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    payloads: list[dict[str, Any]] = [{"id": str(i)} for i in range(len(vectors))]
    data_ = real.BenchData(vectors=vectors, payloads=payloads, queries=vectors[:12].copy())
    rows = run_benchmark(
        data_,
        [IndexSpec("numpy_exact"), IndexSpec("faiss_flat")],
        {"none": None},
        measure_memory=False,
    )
    assert [r.recall_at_k for r in rows] == [1.0, 1.0]


def test_real_qdrant_specs_keep_payloads_on_disk() -> None:
    specs = grid_specs(["qdrant"], "http://localhost:6333", "run")
    assert all(s.build["on_disk_payload"] is True for s in specs)


def make_run(root: Path, name: str, index: str) -> Path:
    run = root / name
    run.mkdir()
    for stage in ("f1_recall_latency", "f3_filters", "f2_scaling"):
        rows = [result(index, "{'m': 16}", "{'ef_search': 16}", 0.9, 0.2)]
        write_report(rows, run / stage)
    return run


def test_combine_runs_merges_stages_and_never_reuses_a_folder(tmp_path: Path) -> None:
    a, b = make_run(tmp_path, "a", "faiss_hnsw"), make_run(tmp_path, "b", "qdrant")
    out = tmp_path / "combined"
    combined = combine_runs([a, b], out)
    assert {r.index for r in combined["f1_recall_latency"]} == {"faiss_hnsw", "qdrant"}
    assert (out / "f1_recall_latency" / "report.md").exists()
    assert (out / "f2_scaling" / "results.csv").exists()
    with pytest.raises(FileExistsError):
        combine_runs([a, b], out)
    with pytest.raises(FileNotFoundError):
        combine_runs([tmp_path / "missing"], tmp_path / "other")


def test_cli_combine_bench(tmp_path: Path) -> None:
    a, b = make_run(tmp_path, "a", "faiss_hnsw"), make_run(tmp_path, "b", "hnswlib")
    out = tmp_path / "cli_combined"
    done = CliRunner().invoke(
        app, ["combine-bench", "--run", str(a), "--run", str(b), "--out-dir", str(out)]
    )
    assert done.exit_code == 0, done.output
    assert "f1_recall_latency 2 rows" in done.output
    again = CliRunner().invoke(app, ["combine-bench", "--run", str(a), "--out-dir", str(out)])
    assert again.exit_code == 1


# ---- regression tests for review 3
def test_sizes_must_be_smaller_than_the_corpus(data: RealData, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sizes must be between"):
        run_real_benchmark(data, ["faiss"], tmp_path / "bad", sizes=(data.n,))
    with pytest.raises(ValueError, match="sizes must be between"):
        run_real_benchmark(data, ["faiss"], tmp_path / "bad2", sizes=(0,))
    assert not (tmp_path / "bad").exists()  # nothing is created for invalid input


def test_every_run_records_the_machine_it_ran_on(
    data: RealData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    quick_benchmark(monkeypatch)
    out = tmp_path / "run"
    run_real_benchmark(data, ["faiss"], out, sizes=(40,))
    info = json.loads((out / "environment.json").read_text(encoding="utf-8"))
    assert info["cpu_count"] >= 1
    assert info["ram_gb"] > 0
    assert "faiss-cpu" in info["libraries"]
    assert info == real.environment_info() | {"ram_gb": info["ram_gb"]}


def test_cli_real_bench_checks_the_target_before_loading_data(tmp_path: Path) -> None:
    existing = tmp_path / "taken"
    existing.mkdir()
    result_ = CliRunner().invoke(
        app,
        [
            "real-bench",
            "--vectors",
            str(tmp_path / "does_not_exist.npy"),  # would fail loudly if it were read first
            "--out-dir",
            str(existing),
        ],
    )
    assert result_.exit_code == 1
    assert "already exists" in result_.output


def test_every_benchmarked_index_has_its_own_plot_colour() -> None:
    from bitesmart_recsys.bench.plots import INDEX_COLORS

    names = {s.name for s in real.grid_specs(["faiss", "hnswlib", "qdrant"], "http://q:6333", "r")}
    assert names <= set(INDEX_COLORS)
    assert len(set(INDEX_COLORS.values())) == len(INDEX_COLORS)  # no two indexes share a colour
