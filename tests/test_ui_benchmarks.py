from __future__ import annotations

from pathlib import Path

import pytest

from bitesmart_recsys.ui import benchmarks

HEADER = (
    "index,build_params,search_params,filter,selectivity,n,build_s,recall_at_k,p50_ms,p95_ms,"
    "p99_ms,qps,index_mb,build_rss_mb"
)
TAIL = "0.4,0.5,5000.0,12.0,1.0"


def hnsw(ef: int, flt: str, selectivity: float, recall: float, p50: float) -> str:
    build = "\"{'m': 16, 'ef_construction': 200}\""
    return (
        f"faiss_hnsw,{build},{{'ef_search': {ef}}},{flt},{selectivity},1000,2.0,"
        f"{recall},{p50},{TAIL}"
    )


ROWS = [
    "numpy_exact,{},{},none,1.0,1000,0.0,1.0,5.0,6.0,7.0,200.0,10.0,",
    hnsw(16, "none", 1.0, 0.90, 0.1),
    hnsw(64, "none", 1.0, 0.98, 0.3),
    hnsw(64, "random_10pct", 0.1, 0.7, 0.2),
    hnsw(64, "category_1pct", 0.01, 0.4, 0.2),
]


@pytest.fixture
def bench_root(tmp_path: Path) -> Path:
    for stage in ("recall", "filters", "scaling"):
        folder = tmp_path / benchmarks.STAGES[stage]
        folder.mkdir()
        (folder / "results.csv").write_text("\n".join([HEADER, *ROWS]) + "\n", encoding="utf-8")
    quality = tmp_path / benchmarks.STAGES["quality"]
    quality.mkdir()
    (quality / "results.csv").write_text(
        "index,build_params,search_params,A_mrr@10,A_recall@10,B_mrr@10,B_recall@10\n"
        "faiss_flat,{},{},0.5,0.7,0.4,0.6\n"
        "numpy_exact,{},{},0.6,0.8,0.5,0.7\n",
        encoding="utf-8",
    )
    return tmp_path


def test_load_stage_converts_numbers_and_empty_cells(bench_root: Path) -> None:
    rows = benchmarks.load_stage("recall", bench_root)
    assert len(rows) == 5
    assert rows[0]["recall_at_k"] == 1.0
    assert rows[0]["build_rss_mb"] is None
    assert rows[0]["index"] == "numpy_exact"


def test_load_stage_missing_folder_is_empty(tmp_path: Path) -> None:
    assert benchmarks.load_stage("recall", tmp_path) == []


def test_benchmark_dir_uses_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BITESMART_BENCH_DIR", "somewhere/else")
    assert benchmarks.benchmark_dir() == Path("somewhere/else")
    monkeypatch.delenv("BITESMART_BENCH_DIR")
    assert str(benchmarks.benchmark_dir()).replace("\\", "/") == benchmarks.DEFAULT_DIR


def test_recall_latency_keeps_unfiltered_rows_and_short_labels(bench_root: Path) -> None:
    points = benchmarks.recall_latency(benchmarks.load_stage("recall", bench_root))
    assert len(points) == 3
    assert points[1]["setting"] == "faiss_hnsw m=16 ef_construction=200 ef_search=16"
    assert points[0]["setting"] == "numpy_exact"


def test_best_per_index_picks_fastest_setting_above_threshold(bench_root: Path) -> None:
    points = benchmarks.recall_latency(benchmarks.load_stage("recall", bench_root))
    best = benchmarks.best_per_index(points, 0.95)
    assert [p["setting"] for p in best] == [
        "faiss_hnsw m=16 ef_construction=200 ef_search=64",
        "numpy_exact",
    ]
    assert benchmarks.best_per_index(points, 0.999)[0]["index"] == "numpy_exact"


def test_scaling_is_sorted_by_setting_then_size(bench_root: Path) -> None:
    points = benchmarks.scaling(benchmarks.load_stage("scaling", bench_root))
    keys = [(p["setting"], p["n"]) for p in points]
    assert keys == sorted(keys)


def test_filter_effect_separates_random_and_category(bench_root: Path) -> None:
    rows = benchmarks.load_stage("filters", bench_root)
    random_points = benchmarks.filter_effect(rows, "random")
    category_points = benchmarks.filter_effect(rows, "category")
    assert {p["selectivity %"] for p in random_points} == {100.0, 10.0}
    assert {p["selectivity %"] for p in category_points} == {100.0, 1.0}


def test_to_series_has_equal_length_columns() -> None:
    points = [{"a": 1, "b": 2, "c": "x"}, {"a": 3, "b": 4, "c": "y"}]
    series = benchmarks.to_series(points, "a", "b", "c")
    assert series == {"a": [1, 3], "b": [2, 4], "c": ["x", "y"]}


def test_quality_table_is_sorted_by_mrr(bench_root: Path) -> None:
    table = benchmarks.quality_table(benchmarks.load_stage("quality", bench_root))
    assert [t["setting"] for t in table] == ["numpy_exact", "faiss_flat"]
    assert table[0]["A MRR@10"] == 0.6


def test_label_leaves_out_the_qdrant_address() -> None:
    row = {
        "index": "qdrant",
        "build_params": "{'url': 'http://127.0.0.1:6333'}",
        "search_params": "{}",
    }
    assert benchmarks._label(row) == "qdrant"


def test_labels_keep_settings_apart_that_differ_only_in_build_params() -> None:
    def row(build: str) -> dict[str, str]:
        return {"index": "faiss_ivf", "build_params": build, "search_params": "{'nprobe': 8}"}

    assert benchmarks._label(row("{'nlist': 256}")) != benchmarks._label(row("{'nlist': 4096}"))


def test_best_per_index_skips_rows_with_missing_numbers() -> None:
    points = [
        {"index": "a", "setting": "a", "recall@10": None, "p50 ms": 1.0},
        {"index": "b", "setting": "b", "recall@10": 0.99, "p50 ms": None},
        {"index": "c", "setting": "c", "recall@10": 0.99, "p50 ms": 2.0},
    ]
    assert [p["index"] for p in benchmarks.best_per_index(points)] == ["c"]


def test_real_results_have_one_label_per_setting() -> None:
    rows = benchmarks.load_stage("recall", Path("docs/benchmarks/kaggle_20261122"))
    if not rows:
        pytest.skip("benchmark results are not in this checkout")
    points = benchmarks.recall_latency(rows)
    assert len({p["setting"] for p in points}) == len(points)
