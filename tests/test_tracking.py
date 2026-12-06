from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from bitesmart_recsys.bench import Result, write_report
from bitesmart_recsys.bench.tracking import log_to_mlflow, setting_key, write_parquet
from bitesmart_recsys.cli import app


def make_result(
    index: str = "faiss_hnsw",
    recall: float = 0.97,
    n: int = 1000,
    build: str = "{'m': 16}",
) -> Result:
    return Result(
        index=index,
        build_params=build,
        search_params="{'ef': 32}",
        filter="none",
        selectivity=1.0,
        n=n,
        build_s=1.5,
        recall_at_k=recall,
        p50_ms=0.2,
        p95_ms=0.4,
        p99_ms=0.6,
        qps=5000.0,
        index_mb=None,
        build_rss_mb=12.0,
    )


def test_parquet_round_trip(tmp_path: Path) -> None:
    pq = pytest.importorskip("pyarrow.parquet")
    path = write_parquet([make_result(), make_result("numpy_exact", 1.0)], tmp_path / "r.parquet")
    assert path is not None
    table = pq.read_table(path)
    assert table.num_rows == 2
    assert set(table.column("index").to_pylist()) == {"faiss_hnsw", "numpy_exact"}
    assert table.column("index_mb").to_pylist() == [None, None]


def test_parquet_skipped_for_empty_results(tmp_path: Path) -> None:
    assert write_parquet([], tmp_path / "r.parquet") is None
    assert not (tmp_path / "r.parquet").exists()


def test_parquet_skipped_without_pyarrow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "pyarrow", None)  # makes the import fail
    assert write_parquet([make_result()], tmp_path / "r.parquet") is None
    assert "pyarrow is not installed" in caplog.text


def test_write_report_adds_parquet_path(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    paths = write_report([make_result()], tmp_path)
    assert paths["parquet"].exists()


class FakeMlflow(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("mlflow")
        self.calls: list[tuple[str, Any]] = []
        self.active = False
        self.nested: list[bool] = []

    def active_run(self) -> object | None:
        return object() if self.active else None

    def set_experiment(self, name: str) -> None:
        self.calls.append(("experiment", name))

    def start_run(self, run_name: str, nested: bool = False) -> FakeMlflow:
        self.calls.append(("run", run_name))
        self.nested.append(nested)
        return self

    def __enter__(self) -> FakeMlflow:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def log_params(self, params: dict[str, str]) -> None:
        self.calls.append(("params", params))

    def log_metric(self, name: str, value: float) -> None:
        self.calls.append(("metric", (name, value)))

    def log_artifact(self, path: str) -> None:
        self.calls.append(("artifact", path))


def test_log_to_mlflow_records_metrics_and_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeMlflow()
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    artifact = tmp_path / "results.csv"
    artifact.write_text("x", encoding="utf-8")
    ok = log_to_mlflow(
        [make_result()],
        run_name="t",
        params={"n": 1000},
        artifacts=[artifact, tmp_path / "missing.csv"],
    )
    assert ok
    metrics = dict(v for k, v in fake.calls if k == "metric")
    assert metrics["faiss_hnsw.m_16.ef_32.none.n_1000.recall_at_k"] == 0.97
    assert ("params", {"n": "1000"}) in fake.calls
    assert [v for k, v in fake.calls if k == "artifact"] == [str(artifact)]
    assert not any(n.endswith("index_mb") for n in metrics)  # None values are skipped


def test_log_to_mlflow_without_package(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "mlflow", None)
    assert log_to_mlflow([make_result()], run_name="t") is False
    assert "mlflow is not installed" in caplog.text


def test_bench_cli_mlflow_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeMlflow()
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    result = CliRunner().invoke(
        app,
        [
            "bench",
            "--n",
            "300",
            "--queries",
            "5",
            "--dim",
            "16",
            "--out",
            str(tmp_path),
            "--mlflow",
        ],
    )
    assert result.exit_code == 0, result.output
    assert any(k == "metric" for k, _ in fake.calls)
    assert ("experiment", "bitesmart-recsys") in fake.calls


def test_demo_api_url_comes_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def stop(client: Any, attempts: int = 90) -> dict[str, object]:
        seen.append(str(client.base_url))
        raise RuntimeError("stop here")

    monkeypatch.setenv("BITESMART_API_URL", "http://example.invalid:9")
    monkeypatch.setenv("BITESMART_DEMO_MODEL", "some-model")
    monkeypatch.setattr("bitesmart_recsys.cli._wait_for", stop)
    result = CliRunner().invoke(app, ["demo"])
    assert isinstance(result.exception, RuntimeError)
    assert seen == ["http://example.invalid:9"]


def test_setting_key_is_unique_per_size_and_hides_the_server_address() -> None:
    url = "{'url': 'http://127.0.0.1:6333', 'm': 16, 'collection': 'bench'}"
    small = setting_key(make_result("qdrant", n=10_000, build=url).as_dict())
    large = setting_key(make_result("qdrant", n=99_000, build=url).as_dict())
    assert small == "qdrant.m_16.ef_32.none.n_10000"
    assert small != large
    assert "127" not in small and "//" not in small


def test_setting_key_shortens_very_long_names() -> None:
    build = "{" + ", ".join(f"'p{i}': {i}" for i in range(60)) + "}"
    key = setting_key(make_result(build=build).as_dict())
    assert len(key) <= 200


def test_setting_key_accepts_unparsable_params() -> None:
    row = make_result(build="m=16").as_dict()
    assert setting_key(row) == "faiss_hnsw.ef_32.none.n_1000"


@pytest.mark.parametrize(
    "build",
    [
        "{'url': 'http://127.0.0.1:6333', 'm': 32, 'ef_construct': 200, 'recreate': False}",
        "{'m': 16, 'ef_construction': 200}",
        "{'nlist': 1024}",
        "{}",
    ],
)
def test_metric_names_pass_the_real_mlflow_validator(build: str) -> None:
    validation = pytest.importorskip("mlflow.utils.validation")
    key = setting_key(make_result(build=build).as_dict())
    for field in ("recall_at_k", "p50_ms", "index_mb"):
        validation._validate_metric_name(f"{key}.{field}")


def test_log_to_mlflow_nests_inside_an_active_run(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeMlflow()
    fake.active = True
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    log_to_mlflow([make_result()], run_name="inner")
    assert fake.nested == [True]
