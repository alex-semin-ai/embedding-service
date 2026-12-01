"""Tests for the Kaggle helper scripts. They are plain scripts, so they are loaded by path."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

KAGGLE = Path(__file__).resolve().parent.parent / "kaggle"


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"kit_{name}", KAGGLE / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


build = load("build_bundle")
runner = load("run_on_kaggle")


@pytest.fixture
def inputs(tmp_path: Path) -> dict[str, Path]:
    repo = tmp_path / "repo"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "src" / "pkg" / "__init__.py").write_text("x = 1", encoding="utf-8")
    (repo / "src" / "pkg" / "__pycache__").mkdir()
    (repo / "src" / "pkg" / "__pycache__" / "junk.pyc").write_bytes(b"junk")
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (repo / "README.md").write_text("readme", encoding="utf-8")
    subset = tmp_path / "off.jsonl"
    subset.write_text('{"id": "a"}\n{"id": "b"}\n{"id": "c"}\n', encoding="utf-8")
    emb = tmp_path / "emb"
    emb.mkdir()
    np.save(emb / "vectors.npy", np.ones((3, 4), dtype=np.float32))
    (emb / "ids.json").write_text(json.dumps(["a", "b", "c"]), encoding="utf-8")
    return {"repo": repo, "subset": subset, "emb": emb, "tmp": tmp_path}


def make(inputs: dict[str, Path], name: str = "bundle") -> Path:
    return build.build_bundle(
        inputs["tmp"] / name, inputs["subset"], inputs["emb"], "E2", "someone", repo=inputs["repo"]
    )


def test_bundle_has_everything_and_a_valid_hash_list(inputs: dict[str, Path]) -> None:
    out = make(inputs)
    for name in (
        "BUNDLE.json",
        "MANIFEST.sha256",
        "dataset-metadata.json",
        "run_on_kaggle.py",
        "bitesmart_kaggle.ipynb",
        "data/off_100k.jsonl",
        "vectors/vectors.npy",
        "vectors/ids.json",
        "code/pyproject.toml",
        "code/src/pkg/__init__.py",
    ):
        assert (out / name).is_file(), name
    assert not list(out.rglob("*.pyc"))
    meta = json.loads((out / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "someone/bitesmart-recsys-bundle"
    info = runner.verify_bundle(out)
    assert info["rows"] == 3
    assert info["dim"] == 4
    notebook = json.loads((out / "bitesmart_kaggle.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert len(notebook["cells"]) == 3


def test_bundle_never_reuses_a_folder(inputs: dict[str, Path]) -> None:
    make(inputs)
    with pytest.raises(FileExistsError):
        make(inputs)


def test_bundle_refuses_mismatched_inputs(inputs: dict[str, Path]) -> None:
    (inputs["emb"] / "ids.json").write_text(json.dumps(["a", "b"]), encoding="utf-8")
    with pytest.raises(ValueError, match="must match"):
        make(inputs)
    assert not (inputs["tmp"] / "bundle").exists()  # nothing is created for bad input


def test_bundle_refuses_wrong_vector_type(inputs: dict[str, Path]) -> None:
    np.save(inputs["emb"] / "vectors.npy", np.ones((3, 4), dtype=np.float64))
    with pytest.raises(ValueError, match="float32"):
        make(inputs, "other")


def test_bundle_needs_its_input_files(inputs: dict[str, Path]) -> None:
    inputs["subset"].unlink()  # a test fixture, not project data
    with pytest.raises(FileNotFoundError):
        make(inputs)


def test_verify_detects_damage(inputs: dict[str, Path]) -> None:
    out = make(inputs)
    (out / "data" / "off_100k.jsonl").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="damaged"):
        runner.verify_bundle(out)


def test_find_bundle(inputs: dict[str, Path], tmp_path: Path) -> None:
    root = tmp_path / "input"
    with pytest.raises(FileNotFoundError):
        runner.find_bundle(root)
    root.mkdir()
    first = make(inputs, "first")
    assert runner.find_bundle(first.parent) == first
    make(inputs, "second")
    with pytest.raises(RuntimeError, match="several bundles"):
        runner.find_bundle(first.parent)


def test_bench_command_and_qdrant_url() -> None:
    cmd = runner.bench_command(
        "qdrant", Path("v.npy"), Path("s.jsonl"), Path("out"), 500, "http://127.0.0.1:6333"
    )
    assert cmd[cmd.index("--indexes") + 1] == "qdrant"
    assert cmd[cmd.index("--queries") + 1] == "500"
    assert cmd[-2:] == ["--qdrant-url", "http://127.0.0.1:6333"]
    assert "--qdrant-url" not in runner.bench_command(
        "faiss", Path("v"), Path("s"), Path("o"), 5, None
    )
    assert runner.qdrant_release_url("1.12.4").endswith(
        "/v1.12.4/qdrant-x86_64-unknown-linux-gnu.tar.gz"
    )


def test_heavy_scratch_folders_are_not_copied_or_zipped(tmp_path: Path) -> None:
    run = tmp_path / "run"
    (run / "mem_data").mkdir(parents=True)
    (run / "mem_data" / "vectors.npy").write_bytes(b"big")
    (run / "mem_data_10000").mkdir()
    (run / "f1").mkdir()
    (run / "f1" / "results.json").write_text("[]", encoding="utf-8")
    kept = tmp_path / "kept"
    runner.copy_light(run, kept)
    assert (kept / "f1" / "results.json").exists()
    assert not (kept / "mem_data").exists()
    assert not (kept / "mem_data_10000").exists()
    archive = runner.make_zip(kept, tmp_path / "out.zip")
    assert archive.exists()
    with pytest.raises(FileExistsError):
        runner.make_zip(kept, archive)


def test_main_rejects_unknown_families(inputs: dict[str, Path]) -> None:
    with pytest.raises(SystemExit):
        runner.main(["--families", "faiss,nope", "--bundle", str(make(inputs))])


def test_main_runs_each_family_and_survives_a_failure(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The commands are replaced by a fake, so no benchmark or install runs."""
    bundle = make(inputs)
    seen: list[list[str]] = []

    def fake_stream(cmd: list[str], log: Path, env: dict[str, str] | None = None) -> int:
        seen.append(list(cmd))
        if "combine-bench" in cmd:
            return 0
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        out_dir.mkdir(parents=True)
        (out_dir / "results.txt").write_text("x", encoding="utf-8")
        return 1 if "hnswlib" in cmd else 0  # hnswlib fails

    monkeypatch.setattr(runner, "stream", fake_stream)
    code = runner.main(
        [
            "--bundle",
            str(bundle),
            "--work",
            str(tmp_path / "work"),
            "--scratch",
            str(tmp_path / "scratch"),
            "--families",
            "faiss,hnswlib",
            "--skip-install",
        ]
    )
    assert code == 1  # one family failed, and that is reported
    families = [c[c.index("--indexes") + 1] for c in seen if "real-bench" in c]
    assert families == ["faiss", "hnswlib"]  # every family is attempted
    combine = next(c for c in seen if "combine-bench" in c)
    assert combine.count("--run") == 1  # only the finished family is combined
    work = tmp_path / "work"
    assert list(work.glob("bitesmart_results_*.zip"))
    results = next(work.glob("results_*"))
    assert list(results.glob("FAILED_real_hnswlib_*"))  # partial output of the failure is kept


def make_quality_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "quality"
    folder.mkdir()
    for name in ("tasks.json", "task_a.json", "task_b.json"):
        (folder / name).write_text("{}", encoding="utf-8")
    np.save(folder / "task_a_vectors.npy", np.zeros((1, 4), dtype=np.float32))
    return folder


def test_bundle_can_carry_the_quality_tasks(inputs: dict[str, Path]) -> None:
    folder = make_quality_dir(inputs["tmp"])
    out = build.build_bundle(
        inputs["tmp"] / "with_quality",
        inputs["subset"],
        inputs["emb"],
        "E2",
        "someone",
        repo=inputs["repo"],
        quality_dir=folder,
    )
    assert (out / "quality" / "tasks.json").is_file()
    notebook = (out / "bitesmart_kaggle_quality.ipynb").read_text(encoding="utf-8")
    assert "--mode quality" in notebook
    assert "--mode" not in (out / "bitesmart_kaggle.ipynb").read_text(encoding="utf-8")
    runner.verify_bundle(out)  # the quality files are in the hash list too


def test_bundle_refuses_an_incomplete_quality_folder(inputs: dict[str, Path]) -> None:
    folder = make_quality_dir(inputs["tmp"])
    (folder / "task_b.json").unlink()  # a test fixture, not project data
    with pytest.raises(FileNotFoundError):
        build.build_bundle(
            inputs["tmp"] / "bad_quality",
            inputs["subset"],
            inputs["emb"],
            "E2",
            "someone",
            repo=inputs["repo"],
            quality_dir=folder,
        )


def test_quality_command() -> None:
    cmd = runner.quality_command(
        ["faiss", "qdrant"],
        Path("v.npy"),
        Path("q"),
        Path("ids.json"),
        Path("out"),
        "http://127.0.0.1:6333",
    )
    assert cmd[cmd.index("quality-bench") :][:1] == ["quality-bench"]
    assert cmd[cmd.index("--indexes") + 1] == "faiss,qdrant"
    assert cmd[cmd.index("--ids") + 1] == "ids.json"
    assert cmd[-2:] == ["--qdrant-url", "http://127.0.0.1:6333"]
    assert "--qdrant-url" not in runner.quality_command(
        ["faiss"], Path("v"), Path("q"), Path("i"), Path("o"), None
    )


def test_main_quality_mode_runs_one_comparison_and_reports_a_failure(
    inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = build.build_bundle(
        tmp_path / "qbundle",
        inputs["subset"],
        inputs["emb"],
        "E2",
        "someone",
        repo=inputs["repo"],
        quality_dir=make_quality_dir(tmp_path),
    )
    seen: list[list[str]] = []
    outcome = {"code": 0}

    def fake_stream(cmd: list[str], log: Path, env: dict[str, str] | None = None) -> int:
        seen.append(list(cmd))
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        out_dir.mkdir(parents=True)
        (out_dir / "report.md").write_text("x", encoding="utf-8")
        return outcome["code"]

    monkeypatch.setattr(runner, "stream", fake_stream)
    args = [
        "--bundle",
        str(bundle),
        "--work",
        str(tmp_path / "work"),
        "--scratch",
        str(tmp_path / "scratch"),
        "--families",
        "faiss",
        "--mode",
        "quality",
        "--skip-install",
    ]
    assert runner.main(args) == 0
    assert [c[c.index("quality-bench")] for c in seen] == ["quality-bench"]
    assert not any("real-bench" in c for c in seen)  # quality mode skips figures F1 to F3
    outcome["code"] = 1
    again = [*args]
    again[again.index("--work") + 1] = str(tmp_path / "work2")  # a run never reuses a folder
    again[again.index("--scratch") + 1] = str(tmp_path / "scratch2")
    assert runner.main(again) == 1


def test_quality_mode_needs_the_task_folder(inputs: dict[str, Path], tmp_path: Path) -> None:
    code = runner.main(
        [
            "--bundle",
            str(make(inputs)),  # a bundle built without the quality tasks
            "--work",
            str(tmp_path / "work"),
            "--scratch",
            str(tmp_path / "scratch"),
            "--families",
            "faiss",
            "--mode",
            "quality",
            "--skip-install",
        ]
    )
    assert code == 1
