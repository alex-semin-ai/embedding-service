"""Run the index benchmark inside a Kaggle notebook. Uses only the standard library to start.

What it does, in order
1. finds the uploaded bundle (the folder that holds BUNDLE.json) and checks every file hash
2. copies the code, installs it with pip (needs internet)
3. runs `real-bench` once per index family (faiss, hnswlib, qdrant) on the same machine
4. combines the runs into shared tables and figures
5. copies the small result files into /kaggle/working/results and zips them

Nothing is deleted. Every run writes into a new folder and an existing folder stops the run.
The families run one after another, a family that fails is reported and the others still run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path

FAMILIES = ("faiss", "hnswlib", "qdrant")
QDRANT_VERSION = "1.12.4"  # the same server version as docker-compose.yml
QDRANT_PORT = 6333
HEAVY = "mem_data*"  # scratch folders with full copies of the vectors, not worth keeping


def say(message: str) -> None:
    sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] {message}\n")
    sys.stdout.flush()


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find_bundle(search_root: Path = Path("/kaggle/input")) -> Path:
    """The folder that contains BUNDLE.json, found below `search_root`."""
    hits = sorted(search_root.rglob("BUNDLE.json"))
    if not hits:
        raise FileNotFoundError(
            f"no BUNDLE.json under {search_root}, add the bundle dataset to the notebook"
        )
    if len(hits) > 1:
        raise RuntimeError(f"several bundles found {[str(h.parent) for h in hits]}, use --bundle")
    return hits[0].parent


def verify_bundle(bundle: Path) -> dict[str, object]:
    """Check every file against MANIFEST.sha256. Returns the parsed BUNDLE.json."""
    info: dict[str, object] = json.loads((bundle / "BUNDLE.json").read_text(encoding="utf-8"))
    bad: list[str] = []
    lines = (bundle / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, _, name = line.partition("  ")
        path = bundle / name
        if not path.is_file() or sha256_of(path) != expected:
            bad.append(name)
    if bad:
        raise ValueError(f"files are missing or damaged {bad}")
    say(f"bundle ok, {len(lines)} files, variant {info.get('variant')}, rows {info.get('rows')}")
    return info


def stream(cmd: Sequence[str], log: Path, env: dict[str, str] | None = None) -> int:
    """Run a command, copy its output to the screen and to a log file."""
    say("run " + " ".join(cmd))
    with log.open("a", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            fh.write(line)
        return proc.wait()


def install(bundle: Path, work: Path, log: Path) -> Path:
    """Copy the code out of the read-only input and install it with its extras."""
    code = work / "code"
    if not code.exists():
        shutil.copytree(bundle / "code", code)
    cmd = [sys.executable, "-m", "pip", "install", "-q", f"{code}[ann,report]"]
    if stream(cmd, log) != 0:
        raise RuntimeError("pip install failed, check that Internet is switched on")
    return code


def bench_command(
    family: str, vectors: Path, subset: Path, out_dir: Path, queries: int, qdrant_url: str | None
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "bitesmart_recsys.cli",
        "real-bench",
        "--vectors",
        str(vectors),
        "--subset",
        str(subset),
        "--indexes",
        family,
        "--queries",
        str(queries),
        "--out-dir",
        str(out_dir),
    ]
    if qdrant_url:
        cmd += ["--qdrant-url", qdrant_url]
    return cmd


def qdrant_release_url(version: str) -> str:
    base = "https://github.com/qdrant/qdrant/releases/download"
    return f"{base}/v{version}/qdrant-x86_64-unknown-linux-gnu.tar.gz"


def download_qdrant(version: str, url: str | None, dest: Path) -> Path:
    """Download the official server binary into a new folder and return its path."""
    dest.mkdir(parents=True, exist_ok=False)
    archive = dest / "qdrant.tar.gz"
    source = url or qdrant_release_url(version)
    say(f"download {source}")
    urllib.request.urlretrieve(source, archive)
    say(f"qdrant archive sha256 {sha256_of(archive)}")
    with tarfile.open(archive) as tar:
        try:
            tar.extractall(dest, filter="data")
        except TypeError:  # Python before 3.11.4 has no extraction filters
            tar.extractall(dest)
    binary = dest / "qdrant"
    binary.chmod(0o755)
    return binary


def wait_for_http(url: str, seconds: int = 120) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(1)
    raise TimeoutError(f"{url} did not answer within {seconds} s")


def run_qdrant_family(
    cmd_builder: Callable[[str], list[str]], binary: Path, storage: Path, log: Path
) -> int:
    """Start the Qdrant server, run the benchmark against it, stop the server."""
    env = {
        **os.environ,
        "QDRANT__STORAGE__STORAGE_PATH": str(storage),
        "QDRANT__SERVICE__HTTP_PORT": str(QDRANT_PORT),
        "QDRANT__TELEMETRY_DISABLED": "true",
    }
    storage.mkdir(parents=True, exist_ok=False)
    with (log.parent / "qdrant_server.log").open("a", encoding="utf-8") as server_log:
        server = subprocess.Popen(
            [str(binary)], cwd=binary.parent, env=env, stdout=server_log, stderr=server_log
        )
        try:
            url = f"http://127.0.0.1:{QDRANT_PORT}"
            wait_for_http(url)
            return stream(cmd_builder(url), log)
        finally:
            server.terminate()
            server.wait(timeout=60)


def quality_command(
    families: Sequence[str],
    vectors: Path,
    tasks: Path,
    ids: Path,
    out_dir: Path,
    qdrant_url: str | None,
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "bitesmart_recsys.cli",
        "quality-bench",
        "--vectors",
        str(vectors),
        "--tasks",
        str(tasks),
        "--ids",
        str(ids),
        "--indexes",
        ",".join(families),
        "--out-dir",
        str(out_dir),
    ]
    if qdrant_url:
        cmd += ["--qdrant-url", qdrant_url]
    return cmd


def ensure_qdrant(version: str, url: str | None, scratch: Path) -> Path:
    """The server binary, downloaded once per session."""
    folder = scratch / "qdrant_bin"
    if (folder / "qdrant").exists():
        return folder / "qdrant"
    return download_qdrant(version, url, folder)


def copy_light(source: Path, target: Path) -> None:
    """Copy a run folder without the heavy scratch folders."""
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(HEAVY))


def make_zip(folder: Path, archive: Path) -> Path:
    if archive.exists():
        raise FileExistsError(archive)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(folder.parent))
    return archive


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--bundle", type=Path, help="bundle folder, default is found in /kaggle/input"
    )
    parser.add_argument("--work", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--scratch", type=Path, default=Path("/kaggle/temp"))
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--qdrant-version", default=QDRANT_VERSION)
    parser.add_argument("--qdrant-url", help="override the server archive URL")
    parser.add_argument(
        "--mode",
        choices=("bench", "quality", "all"),
        default="bench",
        help="bench is figures F1 to F3, quality is figure F5, all runs both",
    )
    parser.add_argument("--skip-install", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    families = [f for f in args.families.split(",") if f]
    unknown = sorted(set(families) - set(FAMILIES))
    if unknown or not families:
        raise SystemExit(f"--families must come from {FAMILIES}, got {families}")

    bundle = args.bundle or find_bundle()
    info = verify_bundle(bundle)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    work: Path = args.work
    scratch: Path = args.scratch / f"bitesmart_{stamp}"
    results = work / f"results_{stamp}"
    scratch.mkdir(parents=True, exist_ok=False)
    results.mkdir(parents=True, exist_ok=False)
    log = results / "run.log"

    if not args.skip_install:
        install(bundle, work, log)
    vectors = bundle / "vectors" / "vectors.npy"
    subset = bundle / "data" / "off_100k.jsonl"
    variant = str(info.get("variant", "E2"))

    runs: list[Path] = []
    failed: list[str] = []
    if args.mode in ("bench", "all"):
        for family in families:
            out_dir = scratch / f"real_{family}_{variant}_{stamp}"
            say(f"=== family {family}")

            def builder(
                url: str | None = None, _out: Path = out_dir, _family: str = family
            ) -> list[str]:
                return bench_command(_family, vectors, subset, _out, args.queries, url)

            try:
                if family == "qdrant":
                    binary = ensure_qdrant(args.qdrant_version, args.qdrant_url, scratch)
                    code = run_qdrant_family(builder, binary, scratch / "qdrant_storage_bench", log)
                else:
                    code = stream(builder(None), log)
            except Exception as exc:
                say(f"family {family} crashed, {type(exc).__name__} {exc}")
                code = 1
            if code == 0 and out_dir.exists():
                copy_light(out_dir, results / out_dir.name)
                runs.append(out_dir)
            else:
                failed.append(family)
                if out_dir.exists():  # keep what was measured before the failure
                    copy_light(out_dir, results / f"FAILED_{out_dir.name}")

        if runs:
            combine = [
                sys.executable,
                "-m",
                "bitesmart_recsys.cli",
                "combine-bench",
                "--out-dir",
                str(results / "combined"),
            ]
            for run in runs:
                combine += ["--run", str(run)]
            stream(combine, log)

    if args.mode in ("quality", "all"):
        tasks = bundle / "quality"
        out_dir = scratch / f"quality_{variant}_{stamp}"
        say("=== search quality, figure F5")

        def quality_builder(url: str | None = None) -> list[str]:
            return quality_command(
                families, vectors, tasks, bundle / "vectors" / "ids.json", out_dir, url
            )

        try:
            if not (tasks / "tasks.json").is_file():
                raise FileNotFoundError(f"{tasks} is missing, build the bundle with --quality-dir")
            if "qdrant" in families:
                binary = ensure_qdrant(args.qdrant_version, args.qdrant_url, scratch)
                code = run_qdrant_family(
                    quality_builder, binary, scratch / "qdrant_storage_quality", log
                )
            else:
                code = stream(quality_builder(None), log)
        except Exception as exc:
            say(f"quality run crashed, {type(exc).__name__} {exc}")
            code = 1
        if code == 0 and out_dir.exists():
            copy_light(out_dir, results / out_dir.name)
        else:
            failed.append("quality")
            if out_dir.exists():
                copy_light(out_dir, results / f"FAILED_{out_dir.name}")

    archive = make_zip(results, work / f"bitesmart_results_{stamp}.zip")
    say(f"results in {results} and {archive}")
    if failed:
        say(f"FAILED families {failed}, see run.log")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
