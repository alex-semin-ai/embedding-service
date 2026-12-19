"""Command line interface. Human facing output goes through typer.echo, logs through logging."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Annotated

import httpx
import numpy as np
import typer

from bitesmart_recsys.logging_setup import configure_logging
from bitesmart_recsys.settings import Settings

app = typer.Typer(help="BiteSmart RecSys, embeddings server, index benchmark and recommender.")
logger = logging.getLogger(__name__)

CatalogOpt = Annotated[Path, typer.Option(help="Catalog JSONL file")]
ForceOpt = Annotated[bool, typer.Option("--force", help="Replace existing output files")]


def _make_embedder(settings: Settings):  # type: ignore[no-untyped-def]
    """Create the embedder. A missing setting gives a short message, not a traceback."""
    from bitesmart_recsys.embedding import EmbedderConfigError, create_embedder

    try:
        return create_embedder(settings)
    except EmbedderConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc


def _settings(**overrides: object) -> Settings:
    base = Settings()
    configure_logging(base.log_level)
    return base.model_copy(update={k: v for k, v in overrides.items() if v is not None})


@app.command()
def serve(
    host: str | None = None,
    port: int | None = None,
    catalog: Annotated[str | None, typer.Option(help="Catalog JSONL to index")] = None,
    vectors: Annotated[
        str | None, typer.Option(help="Saved vectors.npy for the catalog, skips embedding")
    ] = None,
    index: Annotated[str | None, typer.Option(help="Index backend for /v1/search")] = None,
    embedder: Annotated[str | None, typer.Option(help="onnx, openai or hash")] = None,
) -> None:
    """Run the OpenAI-compatible embeddings server (plus /v1/search and /v1/recommend)."""
    import uvicorn

    from bitesmart_recsys.api import create_app

    settings = _settings(
        host=host,
        port=port,
        catalog_path=catalog,
        vectors_path=vectors,
        index_backend=index,
        embedder_backend=embedder,
    )
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_config=None)


@app.command("generate-catalog")
def generate_catalog(
    n: int = 2000,
    seed: int = 42,
    out: Path = Path("data/catalog.jsonl"),
    force: ForceOpt = False,
) -> None:
    """Write a seeded synthetic Open Food Facts style catalog."""
    from bitesmart_recsys.recsys import generate_products, write_products

    _free_paths([out], force)
    _settings()
    out.parent.mkdir(parents=True, exist_ok=True)
    count = write_products(generate_products(n, seed), out)
    typer.echo(f"wrote {count} products to {out}")


@app.command()
def embed(
    text: list[str],
    embedder: Annotated[str | None, typer.Option(help="onnx, openai or hash")] = None,
) -> None:
    """Embed texts locally and print the first values and pairwise cosine similarities."""
    from bitesmart_recsys.embedding import with_prefix

    settings = _settings(embedder_backend=embedder)
    model = _make_embedder(settings)
    vectors = model.embed([with_prefix(t, settings.default_prefix) for t in text])
    typer.echo(f"model={model.model_name} dim={model.dim}")
    for t, v in zip(text, vectors, strict=True):
        typer.echo(f"{t!r}: {np.round(v[:4], 4).tolist()} ...")
    if len(text) > 1:
        typer.echo("cosine matrix:")
        typer.echo(str(np.round(vectors @ vectors.T, 3)))


@app.command()
def bench(
    n: int = 20000,
    queries: int = 200,
    dim: int = 384,
    k: int = 10,
    out: Annotated[
        Path | None, typer.Option(help="Output folder, default is a new timestamped one")
    ] = None,
    qdrant_url: Annotated[str | None, typer.Option(envvar="BITESMART_QDRANT_URL")] = None,
    qdrant_local: Annotated[bool, typer.Option(help="Add embedded (exact) Qdrant")] = False,
    plots: bool = False,
    mlflow: Annotated[bool, typer.Option(help="Also log the run to MLflow")] = False,
    force: ForceOpt = False,
) -> None:
    """Compare indexes, recall@k vs latency and memory, with and without metadata filters."""
    from datetime import datetime

    from bitesmart_recsys.bench import default_specs, make_clustered, run_benchmark, write_report
    from bitesmart_recsys.bench.tracking import log_to_mlflow

    out = out or Path("bench_out") / f"bench_{datetime.now():%Y%m%d_%H%M%S}"
    names = ["results.csv", "results.json", "results.parquet", "report.md"]
    existing_plots = sorted(out.glob("recall_latency_*.png")) if plots else []
    _free_paths([out / name for name in names] + existing_plots, force)
    _settings()
    typer.echo(f"generating {n} vectors, dim {dim}")
    data = make_clustered(n, dim, queries)
    results = run_benchmark(
        data, default_specs(qdrant_url, qdrant_local), k=k, progress=lambda m: logger.info(m)
    )
    paths = write_report(results, out, k)
    if mlflow:
        log_to_mlflow(
            results,
            run_name=f"bench_n{n}",
            params={"n": n, "queries": queries, "dim": dim, "k": k},
            artifacts=paths.values(),
        )
    if plots:
        from bitesmart_recsys.bench.plots import plot_recall_latency

        plot_recall_latency(results, out)
    typer.echo(paths["markdown"].read_text(encoding="utf-8"))
    typer.echo(f"files in {out}")


@app.command("bench-embed")
def bench_embed(
    embedder: Annotated[str | None, typer.Option(help="onnx, openai or hash")] = None,
    concurrency: int = 32,
    requests: int = 256,
) -> None:
    """Throughput with and without dynamic batching under concurrent single-text requests."""
    from bitesmart_recsys.bench.embed_load import compare_batching
    from bitesmart_recsys.recsys import generate_products

    settings = _settings(embedder_backend=embedder)
    model = _make_embedder(settings)
    texts = ["query: " + p.product_name for p in generate_products(64)]
    rows = asyncio.run(compare_batching(model, texts, concurrency, requests))
    typer.echo("| max_batch | max_wait_ms | req/s | p50 ms | p95 ms | mean batch |")
    typer.echo("|---|---|---|---|---|---|")
    for r in rows:
        typer.echo(
            f"| {r.max_batch_size} | {r.max_wait_ms} | {r.requests_per_s} | {r.p50_ms} | "
            f"{r.p95_ms} | {r.mean_batch} |"
        )


@app.command()
def recommend(
    source_id: str,
    catalog: CatalogOpt = Path("data/catalog.jsonl"),
    backend: str = "faiss_hnsw",
    top_n: int = 7,
    vegan: bool = False,
    forbid_allergen: Annotated[list[str] | None, typer.Option()] = None,
    same_category: bool = False,
    embedder: Annotated[str | None, typer.Option(help="onnx, openai or hash")] = None,
) -> None:
    """Recommend substitutes for one product, fully in process."""
    from bitesmart_recsys.indexes import create_index
    from bitesmart_recsys.recsys import (
        Catalog,
        RecommendationConfig,
        Recommender,
        read_products,
    )

    settings = _settings(embedder_backend=embedder)
    cat = Catalog.from_products(read_products(catalog), _make_embedder(settings))
    rec = Recommender.build(cat, create_index(backend))
    cfg = RecommendationConfig()
    hard = cfg.candidate_search.hard_constraints
    hard.dietary.vegan = vegan
    hard.forbidden_allergens = list(forbid_allergen or [])
    hard.same_category_as_source = same_category
    typer.echo(rec.recommend(source_id, cfg, top_n).model_dump_json(indent=2))


@app.command("build-subset")
def build_subset_cmd(
    core: Annotated[Path, typer.Option(help="dataset_grade_core .jsonl.zst, read as a stream")],
    index: Annotated[Path, typer.Option(help="index_grade .jsonl.zst, read as a stream")],
    out: Path = Path("data/real/off_100k.jsonl"),
    size: int = 100_000,
    seed: int = 42,
    pairs_csv: Annotated[
        Path | None, typer.Option(help="Pair CSV whose src_id and alt_id are always kept")
    ] = None,
    force: ForceOpt = False,
) -> None:
    """Build a reproducible Open Food Facts subset. Source files are only read, never copied."""
    from bitesmart_recsys.data import build_subset, read_labelled_ids
    from bitesmart_recsys.recsys import write_products

    # checked before the long streaming pass, saved vectors depend on this exact file
    manifest = out.with_suffix(".manifest.json")
    _free_paths([out, manifest], force)
    _settings()
    labelled = read_labelled_ids(pairs_csv) if pairs_csv else set()
    result = build_subset(
        core, index, size, seed, labelled, progress=lambda m: typer.echo(f"  {m}", err=True)
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    count = write_products(result.products, out)
    manifest.write_text(json.dumps(result.stats, indent=2, ensure_ascii=False), encoding="utf-8")
    typer.echo(f"wrote {count} products to {out} and the manifest to {manifest}")


def _new_path(path: Path) -> Path:
    if path.exists():
        typer.echo(f"{path} already exists, refusing to overwrite it", err=True)
        raise typer.Exit(code=1)
    return path


def _free_paths(paths: list[Path], force: bool) -> None:
    """Stop before any work if an output file exists, unless --force was given."""
    taken = [p for p in paths if p.exists()]
    if taken and not force:
        names = ", ".join(str(p) for p in taken)
        typer.echo(f"{names} already exists, refusing to overwrite (use --force)", err=True)
        raise typer.Exit(code=1)


def _embedder_for(onnx_file: str | None, max_tokens: int, backend: str | None = None):  # type: ignore[no-untyped-def]
    settings = _settings(onnx_file=onnx_file, max_input_tokens=max_tokens, embedder_backend=backend)
    return _make_embedder(settings)


@app.command("build-pairs")
def build_pairs_cmd(
    csv_path: Annotated[Path, typer.Option("--csv", help="Thesis substitution pair CSV")],
    out: Path = Path("data/real/pairs.jsonl"),
) -> None:
    """Write the substitution pairs (best grade per pair) to a small JSON lines file."""
    from bitesmart_recsys.data import read_pairs, write_pairs

    _settings()
    pairs = read_pairs(csv_path)
    count = write_pairs(pairs, _new_path(out))
    typer.echo(f"wrote {count} pairs to {out}")


@app.command("embed-trial")
def embed_trial_cmd(
    subset: Path = Path("data/real/off_100k.jsonl"),
    variant: str = "E2",
    n: int = 1000,
    onnx_file: str | None = None,
    max_tokens: int = 128,
    embedder: Annotated[str | None, typer.Option(help="onnx, openai or hash")] = None,
) -> None:
    """Time the embedding of n products. Nothing is written."""
    import itertools
    import time

    from bitesmart_recsys.data.text_variants import build_text
    from bitesmart_recsys.embedding.shards import embed_texts
    from bitesmart_recsys.recsys import Product

    model = _embedder_for(onnx_file, max_tokens, embedder)
    with subset.open(encoding="utf-8") as fh:
        products = [Product.model_validate_json(x) for x in itertools.islice(fh, n)]
    texts = ["passage: " + build_text(p.to_payload(), variant) for p in products]  # type: ignore[arg-type]
    started = time.perf_counter()
    embed_texts(model, texts)
    seconds = time.perf_counter() - started
    typer.echo(
        f"{variant} {len(texts)} texts in {seconds:.1f}s, {len(texts) / seconds:.1f} texts/s"
    )
    typer.echo(f"example {texts[0]!r}")
    typer.echo(f"estimated minutes for 100000 texts {100000 / (len(texts) / seconds) / 60:.1f}")


@app.command("text-ablation")
def text_ablation_cmd(
    subset: Path = Path("data/real/off_100k.jsonl"),
    pairs: Path = Path("data/real/pairs.jsonl"),
    out_dir: Annotated[Path | None, typer.Option(help="New folder, default is timestamped")] = None,
    variants: str = "E1,E2,E3,E4",
    queries: int = 1000,
    onnx_file: str | None = None,
    max_tokens: int = 128,
    embedder: Annotated[str | None, typer.Option(help="onnx, openai or hash")] = None,
) -> None:
    """Compare text variants on the labelled products (Task A noisy names, Task B substitutes)."""
    from datetime import datetime
    from typing import cast

    from bitesmart_recsys.bench.text_ablation import run_text_ablation
    from bitesmart_recsys.data import read_pairs_jsonl, select_labelled
    from bitesmart_recsys.data.text_variants import VARIANTS, Variant
    from bitesmart_recsys.recsys import read_products

    chosen = [v for v in variants.split(",") if v]
    unknown = [v for v in chosen if v not in VARIANTS]
    if unknown:
        typer.echo(f"unknown variants {unknown}", err=True)
        raise typer.Exit(code=1)
    # validate the inputs and the target before the slow model load
    target = _new_path(
        out_dir or Path("bench_out") / f"text_ablation_{datetime.now():%Y%m%d_%H%M%S}"
    )
    pair_list = read_pairs_jsonl(pairs)
    products = select_labelled(read_products(subset), pair_list)
    model = _embedder_for(onnx_file, max_tokens, embedder)
    rows = run_text_ablation(
        products,
        pair_list,
        model,
        cast("list[Variant]", chosen),
        target,
        queries,
        progress=lambda m: typer.echo(f"  {m}", err=True),
    )
    typer.echo((target / "report.md").read_text(encoding="utf-8"))
    typer.echo(f"{len(rows)} variants, results in {target}")


@app.command("embed-subset")
def embed_subset_cmd(
    subset: Path = Path("data/real/off_100k.jsonl"),
    variant: str = "E1",
    out_dir: Annotated[
        Path | None, typer.Option(help="Shard folder, default is data/real/emb_<variant>")
    ] = None,
    shard_size: int = 5000,
    onnx_file: str | None = None,
    max_tokens: int = 128,
    embedder: Annotated[str | None, typer.Option(help="onnx, openai or hash")] = None,
) -> None:
    """Embed the whole subset in resumable shards, then merge them into vectors.npy."""
    from bitesmart_recsys.data.text_variants import build_text
    from bitesmart_recsys.embedding.probe import probe_path, write_probe
    from bitesmart_recsys.embedding.shards import embed_to_shards, merge_shards
    from bitesmart_recsys.recsys import read_products

    # Build the texts first and free the product objects before the model is loaded,
    # so the two never use memory at the same time (this matters on small machines).
    products = read_products(subset)
    texts = ["passage: " + build_text(p.to_payload(), variant) for p in products]  # type: ignore[arg-type]
    ids = [p.id for p in products]
    del products
    model = _embedder_for(onnx_file, max_tokens, embedder)
    target = out_dir or Path("data/real") / f"emb_{variant}"
    ids_path = target / "ids.json"
    # the folder may be resumed, but only for the same products in the same order
    if ids_path.exists() and json.loads(ids_path.read_text(encoding="utf-8")) != ids:
        typer.echo(f"{ids_path} belongs to another subset, use a new --out-dir", err=True)
        raise typer.Exit(code=1)
    meta = {
        "variant": variant,
        "subset": subset.name,
        "template": "thesis-text-variants-v1",
    }
    computed = embed_to_shards(
        model,
        texts,
        target,
        shard_size,
        meta=meta,
        progress=lambda m: typer.echo(f"  {m}", err=True),
    )
    merged = merge_shards(target)
    if not ids_path.exists():
        ids_path.write_text(json.dumps(ids), encoding="utf-8")
    if not probe_path(merged).exists():  # lets the server verify the model at start
        write_probe(merged, model)
    typer.echo(f"{computed} shards computed now, merged file {merged}")


@app.command("stamp-vectors")
def stamp_vectors_cmd(
    vectors: Annotated[Path, typer.Option(help="vectors.npy made earlier by embed-subset")],
    subset: Path = Path("data/real/off_100k.jsonl"),
    onnx_file: str | None = None,
    max_tokens: int = 128,
    embedder: Annotated[str | None, typer.Option(help="onnx, openai or hash")] = None,
    samples: int = 8,
) -> None:
    """Add probe.json to saved vectors without embedding the catalog again.

    A few rows are embedded again, and the probe is written only if they match the saved
    vectors. So the stamp proves that the configured model made these vectors.
    """
    import numpy as np

    from bitesmart_recsys.data.text_variants import build_text
    from bitesmart_recsys.embedding.base import l2_normalize
    from bitesmart_recsys.embedding.probe import MIN_COSINE, mean_cosine, probe_path, write_probe
    from bitesmart_recsys.recsys import read_products

    target = probe_path(vectors)
    _free_paths([target], force=False)
    meta = json.loads(vectors.with_name("meta.json").read_text(encoding="utf-8"))
    saved = np.load(vectors, mmap_mode="r")
    products = read_products(subset)
    if len(products) != len(saved):
        typer.echo(
            f"{subset} has {len(products)} products, the vectors have {len(saved)}", err=True
        )
        raise typer.Exit(code=1)
    rows = np.linspace(0, len(saved) - 1, num=min(samples, len(saved)), dtype=int)
    texts = ["passage: " + build_text(products[i].to_payload(), meta["variant"]) for i in rows]
    del products
    model = _embedder_for(onnx_file, max_tokens, embedder)
    cosine = mean_cosine(
        l2_normalize(np.asarray(saved[rows], dtype=np.float32)), model.embed(texts)
    )
    typer.echo(f"mean cosine of {len(rows)} sample rows against the saved vectors is {cosine:.4f}")
    if cosine < MIN_COSINE:
        typer.echo(
            f"These vectors were not made by this model (needs {MIN_COSINE}), no probe written.",
            err=True,
        )
        raise typer.Exit(code=1)
    typer.echo(f"wrote {write_probe(vectors, model)}")


@app.command("real-bench")
def real_bench_cmd(
    vectors: Annotated[Path, typer.Option(help="Merged vectors.npy from embed-subset")],
    subset: Path = Path("data/real/off_100k.jsonl"),
    indexes: Annotated[str, typer.Option(help="Comma list of faiss, hnswlib, qdrant")] = "faiss",
    out_dir: Annotated[Path | None, typer.Option(help="New folder, default is timestamped")] = None,
    queries: int = 1000,
    sizes: Annotated[str, typer.Option(help="Comma list of corpus sizes for figure F2")] = (
        "10000,50000"
    ),
    qdrant_url: Annotated[str | None, typer.Option(envvar="BITESMART_QDRANT_URL")] = None,
    mlflow: Annotated[bool, typer.Option(help="Also log every stage to MLflow")] = False,
) -> None:
    """Run figures F1 to F3 on real embeddings. Writes into a new folder, deletes nothing."""
    from datetime import datetime

    from bitesmart_recsys.bench.real import load_real_data, run_real_benchmark

    _settings()
    # check the target before the slow data load
    target = _new_path(out_dir or Path("bench_out") / f"real_{datetime.now():%Y%m%d_%H%M%S}")
    data = load_real_data(vectors, subset, queries)
    names = [x for x in indexes.split(",") if x]
    stages = run_real_benchmark(
        data,
        names,
        target,
        sizes=[int(x) for x in sizes.split(",") if x],
        qdrant_url=qdrant_url,
        progress=lambda m: typer.echo(f"  {m}", err=True),
    )
    for name, rows in stages.items():
        typer.echo(f"{name} {len(rows)} rows")
        if mlflow:
            from bitesmart_recsys.bench.tracking import log_to_mlflow

            log_to_mlflow(
                rows,
                run_name=f"{target.name}/{name}",
                params={"queries": queries, "stage": name, "folder": str(target)},
                artifacts=sorted((target / name).glob("*")) if (target / name).is_dir() else (),
            )
    typer.echo(f"results in {target}")


@app.command("filter-bench")
def filter_bench_cmd(
    vectors: Annotated[Path, typer.Option(help="Merged vectors.npy from embed-subset")],
    subset: Path = Path("data/real/off_100k.jsonl"),
    indexes: Annotated[str, typer.Option(help="Comma list of faiss, hnswlib, qdrant")] = "faiss",
    out_dir: Annotated[Path | None, typer.Option(help="New folder, default is timestamped")] = None,
    queries: int = 1000,
    qdrant_url: Annotated[str | None, typer.Option(envvar="BITESMART_QDRANT_URL")] = None,
) -> None:
    """Figure F6, recall and latency under unusual metadata filters. Writes a new folder."""
    from datetime import datetime

    from bitesmart_recsys.bench.real import load_real_data
    from bitesmart_recsys.bench.special_filters import run_special_filters

    _settings()
    target = _new_path(out_dir or Path("bench_out") / f"filters_{datetime.now():%Y%m%d_%H%M%S}")
    data = load_real_data(vectors, subset, queries)
    rows = run_special_filters(
        data,
        [x for x in indexes.split(",") if x],
        target,
        qdrant_url=qdrant_url,
        progress=lambda m: typer.echo(f"  {m}", err=True),
    )
    typer.echo(f"{len(rows)} rows, results in {target}")


@app.command("qdrant-probe")
def qdrant_probe_cmd(
    vectors: Annotated[Path, typer.Option(help="Merged vectors.npy from embed-subset")],
    subset: Path = Path("data/real/off_100k.jsonl"),
    out_dir: Annotated[Path | None, typer.Option(help="New folder, default is timestamped")] = None,
    queries: int = 1000,
    qdrant_url: Annotated[
        str, typer.Option(envvar="BITESMART_QDRANT_URL")
    ] = "http://127.0.0.1:6333",
) -> None:
    """Figure F8, why Qdrant loses recall on one category filter. Needs a Qdrant server."""
    from datetime import datetime

    from bitesmart_recsys.bench.qdrant_probe import run_qdrant_probe
    from bitesmart_recsys.bench.real import load_real_data

    _settings()
    target = _new_path(
        out_dir or Path("bench_out") / f"qdrant_probe_{datetime.now():%Y%m%d_%H%M%S}"
    )
    data = load_real_data(vectors, subset, queries)
    rows = run_qdrant_probe(
        data, qdrant_url, target, progress=lambda m: typer.echo(f"  {m}", err=True)
    )
    typer.echo(f"{len(rows)} rows, results in {target}")


@app.command("self-check")
def self_check_cmd(
    vectors: Annotated[Path, typer.Option(help="Merged vectors.npy from embed-subset")],
    out_dir: Annotated[Path | None, typer.Option(help="New folder, default is timestamped")] = None,
    queries: int = 1000,
    seed: int = 0,
    qdrant_local: Annotated[bool, typer.Option(help="Also try the embedded Qdrant mode")] = False,
) -> None:
    """Does each product come back first when its own vector is the query? New folder only."""
    from datetime import datetime

    import numpy as np

    from bitesmart_recsys.bench.self_check import default_specs, self_check, write_self_check

    _settings()
    target = _new_path(out_dir or Path("bench_out") / f"selfcheck_{datetime.now():%Y%m%d_%H%M%S}")
    corpus = np.array(np.load(vectors, mmap_mode="r"), dtype=np.float32)
    results, summary = self_check(
        corpus,
        default_specs(qdrant_local),
        queries,
        seed,
        progress=lambda m: typer.echo(f"  {m}", err=True),
    )
    write_self_check(target, results, summary)
    typer.echo(f"{len(results)} rows, {summary}, results in {target}")


@app.command("build-quality-task")
def build_quality_task_cmd(
    subset: Path = Path("data/real/off_100k.jsonl"),
    pairs: Path = Path("data/real/pairs.jsonl"),
    out_dir: Annotated[Path | None, typer.Option(help="New folder, default is timestamped")] = None,
    queries: int = 1000,
    onnx_file: str | None = None,
    max_tokens: int = 128,
    embedder: Annotated[str | None, typer.Option(help="onnx, openai or hash")] = None,
) -> None:
    """Build the quality tasks over the whole subset and save them with their query vectors."""
    from datetime import datetime

    from bitesmart_recsys.bench.quality_bench import save_quality_tasks
    from bitesmart_recsys.data import read_pairs_jsonl
    from bitesmart_recsys.recsys import read_products

    target = _new_path(
        out_dir or Path("bench_out") / f"quality_tasks_{datetime.now():%Y%m%d_%H%M%S}"
    )
    products = read_products(subset)
    pair_list = read_pairs_jsonl(pairs)
    model = _embedder_for(onnx_file, max_tokens, embedder)
    save_quality_tasks(products, pair_list, model, target, queries)
    typer.echo((target / "tasks.json").read_text(encoding="utf-8"))
    typer.echo(f"tasks written to {target}")


@app.command("quality-bench")
def quality_bench_cmd(
    vectors: Annotated[Path, typer.Option(help="Merged vectors.npy from embed-subset")],
    tasks: Annotated[Path, typer.Option(help="Folder written by build-quality-task")],
    indexes: Annotated[str, typer.Option(help="Comma list of faiss, hnswlib, qdrant")] = "faiss",
    ids: Annotated[
        Path | None, typer.Option(help="ids.json of the vectors, to check the order")
    ] = None,
    out_dir: Annotated[Path | None, typer.Option(help="New folder, default is timestamped")] = None,
    qdrant_url: Annotated[str | None, typer.Option(envvar="BITESMART_QDRANT_URL")] = None,
) -> None:
    """Figure F5, quality metrics with exact search and approximate indexes side by side."""
    from datetime import datetime

    from bitesmart_recsys.bench.quality_bench import (
        load_quality_tasks,
        quality_specs,
        run_quality_benchmark,
    )

    _settings()
    target = _new_path(out_dir or Path("bench_out") / f"quality_{datetime.now():%Y%m%d_%H%M%S}")
    corpus = np.load(vectors)
    id_list = json.loads(ids.read_text(encoding="utf-8")) if ids else None
    name_task, name_vectors, sub_task = load_quality_tasks(tasks, len(corpus), id_list)
    names = [x for x in indexes.split(",") if x]
    specs = quality_specs(names, qdrant_url, target.name)
    rows = run_quality_benchmark(
        corpus,
        name_task,
        name_vectors,
        sub_task,
        specs,
        target,
        progress=lambda m: typer.echo(f"  {m}", err=True),
    )
    typer.echo((target / "report.md").read_text(encoding="utf-8"))
    typer.echo(f"{len(rows)} rows, results in {target}")


@app.command("combine-bench")
def combine_bench_cmd(
    run: Annotated[list[Path], typer.Option(help="A real-bench run folder, repeat for each run")],
    out_dir: Annotated[Path | None, typer.Option(help="New folder, default is timestamped")] = None,
) -> None:
    """Combine several real-bench runs into shared reports and figures. Writes a new folder."""
    from datetime import datetime

    from bitesmart_recsys.bench.combine import combine_runs

    _settings()
    target = out_dir or Path("bench_out") / f"combined_{datetime.now():%Y%m%d_%H%M%S}"
    combined = combine_runs(run, _new_path(target))
    for stage, rows in combined.items():
        typer.echo(f"{stage} {len(rows)} rows")
    typer.echo(f"results in {target}")


def _wait_for(client: httpx.Client, attempts: int = 90) -> dict[str, object]:
    for _ in range(attempts):
        try:
            response = client.get("/healthz")
            if response.status_code == 200:
                return dict(response.json())
        except httpx.HTTPError:
            pass
        time.sleep(2)
    raise typer.Exit(code=1)


@app.command()
def demo(
    api_url: Annotated[
        str, typer.Option(envvar="BITESMART_API_URL", help="Address of the running server")
    ] = "http://localhost:8000",
    model: Annotated[
        str | None,
        typer.Option(
            envvar="BITESMART_DEMO_MODEL",
            help="Model id to request, default is what the server serves",
        ),
    ] = None,
    catalog: CatalogOpt = Path("data/catalog.jsonl"),
    bench_n: int = 5000,
) -> None:
    """Exercise the running server end to end. Meant for `docker compose up`."""
    from bitesmart_recsys.bench import default_specs, make_clustered, run_benchmark, to_markdown
    from bitesmart_recsys.recsys import read_products

    settings = _settings()
    api_key = settings.api_key
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with httpx.Client(base_url=api_url, headers=headers, timeout=120) as client:
        health = _wait_for(client)
        model = model or str(health["model"])
        typer.echo(f"\n== 1. server is up: {health}")

        typer.echo("\n== 2. OpenAI-compatible /v1/embeddings")
        texts = ["greek yogurt with honey", "natural greek yoghurt", "chocolate bar with hazelnuts"]
        body = client.post("/v1/embeddings", json={"model": model, "input": texts}).json()
        vecs = np.array([d["embedding"] for d in body["data"]])
        typer.echo(f"dim={vecs.shape[1]} usage={body['usage']}")
        similar, different = vecs[0] @ vecs[1], vecs[0] @ vecs[2]
        typer.echo(
            f"cosine(yogurt, yoghurt)={similar:.3f}  cosine(yogurt, chocolate)={different:.3f}"
        )

        typer.echo("\n== 3. dynamic batching, 48 concurrent single-text requests")

        async def burst() -> None:
            async with httpx.AsyncClient(base_url=api_url, headers=headers, timeout=120) as ac:
                await asyncio.gather(
                    *(
                        ac.post("/v1/embeddings", json={"model": model, "input": f"product {i}"})
                        for i in range(48)
                    )
                )

        asyncio.run(burst())
        typer.echo(json.dumps(client.get("/metrics").json()["batcher"]))

        typer.echo("\n== 4. filtered semantic search, vegan and without milk allergen")
        search = client.post(
            "/v1/search",
            json={
                "query": "fruit yogurt",
                "k": 5,
                "constraints": {"forbidden_allergens": ["en:milk"], "dietary": {"vegan": True}},
            },
        ).json()
        for hit in search["hits"]:
            typer.echo(f"  {hit['similarity']:.3f}  {hit['product_name']}")

        typer.echo("\n== 5. substitution recommendation with hard constraints")
        products = read_products(catalog)
        source = next(p for p in products if p.categories_hierarchy[-1] == "en:fruit-yogurts")
        cfg = {
            "candidate_search": {
                "hard_constraints": {
                    "forbidden_allergens": ["en:milk"],
                    "dietary": {"vegan": True},
                    "source_nutrients": {"enforce": True, "sugars_lte_source": True},
                }
            },
            "category_transition": {"enabled": True},
        }
        rec = client.post(
            "/v1/recommend", json={"source_id": source.id, "top_n": 5, "config": cfg}
        ).json()
        typer.echo(
            f"source: {rec['source_name']} (sugars {source.nutriments['sugars_100g']} g/100g)"
        )
        for item in rec["items"]:
            typer.echo(
                f"  {item['score']:.3f}  {item['product_name']}  "
                f"sugars={item['nutriments'].get('sugars_100g')}  {item['reasons'][:1]}"
            )
        typer.echo(f"stats: {rec['stats']}")

    typer.echo(f"\n== 6. index benchmark on {bench_n} vectors")
    data = make_clustered(bench_n, 384, 100)
    qdrant_url = os.environ.get("BITESMART_QDRANT_URL")
    results = run_benchmark(data, default_specs(qdrant_url, qdrant_local=qdrant_url is None))
    typer.echo(to_markdown(results))
    typer.echo("demo finished")


if __name__ == "__main__":  # pragma: no cover
    app()
