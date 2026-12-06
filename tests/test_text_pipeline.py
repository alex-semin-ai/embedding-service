from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from bitesmart_recsys.bench.quality import (
    _metrics,
    build_name_task,
    build_substitute_task,
    evaluate_name_search,
    evaluate_substitutes,
    make_noisy_name,
    normalize_name,
    top_k,
)
from bitesmart_recsys.bench.text_ablation import run_text_ablation
from bitesmart_recsys.cli import app
from bitesmart_recsys.data import (
    read_pairs,
    read_pairs_jsonl,
    select_labelled,
    write_pairs,
)
from bitesmart_recsys.data.text_variants import VARIANTS, build_text
from bitesmart_recsys.embedding import HashEmbedder
from bitesmart_recsys.embedding.shards import embed_texts, embed_to_shards, merge_shards
from bitesmart_recsys.recsys import generate_products, write_products

PRODUCT: dict[str, Any] = {
    "product_name": "  Greek   Yogurt Honey ",
    "categories_hierarchy": ["en:dairies", "en:yogurts", "en:greek-yogurts", "en:honey-yogurts"],
    "labels_tags": ["en:organic", "en:unknown", "en:organic", "fr:sans-gluten"],
    "allergens_hierarchy": ["en:milk"],
    "nutriments": {"energy-kcal_100g": 120.0, "proteins_100g": 8.25, "sugars_100g": "bad"},
    "nutriscore_grade": "b",
    "nova_group": 3,
}


# ---- text variants
def test_e1_is_the_cleaned_name() -> None:
    assert build_text(PRODUCT, "E1") == "Greek Yogurt Honey"


def test_e2_adds_category_tail_without_repeating_name_words() -> None:
    text = build_text(PRODUCT, "E2")
    assert text.startswith("Greek Yogurt Honey ")
    assert "dairies" in text
    assert "honey-yogurts" in text
    assert "en:" not in text


def test_e3_adds_labels_once_and_skips_noise() -> None:
    text = build_text(PRODUCT, "E3")
    assert text.count("organic") == 1
    assert "unknown" not in text
    assert "sans-gluten" in text
    assert " | " in text


def test_e4_adds_allergens_nutrients_and_quality() -> None:
    text = build_text(PRODUCT, "E4")
    assert "allergens: milk" in text
    assert "energy 120kcal" in text
    assert "protein 8.2g" in text or "protein 8.3g" in text
    assert "sugars" not in text  # a non numeric value is ignored
    assert text.endswith("nutriscore B, nova 3")


@pytest.mark.parametrize("variant", VARIANTS)
def test_variants_handle_empty_records(variant: Any) -> None:
    assert build_text({}, variant) == ""
    assert build_text({"product_name": "x"}, variant) == ""  # too short to be a name


def test_variants_grow_with_richness() -> None:
    lengths = [len(build_text(PRODUCT, v)) for v in VARIANTS]
    assert lengths == sorted(lengths)
    with pytest.raises(ValueError, match="unknown variant"):
        build_text(PRODUCT, "E9")  # type: ignore[arg-type]


# ---- shards
def texts(n: int = 23) -> list[str]:
    return [f"passage: product {i} " + "word " * (i % 7) for i in range(n)]


def test_embed_texts_keeps_input_order() -> None:
    model = HashEmbedder(dim=16)
    data = texts()
    assert np.allclose(embed_texts(model, data, batch_size=4), model.embed(data), atol=1e-6)


def test_shards_resume_and_merge(tmp_path: Path) -> None:
    model = HashEmbedder(dim=16)
    data = texts()
    out = tmp_path / "emb"
    assert embed_to_shards(model, data, out, shard_size=10, meta={"variant": "E1"}) == 3
    assert embed_to_shards(model, data, out, shard_size=10) == 0  # nothing left to do
    merged = merge_shards(out)
    assert np.allclose(np.load(merged), model.embed(data), atol=1e-6)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["rows"] == 23
    assert manifest["shards"] == 3
    assert manifest["variant"] == "E1"
    assert merge_shards(out) == merged  # a second merge changes nothing


def test_stopped_run_continues_from_missing_shard(tmp_path: Path) -> None:
    model = HashEmbedder(dim=16)
    data = texts()
    out = tmp_path / "emb"
    embed_to_shards(model, data, out, shard_size=10)
    first_copy = (out / "part_00000.npy").read_bytes()
    (out / "part_00001.npy").rename(tmp_path / "moved_away.npy")  # simulate a stopped run
    assert embed_to_shards(model, data, out, shard_size=10) == 1
    assert (out / "part_00000.npy").read_bytes() == first_copy  # untouched


def test_shards_refuse_changes_instead_of_overwriting(tmp_path: Path) -> None:
    model = HashEmbedder(dim=16)
    out = tmp_path / "emb"
    embed_to_shards(model, texts(), out, shard_size=10)
    with pytest.raises(ValueError, match="different"):
        embed_to_shards(model, texts(30), out, shard_size=10)
    (out / "part_00002.npy").write_bytes(b"")
    np.save(out / "part_00002.npy", np.zeros((2, 3), np.float32))
    with pytest.raises(ValueError, match="shape"):
        embed_to_shards(model, texts(), out, shard_size=10)


def test_merge_needs_every_shard(tmp_path: Path) -> None:
    out = tmp_path / "emb"
    embed_to_shards(HashEmbedder(dim=16), texts(), out, shard_size=10)
    (out / "part_00001.npy").rename(tmp_path / "gone.npy")
    with pytest.raises(FileNotFoundError):
        merge_shards(out)


# ---- pairs
def test_read_pairs_keeps_best_grade_and_skips_bad_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "pairs.csv"
    csv_path.write_text(
        "src_id,alt_id,quality_label\n"
        "001,20,good\n"
        "1,20,best\n"  # same pair for another profile, best grade wins
        "1,30,bad\n"
        "2,3,weird\n"
        "4,5,good,too,many\n"
        ",9,best\n",
        encoding="utf-8",
    )
    assert sorted(read_pairs(csv_path)) == [("1", "20", 3), ("1", "30", 0)]


def test_pairs_roundtrip_and_no_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl"
    assert write_pairs([("1", "2", 3), ("1", "4", 1)], path) == 2
    assert read_pairs_jsonl(path) == [("1", "2", 3), ("1", "4", 1)]
    with pytest.raises(FileExistsError):
        write_pairs([("9", "9", 0)], path)


def test_select_labelled_keeps_order() -> None:
    products = generate_products(10, seed=1)
    pairs = [(products[7].id, products[2].id, 3)]
    assert [p.id for p in select_labelled(products, pairs)] == [products[2].id, products[7].id]


# ---- metrics and tasks
def test_metrics_on_a_hand_computed_case() -> None:
    ranked = np.array([[3, 1, 2]])
    out = _metrics(ranked, [{1: 2, 2: 1}])
    assert out["mrr@10"] == pytest.approx(0.5)
    assert (out["hit@1"], out["hit@5"]) == (0.0, 1.0)
    assert out["recall@1"] == 0.0
    assert out["recall@5"] == 1.0
    dcg = 2 / np.log2(3) + 1 / np.log2(4)
    idcg = 2 / np.log2(2) + 1 / np.log2(3)
    assert out["ndcg@10"] == pytest.approx(dcg / idcg)


def test_top_k_orders_and_excludes() -> None:
    docs = np.eye(4, dtype=np.float32)
    queries = np.array([[0.9, 0.5, 0, 0], [0, 0, 1, 0]], dtype=np.float32)
    ranked = top_k(queries, docs, k=2)
    assert ranked[0].tolist() == [0, 1]
    assert ranked[1][0] == 2
    hidden = top_k(queries, docs, k=2, exclude=[0, 2])
    assert 0 not in hidden[0]
    assert 2 not in hidden[1]


def test_noisy_names_change_deterministically() -> None:
    a = make_noisy_name("Greek yogurt with honey", random.Random(1))
    b = make_noisy_name("Greek yogurt with honey", random.Random(1))
    assert a == b
    assert a != "Greek yogurt with honey"
    assert make_noisy_name("ab", random.Random(1)) == "ab"
    assert normalize_name("  Greek   YOGURT ") == "greek yogurt"


def test_name_task_counts_same_name_products_as_relevant() -> None:
    names = ["Skyr natural", "skyr  natural", "Oat drink", "Cola zero", "Cola classic"]
    task = build_name_task(names, n_queries=5, seed=3)
    assert len(task.rows) == 5
    skyr = task.rows.index(0)
    assert set(task.relevant[skyr]) == {0, 1}
    perfect = np.eye(5, dtype=np.float32)
    perfect[1] = perfect[0]  # the two same-name products share a vector
    metrics = evaluate_name_search(task, perfect[task.rows], perfect)
    assert metrics["mrr@10"] == 1.0
    assert metrics["hit@1"] == 1.0


def test_substitute_task_uses_only_pairs_inside_the_corpus() -> None:
    row_of = {"1": 0, "2": 1, "3": 2, "4": 3}
    pairs = [("1", "2", 3), ("1", "3", 1), ("1", "99", 3), ("4", "3", 1), ("2", "2", 3)]
    task = build_substitute_task(row_of, pairs)
    assert task.rows == [0]  # source 4 has only a weak alternative, 2 to 2 is itself
    assert task.relevant == [{1: 3, 2: 1}]


def test_substitute_evaluation_rewards_the_right_alternative() -> None:
    docs = np.array([[1, 0, 0], [0.95, 0.31, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    task = build_substitute_task({"a": 0, "b": 1, "c": 2, "d": 3}, [("a", "b", 3)])
    metrics = evaluate_substitutes(task, docs)
    assert metrics["mrr@10"] == 1.0
    assert metrics["recall@1"] == 1.0
    assert metrics["ndcg@10"] == pytest.approx(1.0)


def test_text_ablation_writes_a_new_folder(tmp_path: Path) -> None:
    products = generate_products(80, seed=5)
    leaf: dict[str, list[str]] = {}
    for p in products:
        leaf.setdefault(p.categories_hierarchy[-1], []).append(p.id)
    pairs = [(ids[0], other, 3) for ids in leaf.values() for other in ids[1:4]]
    out = tmp_path / "run"
    rows = run_text_ablation(products, pairs, HashEmbedder(dim=64), ["E1", "E2"], out, 30, 1)
    assert [r["variant"] for r in rows] == ["E1", "E2"]
    for name in ("results.csv", "report.md", "results.jsonl", "vectors_E1.npy", "vectors_E2.npy"):
        assert (out / name).exists()
    assert rows[0]["task_b_queries"] > 0
    assert 0.0 <= rows[0]["A_mrr@10"] <= 1.0
    assert "Text variant comparison" in (out / "report.md").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_text_ablation(products, pairs, HashEmbedder(dim=64), ["E1"], out)


# ---- command line
runner = CliRunner()


def test_cli_pipeline_end_to_end(tmp_path: Path) -> None:
    products = generate_products(60, seed=2)
    subset = tmp_path / "subset.jsonl"
    write_products(products, subset)
    csv_path = tmp_path / "pairs.csv"
    rows = ["src_id,alt_id,quality_label"]
    rows += [f"{products[i].id},{products[i + 1].id},best" for i in range(0, 40, 2)]
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    pairs = tmp_path / "pairs.jsonl"
    result = runner.invoke(app, ["build-pairs", "--csv", str(csv_path), "--out", str(pairs)])
    assert result.exit_code == 0, result.output
    again = runner.invoke(app, ["build-pairs", "--csv", str(csv_path), "--out", str(pairs)])
    assert again.exit_code == 1  # refuses to overwrite

    trial = runner.invoke(
        app, ["embed-trial", "--subset", str(subset), "--n", "20", "--embedder", "hash"]
    )
    assert trial.exit_code == 0, trial.output
    assert "texts/s" in trial.output

    run_dir = tmp_path / "ablation"
    ablation = runner.invoke(
        app,
        [
            "text-ablation",
            "--subset",
            str(subset),
            "--pairs",
            str(pairs),
            "--out-dir",
            str(run_dir),
            "--variants",
            "E1,E3",
            "--queries",
            "20",
            "--embedder",
            "hash",
        ],
    )
    assert ablation.exit_code == 0, ablation.output
    assert (run_dir / "report.md").exists()
    bad = runner.invoke(
        app,
        [
            "text-ablation",
            "--subset",
            str(subset),
            "--pairs",
            str(pairs),
            "--variants",
            "E7",
            "--embedder",
            "hash",
        ],
    )
    assert bad.exit_code == 1

    shards = tmp_path / "emb"
    embed = runner.invoke(
        app,
        [
            "embed-subset",
            "--subset",
            str(subset),
            "--variant",
            "E2",
            "--out-dir",
            str(shards),
            "--shard-size",
            "25",
            "--embedder",
            "hash",
        ],
    )
    assert embed.exit_code == 0, embed.output
    assert np.load(shards / "vectors.npy").shape == (60, 384)
    assert len(json.loads((shards / "ids.json").read_text(encoding="utf-8"))) == 60

    # resuming the same folder with the same subset is fine
    embed_args = [
        "embed-subset",
        "--subset",
        str(subset),
        "--variant",
        "E2",
        "--out-dir",
        str(shards),
        "--shard-size",
        "25",
        "--embedder",
        "hash",
    ]
    assert runner.invoke(app, embed_args).exit_code == 0
    # ids from another subset stop the command before any embedding
    (shards / "ids.json").write_text(json.dumps(["other"]), encoding="utf-8")
    other = runner.invoke(app, embed_args)
    assert other.exit_code == 1
    assert "belongs to another subset" in other.output


# ---- regression tests for the code review fixes
def test_noisy_name_is_never_the_original() -> None:
    for seed in range(300):
        for name in ("Cookies", "Aaaa bbbb", "Greek yogurt with honey", "Coca Cola zero"):
            assert normalize_name(make_noisy_name(name, random.Random(seed))) != normalize_name(
                name
            )


def test_nova_handles_infinite_text() -> None:
    assert build_text({"product_name": "Milk", "nova_group": "inf"}, "E4") == "Milk"


def test_ablation_rejects_empty_or_repeated_variants_before_creating_anything(
    tmp_path: Path,
) -> None:
    products = generate_products(30, seed=1)
    for bad in ([], ["E1", "E1"]):
        target = tmp_path / f"run_{len(bad)}"
        with pytest.raises(ValueError, match="without repeats"):
            run_text_ablation(products, [], HashEmbedder(dim=16), bad, target)  # type: ignore[arg-type]
        assert not target.exists()


def test_shards_refuse_to_resume_with_different_weights(tmp_path: Path) -> None:
    out = tmp_path / "emb"
    int8, fp32 = HashEmbedder(dim=16), HashEmbedder(dim=16)
    int8.onnx_file = "int8.onnx"  # type: ignore[attr-defined]
    fp32.onnx_file = "model.onnx"  # type: ignore[attr-defined]
    embed_to_shards(int8, texts(), out, shard_size=10)
    with pytest.raises(ValueError, match="onnx_file"):
        embed_to_shards(fp32, texts(), out, shard_size=10)


def test_leftover_temp_file_is_moved_aside_not_deleted(tmp_path: Path) -> None:
    out = tmp_path / "emb"
    out.mkdir()
    leftover = out / ".part_00001.tmp.npy"
    leftover.write_bytes(b"partial write from a crashed run")
    model = HashEmbedder(dim=16)
    assert embed_to_shards(model, texts(), out, shard_size=10) == 3
    stale = list(out.glob(".part_00001.tmp.npy.stale-*"))
    assert len(stale) == 1
    assert stale[0].read_bytes() == b"partial write from a crashed run"
    assert len(merge_shards(out).name) > 0


def test_substitute_task_carries_its_min_grade() -> None:
    task = build_substitute_task(
        {"a": 0, "b": 1, "c": 2}, [("a", "b", 3), ("a", "c", 2)], min_grade=3
    )
    assert task.min_grade == 3
    metrics = evaluate_substitutes(task, np.eye(3, dtype=np.float32))  # no ZeroDivisionError
    assert metrics["queries"] == 1.0
