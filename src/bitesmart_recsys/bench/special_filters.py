"""Figure F6, unusual metadata filters on real embeddings.

F3 measured two clean filter families, random and category. Real shoppers combine rules
that are neither. This stage measures filters that are correlated with the vectors in
different ways, so each one stresses a different part of filtered search.

The indexes use the same settings as the operating points of F3, so the numbers can be
compared with F3 directly. Nothing is deleted or overwritten, the stage writes a new folder.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from bitesmart_recsys.indexes import Condition, Filter
from bitesmart_recsys.indexes.filters import AnyOf, compute_mask

from .real import REAL_PAYLOAD_SCHEMA, RealData, _jsonl_sink, environment_info
from .report import write_report
from .runner import IndexSpec, Result, run_benchmark

# The fields these filters use that the product schema does not index in Qdrant yet
SPECIAL_PAYLOAD_SCHEMA = {
    **REAL_PAYLOAD_SCHEMA,
    "nova_group": "integer",
    "nutriscore_grade": "keyword",
}

NUTRIENT = "nutriments."

# name -> (what it does, why it is interesting for an index)
FILTER_NOTES: dict[str, tuple[str, str]] = {
    "nutriscore_a": (
        "Nutri-Score is A",
        "63% of the survivors are plant based (25% of the catalog), a third fruit and vegetables",
    ),
    "nova_1": (
        "NOVA group 1, unprocessed food",
        "68% of the survivors are plant based, 20% cereals and potatoes, so they form dense groups",
    ),
    "nova4_and_nutri_a": (
        "NOVA 4 and Nutri-Score A together",
        "two labels that rarely agree, scattered survivors (plant based 35%, desserts 18%)",
    ),
    "protein10_sugar5": (
        "protein at least 10 g and sugar at most 5 g per 100 g",
        "a numeric range on two columns, meat 22% and plant based 20%",
    ),
    "protein20_sugar5_nova3": (
        "protein at least 20 g, sugar at most 5 g and NOVA at most 3",
        "three rules at once, 39% of the survivors are cheese and dairy",
    ),
    "salt_le_0.1": (
        "salt at most 0.1 g per 100 g",
        "a numeric limit, plant based 49%, snacks 26%, beverages 19%",
    ),
    "kcal_le_50": (
        "at most 50 kcal per 100 g",
        "a low energy limit, beverages 35%, plant based 50%, fruit and vegetables 30%",
    ),
    "non_us": (
        "not sold in the United States",
        "an exclusion (must_not) that keeps 21%, mixed survivors (plant based 35%, snacks 27%)",
    ),
    "no_milk_gluten_nuts": (
        "no milk, gluten or nuts in the allergens",
        "three exclusions at once, the typical shopper rule, keeps products with no allergen data",
    ),
    "organic": (
        "has the organic label",
        "a label spread over many categories (plant based 43%, snacks 22%)",
    ),
    "vegan_label": (
        "has the vegan label",
        "a rare label, plant based 49%, snacks 26%",
    ),
    "organic_nutri_ab_non_us": (
        "organic, Nutri-Score A or B, and not sold in the United States",
        "a label, an OR group and an exclusion, 80% of the survivors are plant based",
    ),
}


def special_filters() -> dict[str, Filter | None]:
    """The filters of F6, plus the no-filter baseline."""
    n = NUTRIENT
    return {
        "none": None,
        "nutriscore_a": Filter(must=(Condition("nutriscore_grade", "eq", "a"),)),
        "nova_1": Filter(must=(Condition("nova_group", "eq", 1),)),
        "nova4_and_nutri_a": Filter(
            must=(Condition("nova_group", "eq", 4), Condition("nutriscore_grade", "eq", "a"))
        ),
        "protein10_sugar5": Filter(
            must=(
                Condition(n + "proteins_100g", "gte", 10.0),
                Condition(n + "sugars_100g", "lte", 5.0),
            )
        ),
        "protein20_sugar5_nova3": Filter(
            must=(
                Condition(n + "proteins_100g", "gte", 20.0),
                Condition(n + "sugars_100g", "lte", 5.0),
                Condition("nova_group", "lte", 3.0),
            )
        ),
        "salt_le_0.1": Filter(must=(Condition(n + "salt_100g", "lte", 0.1),)),
        "kcal_le_50": Filter(must=(Condition(n + "energy-kcal_100g", "lte", 50.0),)),
        "non_us": Filter(must_not=(Condition("countries_tags", "eq", "en:united-states"),)),
        "no_milk_gluten_nuts": Filter(
            must_not=(Condition("allergens_hierarchy", "any", ("en:milk", "en:gluten", "en:nuts")),)
        ),
        "organic": Filter(must=(Condition("labels_tags", "eq", "en:organic"),)),
        "vegan_label": Filter(must=(Condition("labels_tags", "eq", "en:vegan"),)),
        "organic_nutri_ab_non_us": Filter(
            must=(
                Condition("labels_tags", "eq", "en:organic"),
                AnyOf(
                    (
                        Condition("nutriscore_grade", "eq", "a"),
                        Condition("nutriscore_grade", "eq", "b"),
                    )
                ),
            ),
            must_not=(Condition("countries_tags", "eq", "en:united-states"),),
        ),
    }


def f3_operating_points(
    indexes: Sequence[str], qdrant_url: str | None, run_id: str
) -> list[IndexSpec]:
    """The index settings that F3 used (the fastest setting with recall of 0.95 in F1)."""
    unknown = sorted(set(indexes) - {"faiss", "hnswlib", "qdrant"})
    if unknown or not indexes:
        raise ValueError(
            f"indexes must be a non-empty list of faiss, hnswlib, qdrant, got {list(indexes)}"
        )
    specs: list[IndexSpec] = []
    if "faiss" in indexes:
        specs += [
            IndexSpec("numpy_exact"),
            IndexSpec("faiss_flat"),
            IndexSpec("faiss_hnsw", {"m": 16, "ef_construction": 200}, [{"ef_search": 32}]),
            IndexSpec("faiss_ivf", {"nlist": 1024}, [{"nprobe": 16}]),
        ]
    if "hnswlib" in indexes:
        specs.append(IndexSpec("hnswlib", {"m": 16, "ef_construction": 200}, [{"ef_search": 32}]))
    if "qdrant" in indexes:
        if not qdrant_url:
            raise ValueError("the qdrant index needs a server url")
        build: dict[str, Any] = {
            "url": qdrant_url,
            "m": 16,
            "ef_construct": 200,
            "payload_schema": SPECIAL_PAYLOAD_SCHEMA,
            "recreate": False,
            "on_disk_payload": True,
            "collection": f"bench_{run_id}_f6",
        }
        specs.append(IndexSpec("qdrant", build, [{"hnsw_ef": 16}]))
    return specs


def run_special_filters(
    data: RealData,
    indexes: Sequence[str],
    out_dir: str | Path,
    qdrant_url: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[Result]:
    say = progress or (lambda _m: None)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=False)
    (root / "environment.json").write_text(
        json.dumps(environment_info(), indent=2), encoding="utf-8"
    )
    full = data.prefix(data.n)
    filters = special_filters()
    described = {
        name: {
            "rule": FILTER_NOTES[name][0] if name in FILTER_NOTES else "no filter",
            "why": FILTER_NOTES[name][1] if name in FILTER_NOTES else "baseline",
            "share": 1.0
            if flt is None
            else round(float(compute_mask(full.payloads, flt).mean()), 4),
        }
        for name, flt in filters.items()
    }
    (root / "filters.json").write_text(
        json.dumps(described, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    say(f"F6 unusual filters, {full.n} vectors, {len(filters) - 1} filters")
    specs = f3_operating_points(indexes, qdrant_url, root.name)
    rows = run_benchmark(
        full,
        specs,
        filters,
        progress=say,
        measure_memory=False,
        sink=_jsonl_sink(root / "partial_f6.jsonl"),
    )
    write_report(rows, root / "f6_special_filters")
    return rows
