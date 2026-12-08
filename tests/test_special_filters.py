"""The unusual filters of figure F6."""

from __future__ import annotations

import pytest

from bitesmart_recsys.bench.special_filters import (
    FILTER_NOTES,
    f3_operating_points,
    special_filters,
)
from bitesmart_recsys.indexes.filters import compute_mask

PAYLOADS = [
    {
        "nutriscore_grade": "a",
        "nova_group": 1,
        "countries_tags": ["en:france"],
        "allergens_hierarchy": [],
        "labels_tags": ["en:organic", "en:vegan"],
        "nutriments": {
            "proteins_100g": 25.0,
            "sugars_100g": 1.0,
            "salt_100g": 0.05,
            "energy-kcal_100g": 40.0,
        },
    },
    {
        "nutriscore_grade": "e",
        "nova_group": 4,
        "countries_tags": ["en:united-states"],
        "allergens_hierarchy": ["en:milk"],
        "labels_tags": [],
        "nutriments": {"proteins_100g": 2.0, "sugars_100g": 30.0},
    },
    {
        "nutriscore_grade": None,
        "nova_group": None,
        "countries_tags": [],
        "allergens_hierarchy": [],
        "labels_tags": [],
        "nutriments": {},
    },
]


def test_every_filter_has_a_note_and_the_baseline_is_empty() -> None:
    flt = special_filters()
    assert flt["none"] is None
    assert set(flt) - {"none"} == set(FILTER_NOTES)


def test_filters_match_the_expected_products() -> None:
    flt = special_filters()

    def hits(name: str) -> list[bool]:
        f = flt[name]
        assert f is not None
        return [bool(x) for x in compute_mask(PAYLOADS, f)]

    assert hits("nutriscore_a") == [True, False, False]
    assert hits("protein10_sugar5") == [True, False, False]  # unknown values never match
    assert hits("non_us") == [True, False, True]  # an exclusion keeps products with no data
    assert hits("no_milk_gluten_nuts") == [True, False, True]
    assert hits("organic_nutri_ab_non_us") == [True, False, False]


def test_operating_points_validate_their_input() -> None:
    assert [s.name for s in f3_operating_points(["faiss"], None, "r")][:2] == [
        "numpy_exact",
        "faiss_flat",
    ]
    with pytest.raises(ValueError, match="non-empty"):
        f3_operating_points([], None, "r")
    with pytest.raises(ValueError, match="server url"):
        f3_operating_points(["qdrant"], None, "r")
    qdrant = f3_operating_points(["qdrant"], "http://x:6333", "run1")[0]
    assert qdrant.build["collection"] == "bench_run1_f6"
    assert qdrant.build["payload_schema"]["nova_group"] == "integer"
