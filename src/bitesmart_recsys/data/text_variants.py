"""Text variants for product embeddings, ported from the BiteSmart thesis (variants E1 to E4).

The thesis compared several ways to turn a product record into the text that is embedded.
The Open Food Facts subset used here has no ingredient text, no traces and no nutrient levels,
so E3 and E4 are the "lite" versions that use only what the subset contains.

E1  name
E2  name and the last four category levels
E3  E2 plus labels (the thesis version also adds ingredients)
E4  E3 plus allergens, compact nutrients, Nutri-Score and NOVA (the thesis version also adds
    traces and nutrient levels)
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any, Literal

Variant = Literal["E1", "E2", "E3", "E4"]
VARIANTS: tuple[Variant, ...] = ("E1", "E2", "E3", "E4")

_EMPTY = {
    "",
    "null",
    "none",
    "unknown",
    "undefined",
    "empty",
    "nan",
    "n/a",
    "na",
    "-",
    "--",
    "?",
    ".",
}
_NOISE = _EMPTY | {
    "en:",
    "fr:",
    "de:",
    "es:",
    "it:",
    "en:unknown",
    "en:none",
    "en:null",
    "en:empty",
}
_LANG_PREFIX = re.compile(r"^[a-z]{2,3}:")
_SPACES = re.compile(r"\s+")

# key, display name, unit
_NUTRIMENTS: tuple[tuple[str, str, str], ...] = (
    ("energy-kcal_100g", "energy", "kcal"),
    ("fat_100g", "fat", "g"),
    ("saturated-fat_100g", "saturated fat", "g"),
    ("carbohydrates_100g", "carbs", "g"),
    ("sugars_100g", "sugars", "g"),
    ("fiber_100g", "fiber", "g"),
    ("proteins_100g", "protein", "g"),
    ("salt_100g", "salt", "g"),
    ("sodium_100g", "sodium", "g"),
)


def _clean(value: Any, *, strip_prefix: bool = False, min_len: int = 1) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return ""
    text = _SPACES.sub(" ", str(value).strip())
    if text.lower() in _EMPTY:
        return ""
    if strip_prefix and _LANG_PREFIX.match(text.lower()):
        text = text.split(":", 1)[1].strip()
    return text if len(text) >= min_len else ""


def _tags(value: Any, *, max_items: int = 0) -> list[str]:
    """Clean, prefix-free, de-duplicated tag list."""
    raw = list(value) if isinstance(value, list | tuple) else []
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        text = _clean(item, strip_prefix=True)
        key = text.lower()
        if text and key not in _NOISE and key not in seen:
            seen.add(key)
            out.append(text)
    return out[:max_items] if max_items > 0 else out


def _category_tail(hierarchy: Any, levels: int = 4) -> list[str]:
    tags = _tags(hierarchy)
    return tags[-levels:] if len(tags) > levels else tags


def _nutriments_text(nutriments: Any) -> str:
    if not isinstance(nutriments, Mapping):
        return ""
    parts: list[str] = []
    for key, name, unit in _NUTRIMENTS:
        raw = nutriments.get(key)
        if raw is None:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isnan(value) or math.isinf(value):
            continue
        parts.append(
            f"{name} {int(value)}{unit}" if value == int(value) else f"{name} {value:.1f}{unit}"
        )
    return ", ".join(parts)


def _nutriscore(grade: Any) -> str:
    text = _clean(grade).lower()
    return text.upper() if text in {"a", "b", "c", "d", "e"} else ""


def _nova(group: Any) -> str:
    text = _clean(group)
    try:
        return str(int(float(text))) if text and 1 <= int(float(text)) <= 4 else ""
    except (ValueError, OverflowError):
        return ""


def _e1(product: Mapping[str, Any]) -> str:
    return _clean(product.get("product_name"), min_len=2)


def _e2(product: Mapping[str, Any]) -> str:
    name = _e1(product)
    name_words = {w.lower() for w in name.split()}
    tail = [
        t
        for t in _category_tail(product.get("categories_hierarchy"))
        if not {w.lower() for w in t.split()} <= name_words
    ]
    return " ".join(p for p in (name, ", ".join(tail)) if p)


def _dedup_blocks(name: str, product: Mapping[str, Any]) -> tuple[list[str], set[str]]:
    """Name, category tail and labels as blocks, skipping words that were already said."""
    seen = {w.lower() for w in name.split()}
    blocks = [name] if name else []
    tail = [t for t in _category_tail(product.get("categories_hierarchy")) if t.lower() not in seen]
    if tail:
        blocks.append(", ".join(tail))
        seen.update(t.lower() for t in tail)
    labels = [x for x in _tags(product.get("labels_tags"), max_items=15) if x.lower() not in seen]
    if labels:
        blocks.append(", ".join(labels))
        seen.update(x.lower() for x in labels)
    return blocks, seen


def _e3(product: Mapping[str, Any]) -> str:
    blocks, _ = _dedup_blocks(_e1(product), product)
    return " | ".join(blocks)


def _e4(product: Mapping[str, Any]) -> str:
    blocks, _ = _dedup_blocks(_e1(product), product)
    allergens = _tags(product.get("allergens_hierarchy"))
    if allergens:
        blocks.append("allergens: " + ", ".join(allergens))
    nutrients = _nutriments_text(product.get("nutriments"))
    if nutrients:
        blocks.append(nutrients)
    quality = []
    if grade := _nutriscore(product.get("nutriscore_grade")):
        quality.append(f"nutriscore {grade}")
    if nova := _nova(product.get("nova_group")):
        quality.append(f"nova {nova}")
    if quality:
        blocks.append(", ".join(quality))
    return " | ".join(b for b in blocks if b)


_BUILDERS = {"E1": _e1, "E2": _e2, "E3": _e3, "E4": _e4}


def build_text(product: Mapping[str, Any], variant: Variant) -> str:
    """Text to embed for one product. Add the model prefix (for E5 models 'passage: ') outside."""
    try:
        builder = _BUILDERS[variant]
    except KeyError:
        raise ValueError(f"unknown variant '{variant}', choose from {list(VARIANTS)}") from None
    return builder(product)
