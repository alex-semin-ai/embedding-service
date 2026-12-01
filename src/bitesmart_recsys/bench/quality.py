"""Search quality metrics and the two evaluation tasks (exact search, no ANN involved).

Task A, find a product by a noisy name.
    The query is a product name with typos or a dropped word. Relevant results are all products
    that have the same normalised name, because several brands often sell a product with
    the same name and the search cannot tell them apart from the name alone.

Task B, find acceptable substitutes.
    The query is the source product. Relevant results are the alternatives that the thesis rated
    "better" or "best" (grade 2 or 3). The graded labels give nDCG. A product without a label is
    not proven irrelevant, so recall is a conservative estimate.

Definitions used in the tables
    MRR@K     mean of 1 / rank of the first relevant result within the top K (0 when none)
    hit@K     share of queries with at least one relevant result in the top K
    recall@K  mean of (relevant results in the top K) / (all relevant results)
    nDCG@K    graded gains (grade) with the usual log2 discount, normalised per query
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float32]
KS = (1, 5, 10)
TOP = 10


def normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().casefold())


def _corrupt(name: str, rng: random.Random) -> str:
    words = name.split()
    if len(words) >= 3 and rng.random() < 0.5:
        del words[rng.randrange(len(words))]
    text = " ".join(words)
    if len(text) >= 4:
        i = rng.randrange(len(text) - 1)
        kind = rng.choice(("swap", "delete", "double"))
        if kind == "swap":
            text = text[:i] + text[i + 1] + text[i] + text[i + 2 :]
        elif kind == "delete":
            text = text[:i] + text[i + 1 :]
        else:
            text = text[: i + 1] + text[i] + text[i + 1 :]
    return text


def make_noisy_name(name: str, rng: random.Random) -> str:
    """A typo and, for longer names, maybe a dropped word. The result always differs from the name.

    Names shorter than four characters are returned unchanged. A swap of two equal letters
    would leave the name as it was, so the corruption is retried a few times.
    """
    if len(name.strip()) < 4:
        return name
    for _ in range(20):
        text = _corrupt(name, rng)
        if normalize_name(text) != normalize_name(name):
            return text
    return name.strip()[:-1]


def top_k(
    queries: Matrix, docs: Matrix, k: int = TOP, exclude: Sequence[int] | None = None
) -> NDArray[np.int64]:
    """Exact top-k rows by inner product. `exclude[i]` is a row hidden from query i."""
    scores = queries @ docs.T
    if exclude is not None:
        scores[np.arange(len(queries)), np.asarray(exclude)] = -np.inf
    k = min(k, docs.shape[0])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
    return np.take_along_axis(part, order, axis=1).astype(np.int64)


def _metrics(
    ranked: NDArray[np.int64],
    relevant: Sequence[Mapping[int, int]],
) -> dict[str, float]:
    """Metrics over queries. `relevant[i]` maps a relevant row to its grade (at least 1)."""
    mrr, ndcg = [], []
    hits: dict[int, list[float]] = {k: [] for k in KS}
    recalls: dict[int, list[float]] = {k: [] for k in KS}
    for row, rel in zip(ranked, relevant, strict=True):
        found = [bool(rel.get(int(r))) for r in row]
        first = next((i for i, f in enumerate(found) if f), None)
        mrr.append(0.0 if first is None else 1.0 / (first + 1))
        for k in KS:
            hit = sum(found[:k])
            hits[k].append(float(hit > 0))
            recalls[k].append(hit / len(rel))
        gains = [rel.get(int(r), 0) for r in row]
        dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
        ideal = sorted(rel.values(), reverse=True)[:TOP]
        idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
        ndcg.append(dcg / idcg if idcg else 0.0)
    out = {
        "queries": float(len(ranked)),
        f"mrr@{TOP}": float(np.mean(mrr)),
        f"ndcg@{TOP}": float(np.mean(ndcg)),
    }
    for k in KS:
        out[f"hit@{k}"] = float(np.mean(hits[k]))
        out[f"recall@{k}"] = float(np.mean(recalls[k]))
    return out


ranking_metrics = _metrics  # public name for modules that rank with an index instead of top_k


@dataclass
class NameTask:
    """Task A queries, built once and shared by every text variant."""

    rows: list[int]
    texts: list[str]
    relevant: list[dict[int, int]]


def build_name_task(names: Sequence[str], n_queries: int = 1000, seed: int = 42) -> NameTask:
    rng = random.Random(seed)
    by_name: dict[str, list[int]] = {}
    for row, name in enumerate(names):
        by_name.setdefault(normalize_name(name), []).append(row)
    candidates = [r for r, n in enumerate(names) if len(n.strip()) >= 4]
    chosen = rng.sample(candidates, min(n_queries, len(candidates)))
    texts = [make_noisy_name(names[r], rng) for r in chosen]
    relevant = [{x: 1 for x in by_name[normalize_name(names[r])]} for r in chosen]
    return NameTask(rows=chosen, texts=texts, relevant=relevant)


def evaluate_name_search(
    task: NameTask, query_vectors: Matrix, doc_vectors: Matrix
) -> dict[str, float]:
    ranked = top_k(query_vectors, doc_vectors)
    return _metrics(ranked, task.relevant)


@dataclass
class SubstituteTask:
    rows: list[int]
    relevant: list[dict[int, int]]
    min_grade: int = 2


def build_substitute_task(
    row_of: Mapping[str, int],
    pairs: Collection[tuple[str, str, int]],
    min_grade: int = 2,
) -> SubstituteTask:
    """Sources with at least one alternative of grade `min_grade` or more inside the corpus."""
    graded: dict[int, dict[int, int]] = {}
    for src, alt, grade in pairs:
        if src in row_of and alt in row_of and grade >= 1 and row_of[src] != row_of[alt]:
            graded.setdefault(row_of[src], {})[row_of[alt]] = grade
    rows = sorted(r for r, rel in graded.items() if any(g >= min_grade for g in rel.values()))
    # recall and hit use only the strong alternatives, nDCG uses all grades as gains
    return SubstituteTask(rows=rows, relevant=[graded[r] for r in rows], min_grade=min_grade)


def evaluate_substitutes(task: SubstituteTask, doc_vectors: Matrix) -> dict[str, float]:
    min_grade = task.min_grade
    ranked = top_k(doc_vectors[task.rows], doc_vectors, exclude=task.rows)
    strong = [{r: g for r, g in rel.items() if g >= min_grade} for rel in task.relevant]
    out = _metrics(ranked, strong)
    graded = _metrics(ranked, task.relevant)
    out[f"ndcg@{TOP}"] = graded[f"ndcg@{TOP}"]
    return out
