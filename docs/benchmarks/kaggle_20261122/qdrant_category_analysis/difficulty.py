"""How far down the unfiltered ranking do the true filtered neighbours sit?

For every held-out query and filter, find the 10th best product that passes the filter, and
count how many products of the whole corpus (filter ignored) score higher. If that number is
small, a graph walk that looks at about ef candidates meets the answers early. If it is large,
the walk has to cross many products that the filter rejects.
"""

import json
import sys

import numpy as np

sys.path.insert(0, "src")
from bitesmart_recsys.bench.real import load_real_data, selectivity_ladder
from bitesmart_recsys.indexes.filters import compute_mask
from bitesmart_recsys.recsys import read_products

data = load_real_data("data/real/emb_E2/vectors.npy", "data/real/off_100k.jsonl", 1000)
ladder = selectivity_ladder(data.payloads)
masks = {k: compute_mask(data.payloads, f) for k, f in ladder.items() if f is not None}
tags = {
    "category_50pct": "en:snacks",
    "category_10pct": "en:frozen-foods",
    "category_1pct": "en:sweet-spreads",
    "category_0.1pct": "en:applesauces",
}
V = data.vectors
Q = data.queries
rank10 = {k: [] for k in masks}
for s in range(0, len(Q), 100):
    S = Q[s : s + 100] @ V.T
    for k, m in masks.items():
        Sm = np.where(m[None, :], S, -np.inf)
        t10 = np.partition(Sm, -10, axis=1)[:, -10]
        rank10[k].append((t10[:, None] < S).sum(1) + 1)
out = {}
for k, m in masks.items():
    r = np.concatenate(rank10[k])
    row = {
        "share": round(float(m.mean()), 4),
        "median_rank": int(np.median(r)),
        "p90_rank": int(np.percentile(r, 90)),
        "share_rank_gt_16": round(float((r > 16).mean()), 3),
        "share_rank_gt_100": round(float((r > 100).mean()), 3),
    }
    out[k] = row
# queries that belong to the filter's own category
products = read_products("data/real/off_100k.jsonl")
qcats = [set(p.categories_hierarchy) for p in products[-1000:]]
for k, tag in tags.items():
    inside = np.array([tag in c for c in qcats])
    r = np.concatenate(rank10[k])
    out[k]["queries_inside_category"] = round(float(inside.mean()), 3)
    if inside.any():
        out[k]["median_rank_inside"] = int(np.median(r[inside]))
    out[k]["median_rank_outside"] = int(np.median(r[~inside]))
sys.stdout.write(json.dumps(out, indent=1) + "\n")
