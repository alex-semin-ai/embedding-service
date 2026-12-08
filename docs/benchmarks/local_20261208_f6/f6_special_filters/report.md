# Index benchmark (recall@10 vs latency and memory)

Dataset size n=99000. Latency is per single query, queries run one after another.

## Filter `none` (selectivity 100.0%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 22.58 | 45.27 | 98.26 | 38 | 145.0 | n/a | 0.1 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.970 | 0.24 | 0.39 | 0.56 | 3807 | 158.7 | n/a | 29.7 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.960 | 0.60 | 0.96 | 1.32 | 1522 | 147.3 | n/a | 7.8 |
| numpy_exact | {} | {} | 1.000 | 14.50 | 22.29 | 29.14 | 65 | 145.0 | n/a | 0.0 |

## Filter `nutriscore_a` (selectivity 13.0%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 6.09 | 8.71 | 11.05 | 156 | 145.0 | n/a | 0.1 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.477 | 0.31 | 0.53 | 0.86 | 2873 | 158.7 | n/a | 29.7 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.735 | 0.32 | 0.66 | 1.58 | 2542 | 147.3 | n/a | 7.8 |
| numpy_exact | {} | {} | 1.000 | 13.02 | 16.71 | 19.24 | 74 | 145.0 | n/a | 0.0 |

## Filter `nova_1` (selectivity 10.7%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 4.97 | 6.46 | 9.41 | 192 | 145.0 | n/a | 0.1 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.411 | 0.28 | 0.54 | 0.90 | 3185 | 158.7 | n/a | 29.7 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.575 | 0.39 | 0.72 | 0.90 | 2316 | 147.3 | n/a | 7.8 |
| numpy_exact | {} | {} | 1.000 | 12.34 | 14.26 | 15.34 | 79 | 145.0 | n/a | 0.0 |

## Filter `nova4_and_nutri_a` (selectivity 3.6%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 2.40 | 3.50 | 5.27 | 391 | 145.0 | n/a | 0.1 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.331 | 0.30 | 0.46 | 0.71 | 3082 | 158.7 | n/a | 29.7 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.647 | 0.25 | 0.39 | 0.80 | 3570 | 147.3 | n/a | 7.8 |
| numpy_exact | {} | {} | 1.000 | 12.67 | 18.44 | 29.64 | 73 | 145.0 | n/a | 0.0 |

## Filter `protein10_sugar5` (selectivity 18.5%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 7.84 | 31.93 | 58.40 | 84 | 145.0 | n/a | 0.1 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.535 | 0.28 | 0.44 | 0.61 | 3285 | 158.7 | n/a | 29.7 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.706 | 0.35 | 0.71 | 1.42 | 2390 | 147.3 | n/a | 7.8 |
| numpy_exact | {} | {} | 1.000 | 13.64 | 16.81 | 19.46 | 72 | 145.0 | n/a | 0.0 |

## Filter `protein20_sugar5_nova3` (selectivity 4.0%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 2.19 | 3.21 | 4.44 | 415 | 145.0 | n/a | 0.1 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.261 | 0.29 | 0.46 | 1.12 | 3066 | 158.7 | n/a | 29.7 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.453 | 0.24 | 0.41 | 0.60 | 3746 | 147.3 | n/a | 7.8 |
| numpy_exact | {} | {} | 1.000 | 14.37 | 22.61 | 29.69 | 65 | 145.0 | n/a | 0.0 |

## Filter `salt_le_0.1` (selectivity 21.5%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 7.63 | 11.49 | 13.51 | 122 | 145.0 | n/a | 0.1 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.593 | 0.28 | 0.42 | 0.62 | 3289 | 158.7 | n/a | 29.7 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.804 | 0.39 | 0.78 | 1.35 | 2257 | 147.3 | n/a | 7.8 |
| numpy_exact | {} | {} | 1.000 | 14.48 | 24.21 | 35.98 | 63 | 145.0 | n/a | 0.0 |

## Filter `kcal_le_50` (selectivity 11.0%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 4.36 | 5.97 | 8.44 | 212 | 145.0 | n/a | 0.1 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.354 | 0.28 | 0.39 | 0.54 | 3415 | 158.7 | n/a | 29.7 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.573 | 0.26 | 0.46 | 0.57 | 3369 | 147.3 | n/a | 7.8 |
| numpy_exact | {} | {} | 1.000 | 14.42 | 35.21 | 68.86 | 56 | 145.0 | n/a | 0.0 |

## Filter `non_us` (selectivity 21.3%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 8.06 | 18.09 | 37.39 | 102 | 145.0 | n/a | 0.1 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.520 | 0.29 | 0.54 | 0.79 | 3092 | 158.7 | n/a | 29.7 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.815 | 0.33 | 0.94 | 2.23 | 2289 | 147.3 | n/a | 7.8 |
| numpy_exact | {} | {} | 1.000 | 13.24 | 16.14 | 19.14 | 74 | 145.0 | n/a | 0.0 |

## Filter `no_milk_gluten_nuts` (selectivity 44.4%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 12.67 | 17.64 | 22.75 | 74 | 145.0 | n/a | 0.1 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.815 | 0.30 | 0.51 | 0.74 | 2963 | 158.7 | n/a | 29.7 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.922 | 0.56 | 0.98 | 1.86 | 1624 | 147.3 | n/a | 7.8 |
| numpy_exact | {} | {} | 1.000 | 12.96 | 15.23 | 17.06 | 75 | 145.0 | n/a | 0.0 |

## Filter `organic` (selectivity 7.6%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 3.26 | 3.85 | 4.41 | 296 | 145.0 | n/a | 0.1 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.531 | 0.30 | 0.46 | 0.64 | 3126 | 158.7 | n/a | 29.7 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.833 | 0.29 | 0.48 | 0.67 | 3098 | 147.3 | n/a | 7.8 |
| numpy_exact | {} | {} | 1.000 | 12.62 | 15.08 | 16.87 | 77 | 145.0 | n/a | 0.0 |

## Filter `vegan_label` (selectivity 1.9%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 1.45 | 2.42 | 4.66 | 600 | 145.0 | n/a | 0.1 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.265 | 0.31 | 0.54 | 0.88 | 2862 | 158.7 | n/a | 29.7 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.625 | 0.24 | 0.46 | 0.66 | 3667 | 147.3 | n/a | 7.8 |
| numpy_exact | {} | {} | 1.000 | 12.17 | 13.50 | 14.56 | 81 | 145.0 | n/a | 0.0 |

## Filter `organic_nutri_ab_non_us` (selectivity 1.1%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 1.02 | 1.42 | 1.74 | 926 | 145.0 | n/a | 0.1 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.126 | 0.31 | 0.57 | 1.07 | 2822 | 158.7 | n/a | 29.7 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.322 | 0.23 | 0.33 | 0.57 | 3987 | 147.3 | n/a | 7.8 |
| numpy_exact | {} | {} | 1.000 | 12.36 | 15.70 | 17.96 | 77 | 145.0 | n/a | 0.0 |
