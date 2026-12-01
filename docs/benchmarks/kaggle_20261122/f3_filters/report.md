# Index benchmark (recall@10 vs latency and memory)

Dataset size n=99000. Latency is per single query, queries run one after another.

## Filter `none` (selectivity 100.0%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 11.86 | 13.53 | 16.71 | 82 | 145.0 | n/a | 0.2 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.970 | 0.17 | 0.25 | 0.32 | 5464 | 158.7 | n/a | 22.2 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.960 | 0.48 | 0.69 | 0.89 | 1987 | 147.3 | n/a | 7.9 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.966 | 0.16 | 0.24 | 0.28 | 5951 | 163.9 | n/a | 24.2 |
| numpy_exact | {} | {} | 1.000 | 7.89 | 9.67 | 13.05 | 122 | 145.0 | n/a | 0.0 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f3'} | {'hnsw_ef': 16} | 0.984 | 4.76 | 6.21 | 7.17 | 202 | n/a | 264 | 305.6 |

## Filter `random_50pct` (selectivity 50.0%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 10.83 | 11.72 | 12.58 | 91 | 145.0 | n/a | 0.2 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.967 | 0.23 | 0.34 | 0.49 | 3989 | 158.7 | n/a | 22.2 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.954 | 0.43 | 0.59 | 0.70 | 2208 | 147.3 | n/a | 7.9 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.986 | 0.35 | 0.53 | 0.62 | 2709 | 163.9 | n/a | 24.2 |
| numpy_exact | {} | {} | 1.000 | 9.32 | 10.56 | 13.85 | 105 | 145.0 | n/a | 0.0 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f3'} | {'hnsw_ef': 16} | 0.988 | 5.17 | 6.31 | 7.20 | 189 | n/a | 264 | 305.6 |

## Filter `random_10pct` (selectivity 9.9%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 3.24 | 3.89 | 4.44 | 301 | 145.0 | n/a | 0.2 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.767 | 0.23 | 0.31 | 0.41 | 4238 | 158.7 | n/a | 22.2 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.911 | 0.28 | 0.36 | 0.43 | 3494 | 147.3 | n/a | 7.9 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.997 | 1.20 | 1.75 | 2.02 | 809 | 163.9 | n/a | 24.2 |
| numpy_exact | {} | {} | 1.000 | 9.31 | 11.45 | 13.40 | 104 | 145.0 | n/a | 0.0 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f3'} | {'hnsw_ef': 16} | 1.000 | 7.09 | 8.31 | 9.44 | 139 | n/a | 264 | 305.6 |

## Filter `random_1pct` (selectivity 1.0%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 0.58 | 0.64 | 0.73 | 1707 | 145.0 | n/a | 0.2 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.216 | 0.23 | 0.36 | 0.47 | 4051 | 158.7 | n/a | 22.2 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.606 | 0.22 | 0.33 | 0.47 | 4243 | 147.3 | n/a | 7.9 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.998 | 8.66 | 12.97 | 14.93 | 111 | 163.9 | n/a | 24.2 |
| numpy_exact | {} | {} | 1.000 | 9.28 | 10.77 | 12.84 | 105 | 145.0 | n/a | 0.0 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f3'} | {'hnsw_ef': 16} | 1.000 | 4.60 | 5.68 | 6.35 | 212 | n/a | 264 | 305.6 |

## Filter `random_0.1pct` (selectivity 0.1%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 0.38 | 0.43 | 0.51 | 2576 | 145.0 | n/a | 0.2 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.033 | 0.23 | 0.41 | 0.49 | 3796 | 158.7 | n/a | 22.2 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.164 | 0.20 | 0.24 | 0.35 | 4834 | 147.3 | n/a | 7.9 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 1.000 | 62.80 | 74.84 | 83.68 | 16 | 163.9 | n/a | 24.2 |
| numpy_exact | {} | {} | 1.000 | 9.16 | 10.38 | 12.19 | 107 | 145.0 | n/a | 0.0 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f3'} | {'hnsw_ef': 16} | 1.000 | 4.19 | 5.01 | 5.77 | 234 | n/a | 264 | 305.6 |

## Filter `category_50pct` (selectivity 31.7%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 7.87 | 8.70 | 9.47 | 125 | 145.0 | n/a | 0.2 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.451 | 0.23 | 0.32 | 0.42 | 4215 | 158.7 | n/a | 22.2 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.523 | 0.26 | 0.69 | 0.82 | 2865 | 147.3 | n/a | 7.9 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.941 | 2.65 | 11.52 | 14.39 | 262 | 163.9 | n/a | 24.2 |
| numpy_exact | {} | {} | 1.000 | 9.28 | 10.56 | 13.79 | 105 | 145.0 | n/a | 0.0 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f3'} | {'hnsw_ef': 16} | 0.847 | 5.27 | 6.27 | 7.15 | 187 | n/a | 264 | 305.6 |

## Filter `category_10pct` (selectivity 9.7%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 3.22 | 3.78 | 4.55 | 304 | 145.0 | n/a | 0.2 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.269 | 0.22 | 0.31 | 0.38 | 4299 | 158.7 | n/a | 22.2 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.358 | 0.22 | 0.53 | 0.67 | 3806 | 147.3 | n/a | 7.9 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.958 | 5.66 | 15.49 | 19.53 | 153 | 163.9 | n/a | 24.2 |
| numpy_exact | {} | {} | 1.000 | 9.24 | 11.19 | 13.29 | 105 | 145.0 | n/a | 0.0 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f3'} | {'hnsw_ef': 16} | 1.000 | 6.74 | 7.83 | 8.76 | 147 | n/a | 264 | 305.6 |

## Filter `category_1pct` (selectivity 1.0%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 0.60 | 0.79 | 1.04 | 1590 | 145.0 | n/a | 0.2 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.059 | 0.23 | 0.34 | 0.50 | 4099 | 158.7 | n/a | 22.2 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.063 | 0.21 | 0.36 | 0.60 | 4277 | 147.3 | n/a | 7.9 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.989 | 22.68 | 50.69 | 60.68 | 41 | 163.9 | n/a | 24.2 |
| numpy_exact | {} | {} | 1.000 | 9.12 | 10.25 | 12.03 | 107 | 145.0 | n/a | 0.0 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f3'} | {'hnsw_ef': 16} | 1.000 | 4.71 | 5.89 | 6.64 | 207 | n/a | 264 | 305.6 |

## Filter `category_0.1pct` (selectivity 0.1%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 0.38 | 0.47 | 0.62 | 2520 | 145.0 | n/a | 0.2 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.014 | 0.22 | 0.32 | 0.40 | 4258 | 158.7 | n/a | 22.2 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.004 | 0.20 | 0.24 | 0.35 | 4834 | 147.3 | n/a | 7.9 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 1.000 | 47.13 | 79.22 | 92.67 | 22 | 163.9 | n/a | 24.2 |
| numpy_exact | {} | {} | 1.000 | 9.17 | 10.44 | 13.28 | 106 | 145.0 | n/a | 0.0 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f3'} | {'hnsw_ef': 16} | 1.000 | 4.20 | 5.23 | 5.71 | 232 | n/a | 264 | 305.6 |
