# Index benchmark (recall@10 vs latency and memory)

Dataset size n=10000, 50000, 99000. Latency is per single query, queries run one after another.

## Filter `none` (selectivity 100.0%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 1.09 | 2.06 | 4.16 | 799 | 14.7 | 15 | 0.0 |
| faiss_flat | {} | {} | 1.000 | 6.39 | 8.75 | 11.14 | 148 | 73.2 | 74 | 0.1 |
| faiss_flat | {} | {} | 1.000 | 12.20 | 13.94 | 16.94 | 80 | 145.0 | 145 | 0.1 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.984 | 0.14 | 0.19 | 0.23 | 6942 | 16.0 | 17 | 1.2 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.975 | 0.17 | 0.24 | 0.28 | 5568 | 80.1 | 81 | 9.9 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.970 | 0.19 | 0.30 | 0.56 | 4844 | 158.7 | 160 | 22.2 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.941 | 0.19 | 0.25 | 0.32 | 4969 | 16.2 | 37 | 0.8 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.957 | 0.33 | 0.46 | 0.57 | 2895 | 75.1 | 105 | 3.8 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.960 | 0.49 | 0.70 | 0.89 | 1939 | 147.3 | 200 | 7.8 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.986 | 0.13 | 0.26 | 0.36 | 6693 | 16.6 | 19 | 1.3 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.977 | 0.15 | 0.22 | 0.28 | 6144 | 82.8 | 88 | 10.4 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.966 | 0.16 | 0.24 | 0.29 | 5930 | 163.9 | 174 | 23.2 |
| numpy_exact | {} | {} | 1.000 | 0.55 | 0.89 | 1.32 | 1663 | 14.7 | 0 | 0.0 |
| numpy_exact | {} | {} | 1.000 | 4.26 | 4.91 | 5.59 | 230 | 73.2 | 0 | 0.0 |
| numpy_exact | {} | {} | 1.000 | 8.00 | 9.03 | 11.31 | 122 | 145.0 | 0 | 0.0 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f2_10000'} | {'hnsw_ef': 16} | 1.000 | 5.75 | 7.08 | 8.31 | 170 | n/a | 63 | 23.6 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f2_50000'} | {'hnsw_ef': 16} | 0.975 | 4.58 | 5.91 | 7.09 | 210 | n/a | 105 | 56.3 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f2_99000'} | {'hnsw_ef': 16} | 0.977 | 4.51 | 5.40 | 6.15 | 216 | n/a | 235 | 214.1 |
