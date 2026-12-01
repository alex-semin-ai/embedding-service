# Index benchmark (recall@10 vs latency and memory)

Dataset size n=99000. Latency is per single query, queries run one after another.

## Filter `none` (selectivity 100.0%)

| index | build params | search params | recall@10 | p50 ms | p95 ms | p99 ms | QPS | index MB | build RSS MB | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| faiss_flat | {} | {} | 1.000 | 12.20 | 14.26 | 18.95 | 80 | 145.0 | 145 | 0.1 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 16} | 0.935 | 0.12 | 0.19 | 0.23 | 7680 | 158.7 | 162 | 22.5 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.970 | 0.18 | 0.27 | 0.36 | 5196 | 158.7 | 162 | 22.5 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 64} | 0.984 | 0.28 | 0.39 | 0.46 | 3483 | 158.7 | 162 | 22.5 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 128} | 0.993 | 0.46 | 0.63 | 0.74 | 2121 | 158.7 | 162 | 22.5 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 256} | 0.997 | 0.82 | 1.12 | 1.29 | 1185 | 158.7 | 162 | 22.5 |
| faiss_hnsw | {'m': 32, 'ef_construction': 200} | {'ef_search': 16} | 0.949 | 0.14 | 0.22 | 0.27 | 6644 | 170.7 | 174 | 24.4 |
| faiss_hnsw | {'m': 32, 'ef_construction': 200} | {'ef_search': 32} | 0.974 | 0.20 | 0.30 | 0.35 | 4780 | 170.7 | 174 | 24.4 |
| faiss_hnsw | {'m': 32, 'ef_construction': 200} | {'ef_search': 64} | 0.986 | 0.30 | 0.45 | 0.54 | 3132 | 170.7 | 174 | 24.4 |
| faiss_hnsw | {'m': 32, 'ef_construction': 200} | {'ef_search': 128} | 0.995 | 0.54 | 0.86 | 1.05 | 1756 | 170.7 | 174 | 24.4 |
| faiss_hnsw | {'m': 32, 'ef_construction': 200} | {'ef_search': 256} | 0.997 | 0.89 | 1.30 | 1.50 | 1073 | 170.7 | 174 | 24.4 |
| faiss_hnsw | {'m': 64, 'ef_construction': 200} | {'ef_search': 16} | 0.949 | 0.16 | 0.25 | 0.34 | 5887 | 194.9 | 198 | 25.7 |
| faiss_hnsw | {'m': 64, 'ef_construction': 200} | {'ef_search': 32} | 0.978 | 0.21 | 0.32 | 0.38 | 4457 | 194.9 | 198 | 25.7 |
| faiss_hnsw | {'m': 64, 'ef_construction': 200} | {'ef_search': 64} | 0.988 | 0.32 | 0.48 | 0.56 | 3006 | 194.9 | 198 | 25.7 |
| faiss_hnsw | {'m': 64, 'ef_construction': 200} | {'ef_search': 128} | 0.995 | 0.54 | 0.82 | 1.00 | 1764 | 194.9 | 198 | 25.7 |
| faiss_hnsw | {'m': 64, 'ef_construction': 200} | {'ef_search': 256} | 0.998 | 0.92 | 1.37 | 1.58 | 1042 | 194.9 | 198 | 25.7 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 1} | 0.685 | 0.15 | 0.22 | 0.30 | 6092 | 147.3 | 201 | 7.7 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 4} | 0.877 | 0.22 | 0.31 | 0.38 | 4284 | 147.3 | 201 | 7.7 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.960 | 0.48 | 0.69 | 0.83 | 1962 | 147.3 | 201 | 7.7 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 64} | 0.994 | 1.40 | 1.80 | 2.08 | 694 | 147.3 | 201 | 7.7 |
| faiss_ivf | {'nlist': 256} | {'nprobe': 1} | 0.738 | 0.15 | 0.32 | 0.48 | 5502 | 146.2 | 206 | 1.7 |
| faiss_ivf | {'nlist': 256} | {'nprobe': 4} | 0.916 | 0.41 | 0.64 | 0.74 | 2317 | 146.2 | 206 | 1.7 |
| faiss_ivf | {'nlist': 256} | {'nprobe': 16} | 0.986 | 1.28 | 1.69 | 1.96 | 767 | 146.2 | 206 | 1.7 |
| faiss_ivf | {'nlist': 256} | {'nprobe': 64} | 0.999 | 4.61 | 5.33 | 5.90 | 216 | 146.2 | 206 | 1.7 |
| faiss_ivf | {'nlist': 4096} | {'nprobe': 1} | 0.615 | 0.39 | 0.48 | 0.60 | 2448 | 151.8 | 200 | 31.0 |
| faiss_ivf | {'nlist': 4096} | {'nprobe': 4} | 0.849 | 0.43 | 0.56 | 0.71 | 2226 | 151.8 | 200 | 31.0 |
| faiss_ivf | {'nlist': 4096} | {'nprobe': 16} | 0.943 | 0.51 | 0.61 | 0.72 | 1898 | 151.8 | 200 | 31.0 |
| faiss_ivf | {'nlist': 4096} | {'nprobe': 64} | 0.982 | 0.89 | 1.19 | 1.54 | 1071 | 151.8 | 200 | 31.0 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 16} | 0.929 | 0.13 | 0.29 | 0.52 | 6753 | 163.9 | 174 | 25.5 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.966 | 0.18 | 0.38 | 0.54 | 4856 | 163.9 | 174 | 25.5 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 64} | 0.985 | 0.27 | 0.43 | 0.60 | 3487 | 163.9 | 174 | 25.5 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 128} | 0.993 | 0.46 | 0.75 | 0.94 | 2057 | 163.9 | 174 | 25.5 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 256} | 0.996 | 0.78 | 1.20 | 1.51 | 1230 | 163.9 | 174 | 25.5 |
| hnswlib | {'m': 32, 'ef_construction': 200} | {'ef_search': 16} | 0.943 | 0.15 | 0.51 | 0.86 | 4836 | 182.0 | 186 | 27.2 |
| hnswlib | {'m': 32, 'ef_construction': 200} | {'ef_search': 32} | 0.971 | 0.22 | 0.63 | 1.16 | 3482 | 182.0 | 186 | 27.2 |
| hnswlib | {'m': 32, 'ef_construction': 200} | {'ef_search': 64} | 0.988 | 0.37 | 0.85 | 1.23 | 2308 | 182.0 | 186 | 27.2 |
| hnswlib | {'m': 32, 'ef_construction': 200} | {'ef_search': 128} | 0.995 | 0.55 | 1.01 | 1.36 | 1654 | 182.0 | 186 | 27.2 |
| hnswlib | {'m': 32, 'ef_construction': 200} | {'ef_search': 256} | 0.997 | 0.92 | 1.52 | 2.02 | 1030 | 182.0 | 186 | 27.2 |
| hnswlib | {'m': 64, 'ef_construction': 200} | {'ef_search': 16} | 0.948 | 0.15 | 0.33 | 0.60 | 5655 | 218.3 | 210 | 30.6 |
| hnswlib | {'m': 64, 'ef_construction': 200} | {'ef_search': 32} | 0.974 | 0.21 | 0.35 | 0.50 | 4463 | 218.3 | 210 | 30.6 |
| hnswlib | {'m': 64, 'ef_construction': 200} | {'ef_search': 64} | 0.989 | 0.32 | 0.52 | 0.61 | 2976 | 218.3 | 210 | 30.6 |
| hnswlib | {'m': 64, 'ef_construction': 200} | {'ef_search': 128} | 0.995 | 0.54 | 0.89 | 1.15 | 1757 | 218.3 | 210 | 30.6 |
| hnswlib | {'m': 64, 'ef_construction': 200} | {'ef_search': 256} | 0.997 | 1.02 | 1.83 | 2.43 | 906 | 218.3 | 210 | 30.6 |
| numpy_exact | {} | {} | 1.000 | 7.89 | 9.28 | 11.87 | 124 | 145.0 | 0 | 0.0 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f1_m16'} | {'hnsw_ef': 16} | 0.978 | 4.54 | 5.53 | 6.14 | 214 | n/a | 256 | 227.4 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f1_m16'} | {'hnsw_ef': 32} | 0.990 | 4.89 | 5.75 | 6.51 | 200 | n/a | 256 | 227.4 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f1_m16'} | {'hnsw_ef': 64} | 0.997 | 5.33 | 6.27 | 6.90 | 184 | n/a | 256 | 227.4 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f1_m16'} | {'hnsw_ef': 128} | 0.999 | 6.20 | 7.00 | 7.59 | 160 | n/a | 256 | 227.4 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f1_m16'} | {'hnsw_ef': 256} | 1.000 | 7.75 | 9.40 | 10.61 | 127 | n/a | 256 | 227.4 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 32, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f1_m32'} | {'hnsw_ef': 16} | 0.986 | 4.87 | 5.92 | 6.74 | 202 | n/a | 236 | 203.2 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 32, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f1_m32'} | {'hnsw_ef': 32} | 0.994 | 5.08 | 5.96 | 6.46 | 194 | n/a | 236 | 203.2 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 32, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f1_m32'} | {'hnsw_ef': 64} | 0.998 | 5.76 | 6.73 | 7.50 | 172 | n/a | 236 | 203.2 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 32, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f1_m32'} | {'hnsw_ef': 128} | 1.000 | 6.63 | 7.92 | 8.77 | 149 | n/a | 236 | 203.2 |
| qdrant | {'url': 'http://127.0.0.1:6333', 'm': 32, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'bench_real_qdrant_E2_20261122_125825_f1_m32'} | {'hnsw_ef': 256} | 1.000 | 8.01 | 9.91 | 10.73 | 123 | n/a | 236 | 203.2 |
