# Search quality with exact and approximate indexes

Corpus of 100000 products. Task A finds a product from a noisy name, task B finds alternatives rated better or best.
Definitions are in `bitesmart_recsys/bench/quality.py`.

| index | build params | search params | A MRR@10 | A hit@1 | A hit@10 | B MRR@10 | B hit@10 | B recall@10 | B nDCG@10 |
|---|---|---|---|---|---|---|---|---|---|
| numpy_exact | {} | {} | 0.652 | 0.582 | 0.805 | 0.018 | 0.039 | 0.014 | 0.012 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 16} | 0.408 | 0.372 | 0.480 | 0.018 | 0.040 | 0.014 | 0.012 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.461 | 0.417 | 0.548 | 0.018 | 0.040 | 0.014 | 0.013 |
| faiss_hnsw | {'m': 16, 'ef_construction': 200} | {'ef_search': 128} | 0.538 | 0.480 | 0.656 | 0.018 | 0.040 | 0.014 | 0.012 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 1} | 0.175 | 0.161 | 0.204 | 0.018 | 0.036 | 0.013 | 0.012 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 4} | 0.312 | 0.288 | 0.361 | 0.018 | 0.037 | 0.013 | 0.012 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 16} | 0.438 | 0.403 | 0.518 | 0.018 | 0.039 | 0.014 | 0.013 |
| faiss_ivf | {'nlist': 1024} | {'nprobe': 64} | 0.535 | 0.486 | 0.643 | 0.018 | 0.039 | 0.014 | 0.012 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 16} | 0.367 | 0.331 | 0.433 | 0.018 | 0.039 | 0.013 | 0.012 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 32} | 0.431 | 0.392 | 0.504 | 0.018 | 0.039 | 0.014 | 0.013 |
| hnswlib | {'m': 16, 'ef_construction': 200} | {'ef_search': 128} | 0.534 | 0.481 | 0.642 | 0.018 | 0.039 | 0.014 | 0.012 |
| qdrant | {'m': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'quality_quality_E2_20261122_153118'} | {'hnsw_ef': 16} | 0.436 | 0.390 | 0.524 | 0.018 | 0.038 | 0.013 | 0.012 |
| qdrant | {'m': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'quality_quality_E2_20261122_153118'} | {'hnsw_ef': 32} | 0.487 | 0.438 | 0.584 | 0.018 | 0.039 | 0.013 | 0.012 |
| qdrant | {'m': 16, 'ef_construct': 200, 'recreate': False, 'on_disk_payload': True, 'collection': 'quality_quality_E2_20261122_153118'} | {'hnsw_ef': 128} | 0.564 | 0.504 | 0.688 | 0.018 | 0.039 | 0.014 | 0.012 |

Exact search reference. A MRR@10 0.652, B nDCG@10 0.012.
