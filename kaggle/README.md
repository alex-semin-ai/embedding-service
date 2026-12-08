# Running the index benchmark on Kaggle

The benchmark needs more RAM and CPU than a 3.4 GB laptop gives. A Kaggle notebook has about
30 GB of RAM and 4 CPU cores, so FAISS, hnswlib and Qdrant can all run on one machine.
No GPU is needed, because the vectors are already computed (E2, 100K products).

## What you need

- A Kaggle account with a verified phone number (Internet in notebooks needs it).
- The folder built by `kaggle/build_bundle.py` (about 210 MB).

## Steps

1. Build the bundle (once). The folder `bench_out/kaggle/bundle_20261122` was already built.
   To build a new one after code changes use a new folder name.

   ```bash
   uv run python kaggle/build_bundle.py --owner YOUR_KAGGLE_NAME --out bench_out/kaggle/bundle_NEW
   ```

2. On kaggle.com choose Create, then New Dataset. Upload the whole bundle folder and set it to
   Private. Wait until Kaggle finishes processing it.
3. Choose Create, then New Notebook. Use File, then Import Notebook, and pick
   `bitesmart_kaggle.ipynb` from the bundle folder. Or create an empty notebook and copy the
   three cells.
4. In the notebook sidebar choose Add Input and add your dataset.
5. In Settings set Internet to On. Set Accelerator to None.
6. Choose Save Version, then Save & Run All. This keeps running without your browser open.
7. When the run ends, open the version page, choose Output and download
   `bitesmart_results_<time>.zip`.

## What the run does

- Checks every file of the bundle against `MANIFEST.sha256`.
- Installs the code with pip (builds hnswlib, needs Internet).
- Runs `real-bench` once for each family, in this order, on the same machine.
  - faiss (numpy exact, FAISS Flat, HNSW, IVF)
  - hnswlib
  - qdrant (downloads the official server binary `v1.12.4`, the same version as
    `docker-compose.yml`, starts it, stops it at the end)
- Combines the runs into shared tables and figures.
- Writes `environment.json` into every run (CPU count, RAM, library versions).

A family that fails does not stop the others. A failed family keeps its partial rows in a
folder named `FAILED_...`.

## What to look at in the results

- `combined/f1_recall_latency`, recall@10 against latency for every index and parameter.
- `combined/f2_scaling`, latency and build time at 10K, 50K and 99K products.
- `combined/f3_filters`, latency and recall under random and category filters.
- Every run folder has `environment.json`. Say in the README that the numbers come from Kaggle.

## Things to know

- Latency, build time and memory depend on the machine. Kaggle CPUs are shared, so repeat a run
  if a number looks strange. Recall does not depend on the machine.
- Do not mix numbers from Kaggle with numbers from your PC in one chart. The earlier local FAISS
  and hnswlib runs stay as a separate record.
- The vectors were made on your PC with the int8 ONNX model, the same as the demo server.
- The Qdrant binary comes from the official GitHub release page. The run logs its SHA256 in
  `run.log`.
- If the Qdrant download fails, run the script with `--qdrant-url` and another archive address,
  or with `--families faiss,hnswlib` and run Qdrant later.
- Nothing is deleted. Kaggle keeps the output of every saved version.
- A GPU is only useful for making new embeddings (other text variants or models). The index
  search code runs on the CPU.

## Figure F5, search quality with approximate indexes

The same bundle can also run figure F5. It compares the quality of search results (MRR, hit@K,
recall@K, nDCG) for exact search, FAISS HNSW and IVF, hnswlib and Qdrant over the whole 100K corpus.

1. Build the quality tasks once on the computer that has the model. They hold the noisy name queries
   and their vectors, so Kaggle does not need the model.

   ```bash
   BITESMART_MODEL_NAME=intfloat/multilingual-e5-small uv run bitesmart build-quality-task --out-dir bench_out/quality_tasks_NEW --onnx-file onnx/model_qint8_avx512_vnni.onnx
   ```

2. Build a bundle that carries them.

   ```bash
   uv run python kaggle/build_bundle.py --owner YOUR_KAGGLE_NAME --quality-dir bench_out/quality_tasks_NEW --out bench_out/kaggle/bundle_NEW
   ```

3. Upload that folder as a new private dataset. Import `bitesmart_kaggle_quality.ipynb` as the notebook.
   Attach only the new dataset, so there is a single `BUNDLE.json` under `/kaggle/input`.
4. Set Internet to On and run it with Save Version, then Save & Run All. It takes about 15 minutes.
5. Download the zip. The folder `quality_E2_<time>` holds `report.md`, `results.csv` and `results.json`.

The runner option `--mode quality` runs F5 only, `--mode bench` runs figures F1 to F3 only (the default)
and `--mode all` runs both.

Exact search is not unique when products share a vector, because the order among equal scores is
arbitrary. Differences of about 0.01 between exact search and an approximate index are noise.
