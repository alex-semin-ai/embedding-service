# BiteSmart RecSys

An OpenAI-compatible `/v1/embeddings` server with dynamic batching, a benchmark that compares
vector indexes (NumPy exact, FAISS Flat/HNSW/IVF, hnswlib, Qdrant) on recall@10 versus latency
and memory with metadata filters, and a product substitution recommender built on top of it.

The model is `intfloat/multilingual-e5-small` (384 dimensions). No model is trained here.

## The task

Given a grocery product the user wants to replace, return safe and sensible substitutes that
respect allergens, diets and nutrient limits. This needs three things that this project builds
and measures.

1. A fast embedding service that other tools can call with the standard OpenAI client.
2. A vector index that supports metadata filters, chosen with evidence instead of guesswork.
3. A recommender that treats allergens and diets as hard constraints, never as soft scores.

## Run the demo with one command

Requirements are Docker with Compose v2 and at least 2.5 GB of RAM available to Docker. The demo
was verified with exactly that on a 3.4 GB laptop.

The fastest way uses the published image from Docker Hub, which already contains the model.

```bash
docker compose --profile demo pull
docker compose --profile demo up --no-build --abort-on-container-exit --exit-code-from demo
```

To build the image from this source instead (several minutes, it compiles hnswlib and downloads the
model on the first start), run

```bash
docker compose --profile demo up --build --abort-on-container-exit --exit-code-from demo
```

This starts Qdrant and the API, waits until the model is loaded, and then runs a scripted tour.

1. Calls `/v1/embeddings` and prints cosine similarities.
2. Sends 48 concurrent single-text requests and prints the batching statistics.
3. Runs a filtered semantic search (vegan, no milk allergen).
4. Builds a substitution recommendation with hard constraints and prints the reasons.
5. Benchmarks the indexes on 5000 vectors, including the Qdrant server.

By default compose uses the int8 model (`onnx/model_qint8_avx512_vnni.onnx`, 120 MB). It is the same
model that produced the benchmark vectors, and it loads in about a minute on a small machine. To use
the fp32 model (470 MB, needs about 1 GB of free RAM) run
`BITESMART_ONNX_FILE=onnx/model.onnx docker compose --profile demo up --build ...` (PowerShell
`$env:BITESMART_ONNX_FILE="onnx/model.onnx"`).

With the published image the model is already inside. With `--build` the first start downloads it
into a Docker volume, and later starts reuse it.
To keep the server running and call it yourself, use `docker compose up -d --no-build` (after the
pull) or `docker compose up -d --build`, then

```bash
curl http://localhost:8000/v1/embeddings -H "Content-Type: application/json" \
  -d '{"model":"intfloat/multilingual-e5-small","input":["greek yogurt","шоколадный батончик"]}'
```

Or with the official SDK, unchanged.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
result = client.embeddings.create(model="intfloat/multilingual-e5-small", input="oat drink")
print(len(result.data[0].embedding))  # 384
```

## Web app for trying the service (no Docker)

The API serves a small web app at `/` (also `/ui`). It works like a real food shop helper.

- Search by name or describe a product in any language. The header search suggests products as you type.
- Every result opens a product page with Nutri-Score, NOVA group, allergens, labels, a nutrition table with
  traffic lights, ingredients and categories.
- Each product page lists better swaps, checked against "My rules" (vegan, lactose free, never contains
  chosen allergens, same category, not worse in sugar, salt, fat and energy). Swaps show the match percentage
  and what changes, for example "sugars -8 g". Click any swap to open it and walk on.
- "Compare" puts a product and a swap side by side with a plain summary, and warns when the swap adds an allergen.
- Save products with the heart, copy the saved list, switch light and dark theme. Rules, saved items and
  recently viewed items are kept in the browser.

```bash
powershell -File .un_local.ps1
```

By default the script serves the real 100,000 product Open Food Facts subset. The vectors made earlier
by `embed-subset` are loaded from `data/real/emb_E2/vectors.npy`, so nothing is embedded at start,
and the HNSW index is built in about a minute. The page opens by itself when the server is ready.
`-Small` uses the 2,000 product synthetic catalog instead. The same page is available from the Docker
image at `http://localhost:8000/ui`.

The server options behind it are `--catalog`, `--vectors` (saved vectors, checked against `ids.json`) and
`--index`. The app uses `GET /products?q=`, `GET /products/{id}` and `POST /products/lookup` for product data, and the
existing `/v1/search` and `/v1/recommend` for the swaps. The files are in `src/bitesmart_recsys/api/static`.

Data limits. The subset has no brands and little ingredient text, and 79% of it is US products.
Many products have no allergen or label data, so a product without data cannot be excluded by a rule.
Adding a product through the page rebuilds the whole index, which takes about a minute at this size.

## More API routes and the Streamlit page

| Route | What it does |
|---|---|
| `GET /search?q=...&k=10&vegan=true&exclude_allergen=en:milk` | Filtered semantic search with query parameters. |
| `GET /similar/{id}?k=7` | Substitutes for a catalog product, with reasons. |
| `POST /index/add` | Embeds and adds up to 500 products, then rebuilds the index. Existing ids give 409. |

The same search is available as `POST /v1/search` with a JSON body. A small web page calls these routes.

```bash
uv sync --extra ui
uv run streamlit run src/bitesmart_recsys/ui/streamlit_app.py
```

The Streamlit page has three tabs. Search and Substitutes call the API (address from `BITESMART_API_URL`).
Benchmarks draws recall@10 against latency, latency against corpus size (10K, 50K and the full 99K corpus) and latency
under metadata filters, plus the MRR table, from the CSV files in `docs/benchmarks/kaggle_20261122`.
Set `BITESMART_BENCH_DIR` to show another run.

## Local development

```bash
uv sync --extra report          # add --extra ann for hnswlib (needs a C++ compiler)
uv run pre-commit install
make check                      # ruff, mypy strict, pytest with coverage gate 70%
uv run bitesmart --help
```

Every `bitesmart bench` and `real-bench` run writes `results.csv`, `results.json` and
`results.parquet` (pyarrow comes with the `report` extra). To track runs in MLflow, install
`--extra tracking` (the light `mlflow-skinny` client) and add `--mlflow`. The server comes from
`MLFLOW_TRACKING_URI`, and without it runs go to a local store in the project folder (ignored by git).
The client has no web UI. To browse local runs, use `uvx mlflow ui`. Metric names look like
`faiss_hnsw.m_16.ef_construction_200.ef_search_32.none.n_99000.recall_at_k`, one per setting, filter and size.

The `demo` command reads the server address from `BITESMART_API_URL` (default `http://localhost:8000`)
and the model id from `BITESMART_DEMO_MODEL` (default is the model the server reports).

| Command | What it does |
|---|---|
| `bitesmart serve --catalog data/catalog.jsonl --index faiss_hnsw` | Run the API |
| `bitesmart embed "text 1" "text 2"` | Embed locally and print the cosine matrix |
| `bitesmart bench --n 20000 --plots` | Index benchmark, writes CSV, JSON, Parquet, Markdown, PNG into a new `bench_out/bench_<time>` folder |
| `bitesmart bench-embed` | Throughput with and without dynamic batching |
| `bitesmart recommend <product id> --vegan --forbid-allergen en:milk` | Substitutes in process |
| `bitesmart generate-catalog --n 2000` | Seeded synthetic Open Food Facts style catalog |

Commands never replace existing output silently. `generate-catalog`, `build-subset` and `bench` stop
before doing any work if their output files exist, and replace them only with `--force`.
`embed-subset` resumes its own shard folder and stops if that folder holds the ids of another subset.
The other commands that write files always use a new path.

Settings come from `BITESMART_*` environment variables (or a `.env` file, see `.env.example`).
The application never has the model id or the server address in its code. They are settings.

| Variable | Meaning |
| --- | --- |
| `BITESMART_EMBEDDER_BACKEND` | `onnx` (model runs in this process), `openai` (model runs on a server reached over HTTP) or `hash` (offline test double) |
| `BITESMART_MODEL_NAME` | Model id. Required for `onnx` and `openai`. It is sent as `model` in the request |
| `BITESMART_ONNX_FILE` | ONNX file inside the model repository (only for `onnx`) |
| `BITESMART_EMBEDDINGS_URL` | Base URL of an OpenAI-compatible server, for example `http://embeddings:8000/v1` (only for `openai`) |
| `BITESMART_EMBEDDINGS_API_KEY` | Optional bearer token for that server |
| `BITESMART_DEFAULT_PREFIX` | Prefix added to search queries (`query: ` for e5 models) |

The Docker image sets the model id and the ONNX file as defaults. Compose runs two services from that
image. `embeddings` is the model server. `api` is the application, and it uses the `openai` backend, so
it reaches the model only over HTTP. To use another provider (vLLM, llama.cpp, a cloud API) set
`BITESMART_EMBEDDINGS_URL`, `BITESMART_EMBEDDINGS_API_KEY` and `BITESMART_MODEL_NAME`. No code changes.

Saved vectors only make sense with the model that made them. Next to `vectors.npy` there is a small
`probe.json` (one embedded sentence). At start the server embeds that sentence with the configured model
and refuses to start if the cosine is below 0.98. The int8 and fp32 files of one model give about 0.996.
`embed-subset` writes the probe itself. For vectors made earlier, add the probe without embedding the
catalog again (it re-embeds only 8 sample rows to prove the model):

```bash
uv run bitesmart stamp-vectors --vectors data/real/emb_E2/vectors.npy --onnx-file onnx/model_qint8_avx512_vnni.onnx
```

## Architecture

```mermaid
flowchart LR
    client[Client or OpenAI SDK] -->|/v1/embeddings| api
    client -->|/v1/search, /v1/recommend| api
    subgraph server[bitesmart serve]
        api[FastAPI] --> batcher[DynamicBatcher]
        batcher --> embedder[ONNX e5-small]
        api --> rec[Recommender]
        rec --> index[(VectorIndex interface)]
    end
    index --- numpy[NumPy exact]
    index --- faiss[FAISS Flat, HNSW, IVF]
    index --- hnswlib[hnswlib]
    index --- qdrant[(Qdrant server)]
```

More diagrams and the full reasoning are in [docs/architecture.md](docs/architecture.md).
The main decisions are summarised here.

| Decision | Why |
|---|---|
| ONNX Runtime instead of PyTorch | Smaller image, faster start. Pooling and normalisation are 10 lines with a test. |
| Dynamic batching with one asyncio worker | Many clients send one text. Merging them gives the model bigger batches. A bounded queue answers 429. |
| One `VectorIndex` interface and a neutral filter | Every backend is tested against the same reference and exact search. |
| Constraints are filters and are verified again | An approximate index must never leak an allergen. A test with a filter-ignoring index proves it. |
| Exact NumPy search as ground truth | recall@10 is computed against the exact result for the same filter. |
| Memory measured in a fresh process | In-process RSS is noisy. Qdrant is measured from its own metrics. |
| JSON logs, no `print` | Ruff rule `T20` enforces it. |

## Results

### Dynamic batching (real model, int8 variant, 32 concurrent clients, 192 requests)

| max batch | max wait ms | requests per s | p50 ms | p95 ms | mean batch |
|---|---|---|---|---|---|
| 1 (no batching) | 0 | 32.2 | 901 | 1627 | 1.0 |
| 8 | 5 | 64.1 | 470 | 558 | 8.0 |
| 32 | 10 | 87.3 | 381 | 428 | 32.0 |

Batching gives 2.7 times the throughput and less than half the p50 latency under load.
The numbers were measured on a small 3.4 GB laptop, so absolute values will differ elsewhere.

### Index comparison on a synthetic catalog (20 000 vectors, 384 d, 200 queries, single thread)

Full tables for five filters are in
[docs/benchmarks/index_benchmark_n20000.md](docs/benchmarks/index_benchmark_n20000.md).
A short extract follows.

| Index | Params | recall@10 no filter | recall@10 vegan + Finland (25%) | recall@10 rare filter (1.5%) | p50 ms (no filter) | Index MB |
|---|---|---|---|---|---|---|
| NumPy exact | | 1.000 | 1.000 | 1.000 | 153 | 29 |
| FAISS Flat | | 1.000 | 1.000 | 1.000 | 7 | 29 |
| FAISS HNSW | ef 16 | 0.820 | 0.588 | 0.256 | 0.44 | 34 |
| FAISS HNSW | ef 64 | 0.987 | 0.743 | 0.380 | 0.61 | 34 |
| FAISS HNSW | ef 256 | 1.000 | 0.771 | 0.442 | 1.58 | 34 |
| FAISS IVF | nprobe 8 | 0.716 | 0.502 | 0.211 | 0.25 | 30 |
| FAISS IVF | nprobe 32 | 0.999 | 0.763 | 0.419 | 0.36 | 30 |

### Index comparison on real Open Food Facts data (99,000 products, 1,000 held-out queries)

These are the main results. The corpus is 99,000 real products embedded with
`multilingual-e5-small` (int8, 384 d, text variant E2 which is the name plus the category tail).
The 1,000 queries are other products that are not in the corpus. All three index families ran
in one Kaggle session, so they share the same machine (4 CPU cores, 31 GB RAM, Python 3.13,
faiss-cpu 1.16.0, hnswlib 0.8.0, Qdrant server 1.12.4 with client 1.13.3). The machine is
saved in `environment.json`. The full tables, figures and the run log are in
[docs/benchmarks/kaggle_20261122](docs/benchmarks/kaggle_20261122).

How recall is measured. Recall@10 is computed against exact search that uses the same filter.
Many products have identical text, so they have identical vectors, and which of them reaches the
top 10 is arbitrary even for exact search. A returned product therefore counts as correct when its
exact similarity is not below the tenth exact result and it passes the filter. With this rule exact
search always scores 1.000, which the tables confirm.

Latency is per single query, queries run one after another, and each point is one run of 1,000
queries (not repeated). Qdrant is called over HTTP, so its latency includes the network round trip
and the JSON encoding. It is not comparable with the in-process libraries.

#### F1 recall@10 against latency, no filter

![recall against latency](docs/benchmarks/kaggle_20261122/f1_recall_latency/recall_latency_none.png)

| Index | Setting | recall@10 | p50 ms | p99 ms | Index MB | Build s |
|---|---|---|---|---|---|---|
| NumPy exact | | 1.000 | 7.9 | 11.9 | 145 | 0 |
| FAISS Flat | | 1.000 | 12.2 | 19.0 | 145 | 0.1 |
| FAISS HNSW | M 16, ef 32 | 0.970 | 0.18 | 0.36 | 159 | 22.5 |
| FAISS HNSW | M 16, ef 128 | 0.993 | 0.46 | 0.74 | 159 | 22.5 |
| FAISS HNSW | M 32, ef 256 | 0.997 | 0.89 | 1.50 | 171 | 24.4 |
| FAISS HNSW | M 64, ef 256 | 0.998 | 0.92 | 1.58 | 195 | 25.7 |
| FAISS IVF | nlist 1024, nprobe 16 | 0.960 | 0.48 | 0.83 | 147 | 7.7 |
| FAISS IVF | nlist 1024, nprobe 64 | 0.994 | 1.40 | 2.08 | 147 | 7.7 |
| hnswlib | M 16, ef 32 | 0.966 | 0.18 | 0.54 | 164 | 25.5 |
| hnswlib | M 16, ef 128 | 0.993 | 0.46 | 0.94 | 164 | 25.5 |
| hnswlib | M 32, ef 256 | 0.997 | 0.92 | 2.02 | 182 | 27.2 |
| Qdrant server | M 16, ef 16 | 0.978 | 4.54 | 6.14 | server +256 | 227 |
| Qdrant server | M 16, ef 128 | 0.999 | 6.20 | 7.59 | server +256 | 227 |

Index MB is the size of the index structure. For Qdrant the memory column is the growth of the
server process, and its build time includes the upload and the wait for the background index build.
The full grid is in `f1_recall_latency/report.md`. It has M 16, 32, 64 and ef 16 to 256 for the graph
indexes, and nlist 256, 1024, 4096 with nprobe 1 to 64 for IVF.

#### F2 latency and cost against dataset size

![scaling](docs/benchmarks/kaggle_20261122/f2_scaling/scaling.png)

Each index uses the setting that reached recall 0.95 at the full size. That is HNSW M 16 with ef 32,
IVF with nlist 1024 and nprobe 16, hnswlib M 16 with ef 32 and Qdrant M 16 with ef 16.

| Index | p50 ms at 10K | 50K | 99K | Build s at 10K | 50K | 99K |
|---|---|---|---|---|---|---|
| NumPy exact | 0.55 | 4.26 | 8.00 | 0 | 0 | 0 |
| FAISS Flat | 1.09 | 6.39 | 12.20 | 0.007 | 0.08 | 0.14 |
| FAISS HNSW | 0.137 | 0.171 | 0.188 | 1.2 | 9.9 | 22.2 |
| FAISS IVF | 0.19 | 0.33 | 0.49 | 0.8 | 3.8 | 7.8 |
| hnswlib | 0.131 | 0.155 | 0.161 | 1.3 | 10.4 | 23.2 |
| Qdrant server | 5.75 | 4.58 | 4.51 | 23.6 | 56.3 | 214 |

#### F3 latency and recall under metadata filters

![recall against selectivity](docs/benchmarks/kaggle_20261122/f3_filters/recall_vs_selectivity.png)
![latency against selectivity](docs/benchmarks/kaggle_20261122/f3_filters/latency_vs_selectivity.png)

There are two filter families. The random family keeps a hash bucket of the product id, so the
filter is unrelated to the vectors. The category family keeps one category tag, so the filter is
aligned with the vector clusters, which is the hard case. The share of products that pass is the
real share, listed in `filters.json`. The category filter nearest to 50% passes 31.7%.

recall@10 at the operating points

| Index | no filter | random 50% | random 10% | random 1% | random 0.1% | category 31.7% | category 9.7% | category 1% | category 0.1% |
|---|---|---|---|---|---|---|---|---|---|
| FAISS Flat (exact) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| FAISS HNSW | 0.970 | 0.967 | 0.767 | 0.216 | 0.033 | 0.451 | 0.269 | 0.059 | 0.014 |
| FAISS IVF | 0.960 | 0.954 | 0.911 | 0.606 | 0.164 | 0.523 | 0.358 | 0.063 | 0.004 |
| hnswlib | 0.966 | 0.986 | 0.997 | 0.998 | 1.000 | 0.941 | 0.958 | 0.989 | 1.000 |
| Qdrant server | 0.984 | 0.988 | 1.000 | 1.000 | 1.000 | 0.847 | 1.000 | 1.000 | 1.000 |

p50 latency in ms at the same operating points

| Index | no filter | random 10% | random 1% | random 0.1% | category 31.7% | category 9.7% | category 1% | category 0.1% |
|---|---|---|---|---|---|---|---|---|
| NumPy exact | 7.9 | 9.3 | 9.3 | 9.2 | 9.3 | 9.2 | 9.1 | 9.2 |
| FAISS Flat (exact) | 11.9 | 3.2 | 0.58 | 0.38 | 7.9 | 3.2 | 0.60 | 0.38 |
| FAISS HNSW | 0.17 | 0.23 | 0.23 | 0.23 | 0.23 | 0.22 | 0.23 | 0.22 |
| FAISS IVF | 0.48 | 0.28 | 0.22 | 0.20 | 0.26 | 0.22 | 0.21 | 0.20 |
| hnswlib | 0.16 | 1.2 | 8.7 | 62.8 | 2.6 | 5.7 | 22.7 | 47.1 |
| Qdrant server | 4.8 | 7.1 | 4.6 | 4.2 | 5.3 | 6.7 | 4.7 | 4.2 |

### General conclusions

- Exact against approximate search. Exact search is fast enough for small collections, because FAISS
  Flat takes 1.1 ms at 10K products. Its latency grows with the size (12.2 ms at 99K), while HNSW stays
  between 0.14 and 0.19 ms. At 99K products HNSW is about 65 times faster than FAISS Flat at recall 0.970,
  and about 25 times faster at recall 0.993. The price is a build of 22 s, 14 MB more memory and a recall
  that never reaches 1.000 in practice.
- The main HNSW setting is efSearch. Going from ef 16 to 256 moves recall from 0.935 to 0.997 and latency
  from 0.12 to 0.82 ms for M 16. A larger M helps only a little (0.949 against 0.935 at ef 16) and costs
  memory (195 MB at M 64 against 159 MB at M 16) and build time.
- IVF is cheaper to build (7.7 s against 22.5 s) but slower at the same recall. With nlist 1024 it needs
  nprobe 16 for 0.960 at 0.48 ms, while HNSW M 16 gives 0.970 at 0.18 ms.
- Effect of filtering. A filter that is applied inside the FAISS graph or list walk costs recall as soon
  as it is selective. HNSW falls to 0.77 when 10% of the products pass a random filter and to 0.45 when a
  category filter passes 31.7%. IVF behaves similarly. Latency gives no warning, because it stays flat
  while recall collapses.
- hnswlib keeps recall high under every filter (0.94 to 1.00) because it keeps walking the graph until it
  finds enough passing points. The cost is latency, which rises from 0.16 ms to 62.8 ms for a filter that
  passes 0.1%.
- Exact search with a filter gets faster as the filter gets more selective, because only the passing
  points are scored. FAISS Flat with an id selector takes 0.38 ms at 0.1% and 0.58 ms at 1%. That is faster
  than every approximate index that keeps its recall. For selective filters, exact filtered search is the
  best choice.
- Qdrant keeps recall at 1.000 for most filters, with 4 to 7 ms of latency that hardly depends on the
  filter. The one exception in this run is the category filter that passes 31.7%, where recall was 0.847
  at ef 16. The cause was not investigated. The server uses payload indexes and a planner that picks a
  strategy from the estimated number of passing points.
- Qdrant is slower per query because of the HTTP round trip and the JSON encoding. Even with a filter that
  passes only about 100 products the latency is 4.2 ms. In exchange it gives correct filtering,
  persistence and an API. Its build took 203 to 227 s including the background index.
- Quality is not the same as recall. On noisy name queries every approximate index loses a lot of MRR at
  the settings that look good in figure F1, and only a high ef or nprobe closes the gap (see F5).
- A short guide. For a small collection or very selective filters use exact search. For a large
  collection with weak filters use HNSW in process. If filters are common and results must be correct,
  use hnswlib for a small service or Qdrant for a shared service.
- Limits. One machine with a shared CPU. One run per point (the protocol planned three repeats and a
  median, which was not done). Latency measured one query at a time. Synthetic filters (a random bucket
  and category tags). Int8 vectors from a corpus that is 79% US products. The earlier local runs on a
  3.4 GB laptop show the same trends, for example the HNSW recall of 0.451 for the 31.7% category filter
  was the same on both machines, but they are kept apart because the hardware differs.

A note on earlier numbers. The first version of this README claimed that the Qdrant server keeps recall
near 1.0 under every filter, based on a 5,000 vector Docker demo. That demo probably measured a plain scan,
because Qdrant builds its HNSW index in the background and only above a size threshold, and the demo did
not wait for it. The code now waits until the index is built and fails if most of the collection is not
indexed. The synthetic results above and in `docs/benchmarks/index_benchmark_n5000_docker_qdrant.md` are
kept as history only.


## The recommender

Ported from the BiteSmart Product Substitution Recommender (thesis project). The pipeline is

1. Build an index filter from the user constraints (allergens, traces, vegan and other diets,
   same root category, country, absolute and source-relative nutrient limits).
2. Search the index with the source product vector and that filter.
3. Verify every candidate against the constraints again.
4. Score by similarity plus brand and category diversity, with an incremental diversity bonus.
5. Rerank with the category transition penalty and per-brand and per-category penalties.
6. Attach explanations and return the top N.

Not ported are the MongoDB ingestion and the CatBoost reranker, because they need the full Open
Food Facts dump and trained artifacts. The synthetic catalog has the same schema.

## Evaluation protocol and status (real Open Food Facts data)

### Data

| Source | What it gives |
|---|---|
| Substitution dataset from the thesis (pair files) | 12,254 distinct real products (2,924 sources and 9,608 alternatives) from five country pipelines (FR, DE, ES, US, IT). Original names, category hierarchy, allergens (52% of products), labels (53%), countries, nutrients, Nutri-Score and NOVA. About 53.6 thousand labelled pairs with graded labels bad, good, better, best. The pairs file in use has 30,589 unique pairs. |
| Open Food Facts subset | 100,000 products streamed from the filtered core file on the local disk with `bitesmart build-subset` (seed 42). 10,443 of the 12,256 labelled products are included. Output is `data/real/off_100k.jsonl` and it is not committed. |

Composition of the 100K subset. It is 79% US, 18.5% France, 3.7% Germany, 2.1% Spain and 1.7% Italy
(a product can carry several countries), so product names are mostly English. The core file holds 240,716
products and is 85% US, so the subset was sampled from it alone. It has 5,955 distinct leaf categories.
98.7% of products have a Nutri-Score, 97.9% a NOVA group, 93% all five nutrients and 70% allergens. It has no
brand and no ingredient text, and only 1.9% carry a vegan label and 2.5% a vegetarian label. The stats files
that came with the data are older than the data, so the counts here come from the data files themselves.

Known gaps. There is no brand, no ingredient text and no traces field. Vegan and vegetarian can only be read
from label tags. An empty allergen list cannot tell "none" from "unknown". About 40% of products have no fibre
value and 25% have no NOVA group. The clean files contain a few malformed rows, so they need tolerant parsing.

### Protocol that was run

- Dataset sizes 10K, 50K and 99K. The sets are nested prefixes of a shuffled corpus. The 1,000 held-out
  queries are the last 1,000 rows and are never in the corpus.
- Recall is measured against exact search with the same filter and counts ties as correct (see above).
- Latency is one query at a time after a warm-up of three queries, reported as p50, p95 and p99. One run per point.
- Grids. HNSW and hnswlib with M 16, 32, 64 and efSearch 16 to 256 (efConstruction 200). IVF with nlist 256,
  1024, 4096 and nprobe 1, 4, 16, 64. Qdrant with m 16 and 32 and hnsw_ef 16 to 256.
- Memory is the index structure size and the growth of a fresh process. Qdrant memory comes from the server
  metrics.
- Results are saved as CSV, JSON and Markdown, with the machine description next to them.
- The run on Kaggle is described in [kaggle/README.md](kaggle/README.md).

### Status of the figures

| Id | Figure or table | Status |
|---|---|---|
| F1 | recall@10 against p50 latency, every index and every parameter | Done, see above |
| F2 | latency, build time and size against dataset size (10K, 50K, 99K) | Done, see above |
| F3 | latency and recall against filter selectivity, two filter families | Done, see above |
| F4 | MRR and recall@K for the quality tasks | Done for the text variants with exact search, see below |
| F5 | the same quality metrics with exact search and the approximate indexes side by side | Done, see below |

### Quality tasks and results

Both tasks use exact search over the 10,443 labelled products, with the int8 model.

- **Task A, find a product by a noisy name.** The query is a product name with typos or dropped words and
  the right answers are the products with that same normalized name. Metrics are MRR@10 and hit@1, 5, 10.
- **Task B, find acceptable substitutes.** For each source product the alternatives rated better or best are
  relevant, using the graded labels from the thesis. Metrics are MRR@10, hit@K, recall@10 and nDCG@10.
  The candidates were pre-selected by the thesis pipeline, so an unlabelled product is not proven
  irrelevant, and the scores are conservative.

Four text variants were compared. E1 is the name only. E2 adds the category tail. E3 uses the name, the
category tail and the labels. E4 adds allergens, compact nutrients, Nutri-Score and NOVA.

| Variant | Tokens | A MRR@10 | A hit@1 | A hit@10 | B MRR@10 | B hit@10 | B recall@10 | B nDCG@10 |
|---|---|---|---|---|---|---|---|---|
| E1 | 11.2 | 0.924 | 0.890 | 0.978 | 0.026 | 0.063 | 0.022 | 0.018 |
| E2 | 33.7 | 0.761 | 0.678 | 0.917 | 0.037 | 0.073 | 0.026 | 0.027 |
| E3 | 45.5 | 0.794 | 0.714 | 0.942 | 0.036 | 0.076 | 0.028 | 0.027 |
| E4 | 69.1 | 0.811 | 0.737 | 0.946 | 0.030 | 0.065 | 0.021 | 0.020 |

What this shows. For finding a product by name the plain name (E1) is clearly the best, because extra
category text moves the vector away from the name. For finding substitutes the variants with category
text are better (nDCG@10 0.027 against 0.018). E2 was chosen for the benchmark by a rule fixed before the
run, the highest Task B nDCG@10 among E2 to E4, and E2 and E3 are almost tied. All Task B scores are very
low. Names and categories alone cannot find the substitutes chosen by the thesis pipeline within the top 10,
because those depend on nutrients and constraints that the text does not carry.

Embedding speed with the int8 CPU model was about 160 to 210 texts per second for E1 and about 90 for E2
(12 and 18 minutes for 100K products). Embedding the same text again gives a cosine near 0.996, because the
result of the int8 model depends slightly on the batch padding.

### Search quality with approximate indexes (F5)

The same two tasks, now over the whole 100K corpus (the 10,443 labelled products mixed with about
89,000 unlabelled ones) and answered by each index. The queries are the same for every index and the
metrics are computed from the result lists. The run was done on Kaggle, and the full table is in
[docs/benchmarks/kaggle_20261122/f5_quality](docs/benchmarks/kaggle_20261122/f5_quality).

Task A, find a product from a noisy name (1,000 queries)

| Index | Setting | MRR@10 | hit@1 | hit@10 |
|---|---|---|---|---|
| NumPy exact | | 0.652 | 0.582 | 0.805 |
| FAISS HNSW | M 16, ef 16 | 0.408 | 0.372 | 0.480 |
| FAISS HNSW | M 16, ef 32 | 0.461 | 0.417 | 0.548 |
| FAISS HNSW | M 16, ef 128 | 0.538 | 0.480 | 0.656 |
| FAISS IVF | nlist 1024, nprobe 1 | 0.175 | 0.161 | 0.204 |
| FAISS IVF | nlist 1024, nprobe 16 | 0.438 | 0.403 | 0.518 |
| FAISS IVF | nlist 1024, nprobe 64 | 0.535 | 0.486 | 0.643 |
| hnswlib | M 16, ef 16 | 0.367 | 0.331 | 0.433 |
| hnswlib | M 16, ef 128 | 0.534 | 0.481 | 0.642 |
| Qdrant server | M 16, ef 16 | 0.436 | 0.390 | 0.524 |
| Qdrant server | M 16, ef 32 | 0.487 | 0.438 | 0.584 |
| Qdrant server | M 16, ef 128 | 0.564 | 0.504 | 0.688 |

Task B, find acceptable substitutes (2,013 queries). Every index gives the same result as exact search.
MRR@10 is 0.018 everywhere, hit@10 is 0.036 to 0.040, recall@10 is 0.013 to 0.014 and nDCG@10 is 0.012 to 0.013.

What this shows.

- Approximate indexes lose a lot of quality on Task A. At the settings that gave recall 0.97 in figure F1
  (HNSW ef 32) the MRR@10 is 0.461 against 0.652 for exact search. Even at ef 128 it is 0.538.
- The reason is the type of query. In figure F1 the queries were products from the same collection, so they
  sit where the index has structure. A noisy name with a typo is embedded with the `query:` prefix and lies
  away from the product vectors, so the graph walk or the list choice misses neighbours that exact search finds.
  A local check on the same vectors with FAISS HNSW (M 16) shows it. Recall against exact search for product
  queries is 0.976 at ef 16 and 0.997 at ef 128, and for the noisy name queries it is 0.668 at ef 16, 0.919 at
  ef 128 and 0.975 at ef 512. So a recall number measured with in-collection queries is too optimistic for
  user queries, and a larger ef or nprobe is needed for them.
- The three graph indexes are close at the same effort, and Qdrant is a little better at the same ef
  setting (0.436 against 0.408 for FAISS HNSW at ef 16). The ef values of different libraries are not the
  same quantity, so this is not a ranking of the libraries.
- Task B does not change with the index. It uses a product from the collection as the query, which is the easy
  case for the index, and the scores are low for exact search too, so there is little left to lose.
- The corpus size matters for the exact result. With exact search Task A has MRR@10 0.652 over 100K products
  against 0.761 over the 10,443 labelled products, because there are more similar names. Task B has nDCG@10
  0.012 against 0.027.
- Exact search is not unique when products share a vector (2.2% of the products do), so differences of about
  0.01 between indexes are noise.

### Still to do

- Repeat each latency point three times and report the median.


## Quality, tests and CI

- About 250 tests, about 95% coverage (gate at 70%). Fixtures, parametrization over backends and filters,
  mocks for the ONNX runtime, the Qdrant server and MLflow, and a test with the official `openai` SDK.
- Four tests marked `@pytest.mark.slow` call the real int8 model (download of about 120 MB, skipped when
  offline). They are skipped by default and run with `uv run pytest -m slow --no-cov`.
- `ruff` for lint and format, `mypy --strict`, `pre-commit` with both.
- GitHub Actions in `.github/workflows`.
  - `ci.yml` runs lint, types, tests on Python 3.11 and 3.12, builds the Docker image and smoke tests it.
  - `docker-publish.yml` pushes the image to Docker Hub only after CI passed on `main`, with both model
    files (fp32 and int8) baked in. It needs the repository secrets `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`.
- `pre-commit` runs ruff and mypy from the project environment, so the versions match `uv.lock` and CI.

## Known limitations

- The first start needs network access to download the model, unless the image was built with
  `--build-arg PRELOAD_MODEL=true` (the published image is). The fp32 ONNX file is 470 MB and needs about
  1 GB of free RAM to load, so compose uses the int8 file (120 MB, slightly lower accuracy) by default.
- Embedded Qdrant (`:memory:`) is exact brute force. Only the Qdrant server is a fair HNSW comparison.
- The demo catalog served by the API and compose is synthetic. The index benchmark and the text
  comparison use real Open Food Facts products, a 100K subset that is 79% US and has no brand or ingredients.
- The benchmark was run once per point on a shared Kaggle CPU, with one query at a time. It shows relative
  behaviour, not production capacity. Qdrant is measured over HTTP, so its latency is not comparable with
  the in-process libraries.
- The vectors come from the int8 model. Embedding the same text again gives a cosine near 0.996 because the
  result depends slightly on the batch padding.
- Task B scores (finding the thesis substitutes from names and categories) are very low for every text variant.
- `POST /index/add` rebuilds the whole index (O(n)), which is fine for a demo catalog but not for production.
- The Streamlit page needs the `ui` extra. The page file itself is not covered by tests, its HTTP client and
  the benchmark data preparation are.
- The coverage number leaves out `cli.py`, `bench/plots.py` and `ui/streamlit_app.py` (thin wrappers that
  are checked by hand and by the CLI tests).
- With the `openai` backend the token usage in responses is an estimate (about 4 characters per token),
  because the remote server's tokenizer is not known. The `passage: ` prefix of the catalog texts is
  fixed in code, so a model that needs another prefix needs a re-embedded catalog.
- The service and the demo reach the model only through the HTTP API (compose does this with the `embeddings`
  service). Run alone, the service defaults to the in-process ONNX backend. The offline commands that build the
  benchmark data (`embed-subset`, `bench-embed`, `text-ablation`, `embed-trial`, `build-quality-task`,
  `embed`, `recommend`) load the same ONNX model in process on purpose, because they embed 100K texts in
  shards and must run on Kaggle without a server.
- Benchmark caveats. IVF with nlist 4096 is slightly under-trained on 99K points (FAISS warns), and the F2
  IVF point keeps nlist 1024 at 10K, so its recall there is lower. The hnswlib filtered search calls a Python
  function for every visited node, so part of its filtered latency is Python overhead. The hnswlib memory is
  an estimate from its formula, while FAISS memory is the serialized index size.
- No token-id inputs, no `dimensions` other than 384, and no request authentication beyond an
  optional static bearer key. The web app does not send that key, so it works only when no key is set.
- `POST /index/add` with the Qdrant backend recreates the collection, so searches during that rebuild can
  fail. With the in-process indexes a new index is built beside the old one and swapped in at the end.
- hnswlib has no wheels, so it is built from source (the Docker image does this). It is an optional extra.
- The `/v1/recommend` quality is judged by constraint safety tests, not by relevance labels.

## Layout

```text
src/bitesmart_recsys/
  api/         FastAPI app and OpenAI-compatible schemas
  embedding/   ONNX embedder, hash test double, dynamic batcher
  indexes/     VectorIndex interface, neutral filters, five backends
  recsys/      constraints, scoring, rerank, explanations, synthetic catalog
  bench/       dataset, runner, reports, Parquet and MLflow export, plots, embedding load test
  ui/          Streamlit page, its HTTP client and the benchmark tab data
  api/static/  the web app served at /
  cli.py       typer CLI
tests/         pytest suite
docs/          architecture and benchmark results
configs/       recommendation settings
```

## Docker image

The published image is public on Docker Hub as `seminaleksandr/bitesmart-recsys:latest`. It is built
by GitHub Actions after CI passes on `main`, and each build is also tagged `sha-<commit>`. Both model
files are baked in, so it starts without network access.

```bash
docker pull seminaleksandr/bitesmart-recsys:latest
```

To run only the API (synthetic catalog, FAISS HNSW index, the int8 model that is the image default) without compose, use

```bash
docker run --rm -p 8000:8000 seminaleksandr/bitesmart-recsys:latest
```

Then open `http://localhost:8000/` for the web app, or call `/v1/embeddings` as shown above.

