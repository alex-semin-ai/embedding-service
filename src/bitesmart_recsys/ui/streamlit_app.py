"""Streamlit page. Run with: streamlit run src/bitesmart_recsys/ui/streamlit_app.py"""

import os

import streamlit as st

from bitesmart_recsys.ui import benchmarks
from bitesmart_recsys.ui.client import ApiClient

st.set_page_config(page_title="BiteSmart", layout="wide")
st.title("BiteSmart product substitution")

base_url = st.sidebar.text_input(
    "API URL", os.environ.get("BITESMART_API_URL", "http://localhost:8000")
)
api_key = st.sidebar.text_input("API key (optional)", type="password") or None
client = ApiClient(base_url, api_key)

search_tab, similar_tab, bench_tab = st.tabs(["Search", "Substitutes", "Benchmarks"])

with bench_tab:
    root = benchmarks.benchmark_dir()
    st.caption(f"Results read from {root} (set BITESMART_BENCH_DIR to use another folder)")
    recall_rows = benchmarks.load_stage("recall")
    if not recall_rows:
        st.info(
            "No benchmark results found. Run `bitesmart real-bench` or set BITESMART_BENCH_DIR."
        )
    else:
        points = benchmarks.recall_latency(recall_rows)
        st.subheader("Recall@10 against latency (no filter)")
        st.scatter_chart(
            benchmarks.to_series(points, "p50 ms", "recall@10", "index"),
            x="p50 ms",
            y="recall@10",
            color="index",
        )
        st.caption(
            "Up and to the left is better. Fastest setting of each index with recall >= 0.95"
        )
        st.dataframe(benchmarks.best_per_index(points))

        scaling_rows = benchmarks.load_stage("scaling")
        if scaling_rows:
            st.subheader("Latency against corpus size")
            st.line_chart(
                benchmarks.to_series(benchmarks.scaling(scaling_rows), "n", "p50 ms", "setting"),
                x="n",
                y="p50 ms",
                color="setting",
            )

        filter_rows = benchmarks.load_stage("filters")
        if filter_rows:
            st.subheader("Latency under a metadata filter")
            kind = st.radio("Filter kind", ["random", "category"], horizontal=True)
            effect = benchmarks.filter_effect(filter_rows, kind)
            left, right = st.columns(2)
            with left:
                st.caption("p50 latency (ms)")
                st.line_chart(
                    benchmarks.to_series(effect, "selectivity %", "p50 ms", "setting"),
                    x="selectivity %",
                    y="p50 ms",
                    color="setting",
                )
            with right:
                st.caption("recall@10")
                st.line_chart(
                    benchmarks.to_series(effect, "selectivity %", "recall@10", "setting"),
                    x="selectivity %",
                    y="recall@10",
                    color="setting",
                )

        quality_rows = benchmarks.load_stage("quality")
        if quality_rows:
            st.subheader("Search quality (MRR@10 and recall@10)")
            st.dataframe(benchmarks.quality_table(quality_rows))

try:
    info = client.health()
    st.sidebar.success(f"{info['index']} index, {info['catalog_size']} products")
except Exception as exc:  # the page must stay usable when the API is down
    st.sidebar.error(f"API not reachable: {exc}")
    api_up = False
else:
    api_up = True
if not api_up:  # the Benchmarks tab above works without the API
    for tab in (search_tab, similar_tab):
        tab.info("The API is not reachable (see the sidebar). The Benchmarks tab still works.")
    st.stop()

with search_tab:
    query = st.text_input("What are you looking for?", "greek yogurt")
    k = st.slider("Results", 1, 30, 10)
    vegan = st.checkbox("Vegan")
    lactose_free = st.checkbox("Lactose free")
    allergens = st.text_input("Exclude allergens (comma separated, e.g. en:milk)")
    if st.button("Search") and query.strip():
        excluded = [a.strip() for a in allergens.split(",") if a.strip()]
        st.dataframe(client.search(query, k, vegan, lactose_free, excluded))

with similar_tab:
    product_id = st.text_input("Product id")
    top_n = st.slider("Substitutes", 1, 20, 7)
    if st.button("Find substitutes") and product_id.strip():
        result = client.similar(product_id.strip(), top_n)
        st.caption(f"Source: {result['source_name']}")
        st.dataframe(
            [
                {
                    "name": i["product_name"],
                    "brand": i["brand"],
                    "similarity": i["similarity"],
                    "why": "; ".join(i["reasons"]),
                }
                for i in result["items"]
            ]
        )
