"""Streamlit page. Run with: streamlit run src/bitesmart_recsys/ui/streamlit_app.py"""

import os

import streamlit as st

from bitesmart_recsys.ui.client import ApiClient

st.set_page_config(page_title="BiteSmart", layout="wide")
st.title("BiteSmart product substitution")

base_url = st.sidebar.text_input(
    "API URL", os.environ.get("BITESMART_API_URL", "http://localhost:8000")
)
api_key = st.sidebar.text_input("API key (optional)", type="password") or None
client = ApiClient(base_url, api_key)

try:
    info = client.health()
    st.sidebar.success(f"{info['index']} index, {info['catalog_size']} products")
except Exception as exc:  # the page must stay usable when the API is down
    st.sidebar.error(f"API not reachable: {exc}")
    st.stop()

search_tab, similar_tab = st.tabs(["Search", "Substitutes"])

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
