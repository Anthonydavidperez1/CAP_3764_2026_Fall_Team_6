"""Streamlit app for single and batch rating predictions (Person 2).

Start the API first, then the app, each from the repo root in its own window:
    uvicorn app.api:app
    streamlit run app/streamlit_app.py

The app only talks to the FastAPI service (app/api.py) over HTTP, so it holds no
model or feature logic itself. Set API_URL to point it at another address
(default http://127.0.0.1:8000). The "Model insights" page next to this one is
app/pages/2_Model_insights.py.
"""
from __future__ import annotations

import io
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
SAMPLE_CSV = Path(__file__).resolve().parent / "sample_products.csv"
TIMEOUT = 30  # seconds

CATEGORY_NAMES = {
    "All_Beauty": "All Beauty",
    "Industrial_and_Scientific": "Industrial & Scientific",
    "Musical_Instruments": "Musical Instruments",
    "Toys_and_Games": "Toys & Games",
}

START_HELP = (
    "The prediction service isn't running. Open a second **Anaconda Prompt**, then run:\n\n"
    "```\ncd <repo folder>\nconda activate amazon-reviews\nuvicorn app.api:app\n```\n\n"
    f"Wait for *Application startup complete*, then refresh this page. (Looking for it at `{API_URL}`.)"
)


class ApiDown(Exception):
    """The API could not be reached."""


class ApiError(Exception):
    """The API answered with an error, usually a 422 for bad input."""


def _error_text(resp: requests.Response) -> str:
    """Turn an API error into one readable line."""
    try:
        detail = resp.json().get("detail", resp.text)
    except ValueError:
        return resp.text
    if isinstance(detail, list):  # pydantic validation errors
        return "; ".join(f"{'.'.join(str(p) for p in d.get('loc', [])[1:])}: {d.get('msg')}"
                         for d in detail)
    return str(detail)


def call_api(method: str, path: str, **kwargs) -> requests.Response:
    try:
        resp = requests.request(method, f"{API_URL}{path}", timeout=TIMEOUT, **kwargs)
    except requests.exceptions.RequestException as err:
        raise ApiDown(str(err)) from err
    if resp.status_code >= 400:
        raise ApiError(_error_text(resp))
    return resp


@st.cache_data(ttl=30, show_spinner=False)
def _cached_health(url: str) -> dict:
    # Raises when the API is down; Streamlit doesn't cache exceptions, so the
    # page recovers on the next refresh once the API is started.
    return call_api("GET", "/health").json()


def get_health() -> dict | None:
    """Model version and test metrics from /health, or None if the API is down."""
    try:
        return _cached_health(API_URL)
    except (ApiDown, ApiError):
        return None


def stars(rating: float) -> str:
    full = int(round(rating))
    return "★" * full + "☆" * (5 - full)


# ---------------------------------------------------------------- header
st.set_page_config(page_title="Amazon Rating Predictor", page_icon="⭐", layout="wide")
st.title("⭐ Amazon Rating Predictor")
st.write(
    "Estimate a product's **average star rating (1–5)** from its listing: store, "
    "category, price, number of ratings and how detailed the listing is. "
    "Predict one listing, or upload a CSV to score many at once."
)

health = get_health()
if health is None:
    st.error(START_HELP)
    st.stop()

rmse = health.get("test_rmse")
c1, c2, c3 = st.columns(3)
c1.metric("Typical error (test RMSE)", f"± {rmse:.2f} stars" if rmse else "n/a")
c2.metric("Test MAE", f"{health['test_mae']:.2f} stars" if health.get("test_mae") else "n/a")
c3.metric("Model version", health.get("model_version", "n/a"))
st.caption("For listed products with at least 5 ratings. Not for brand-new listings. "
           "Predictions are estimates, not guarantees. See *Model insights* in the sidebar.")

tab_single, tab_batch = st.tabs(["Single prediction", "Batch prediction (CSV)"])

# ---------------------------------------------------------------- single
with tab_single:
    with st.form("listing"):
        title = st.text_input("Product title", "Wireless Earbuds, Bluetooth 5.3, 40H Playtime")
        left, right = st.columns(2)
        with left:
            store = st.text_input("Store / brand", "Anker")
            category = st.selectbox("Category", list(CATEGORY_NAMES),
                                    format_func=CATEGORY_NAMES.get)
            main_category = st.text_input("Main category (optional)", "",
                                          help="Amazon's top-level department; leave blank if unknown")
            price = st.number_input("Price in $ (optional)", min_value=0.0, value=24.99,
                                    step=1.0, format="%.2f")
            no_price = st.checkbox("No price listed")
            price_is_from = st.checkbox("Price is a 'from' price (several options)")
        with right:
            rating_number = st.number_input("Number of ratings (at least 5)", min_value=5,
                                            value=120, step=1)
            n_features = st.number_input("Bullet points", min_value=0, value=5, step=1)
            n_description = st.number_input("Description paragraphs", min_value=0, value=2, step=1)
            n_categories = st.number_input("Category path length", min_value=0, value=3, step=1,
                                           help="How many levels in the listing's category path")
            n_details = st.number_input("Product details entries", min_value=0, value=8, step=1)
        submitted = st.form_submit_button("Predict rating", type="primary")

    if submitted:
        listing = {
            "title": title, "store": store, "category": category,
            "main_category": main_category.strip() or None,
            "price": None if no_price else float(price), "price_is_from": price_is_from,
            "rating_number": int(rating_number), "n_features": int(n_features),
            "n_description": int(n_description), "n_categories": int(n_categories),
            "n_details": int(n_details),
        }
        try:
            result = call_api("POST", "/predict", json=listing).json()
        except ApiDown:
            st.error(START_HELP)
        except ApiError as err:
            st.error(f"The API couldn't use that listing: {err}")
        else:
            rating = result["predicted_rating"]
            st.markdown(f"## {stars(rating)} &nbsp; {rating:.2f} / 5")
            if rmse:
                st.info(f"This is an estimate: the typical error is about ± {rmse:.2f} stars, "
                        f"so the real average is likely between {max(1, rating - rmse):.1f} "
                        f"and {min(5, rating + rmse):.1f}.")

# ---------------------------------------------------------------- batch
with tab_batch:
    st.write("Upload a CSV with one listing per row. Use the template for the column names: "
             "`main_category`, `price` and `price_is_from` may be left blank.")
    if SAMPLE_CSV.exists():
        st.download_button("Download template (20 example listings)", SAMPLE_CSV.read_bytes(),
                           file_name="sample_products.csv", mime="text/csv")

    upload = st.file_uploader("Listings CSV", type="csv")
    if upload is not None:
        try:
            with st.spinner("Scoring listings..."):
                resp = call_api("POST", "/predict/batch-csv",
                                files={"file": (upload.name, upload.getvalue(), "text/csv")})
            results = pd.read_csv(io.BytesIO(resp.content))
        except ApiDown:
            st.error(START_HELP)
        except ApiError as err:
            st.error(f"The API couldn't score this file: {err}\n\n"
                     "Check the column names against the template.")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Listings scored", f"{len(results):,}")
            m2.metric("Average prediction", f"{results['predicted_rating'].mean():.2f} ★")
            m3.metric("Lowest prediction", f"{results['predicted_rating'].min():.2f} ★")
            first = ["predicted_rating", "title", "store", "category"]
            shown = results[first + [c for c in results.columns if c not in first]]
            st.dataframe(shown, use_container_width=True, hide_index=True,
                         column_config={"predicted_rating": st.column_config.NumberColumn(
                             "Predicted rating", format="%.2f ★")})
            st.download_button("Download results CSV", resp.content,
                               file_name="predictions.csv", mime="text/csv", type="primary")
