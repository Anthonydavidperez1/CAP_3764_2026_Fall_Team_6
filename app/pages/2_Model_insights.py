"""Model insights page of the Streamlit app (Person 4).

Streamlit shows this file as a second page next to app/streamlit_app.py.
It reads only committed results, so it works without the raw data or the API:
    reports/tables/test_results.csv, test_errors_by_category.csv, feature_importance.csv
    reports/figures/08_model_comparison.png ... 11_feature_importance.png

Run the whole app from the repo root:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"

CATEGORY_NAMES = {
    "All_Beauty": "All Beauty",
    "Musical_Instruments": "Musical Instruments",
    "Industrial_and_Scientific": "Industrial & Scientific",
    "Toys_and_Games": "Toys & Games",
}


@st.cache_data
def load_tables() -> dict[str, pd.DataFrame]:
    """Read the result tables Person 3 committed to reports/tables/."""
    return {
        "test": pd.read_csv(TABLES / "test_results.csv"),
        "category": pd.read_csv(TABLES / "test_errors_by_category.csv"),
        "importance": pd.read_csv(TABLES / "feature_importance.csv"),
    }


def show_figure(name: str, caption: str) -> None:
    """Show one committed chart, or a note if it is missing."""
    path = FIGURES / f"{name}.png"
    if path.exists():
        st.image(str(path))
    else:
        st.warning(f"Chart {path.name} not found. Run `python -m src.viz models` to rebuild it.")
    st.caption(caption)


st.set_page_config(page_title="Model insights", page_icon="📊", layout="wide")
st.title("📊 Model insights")
st.write(
    "What the model learned about Amazon product ratings, from **1,175,407 products** "
    "in four categories (each with at least 5 ratings). All numbers come from the "
    "held-out test set of **235,082 products** that the model never saw during training."
)

try:
    t = load_tables()
except FileNotFoundError as err:
    st.error(f"Result tables not found ({err.filename}). Run the pipeline first: `python -m src.pipeline`.")
    st.stop()

# --- 1. Headline numbers -----------------------------------------------------
test = t["test"][t["test"]["split"] == "test"]
model = test[~test["model"].str.contains("Baseline")].iloc[0]
base = test[test["model"].str.contains("Baseline")].iloc[0]
cut = (1 - model["rmse"] / base["rmse"]) * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("Typical error (RMSE)", f"{model['rmse']:.2f} stars",
          delta=f"-{cut:.0f}% vs. guessing the average", delta_color="inverse")
c2.metric("Average error (MAE)", f"{model['mae']:.2f} stars")
c3.metric("Variation explained (R²)", f"{model['r2']:.2f}")
c4.metric("Baseline error", f"{base['rmse']:.2f} stars",
          help="A 'model' that predicts the average rating for every product.")

st.info(
    "**How to read a prediction:** the model is usually within about **±0.44 stars** of a "
    "product's real average rating. It explains about a quarter of the variation, because "
    "most of what drives a rating (product quality, customer experience) is not visible "
    "in the listing. Use it as an estimate, not a guarantee."
)

st.divider()

# --- 2. Four takeaways, each with its chart -------------------------------------
top = t["importance"].sort_values("rmse_increase_mean", ascending=False)
store_imp = float(top.loc[top["feature"] == "store", "rmse_increase_mean"].iloc[0])
price_imp = float(top.loc[top["feature"] == "log_price", "rmse_increase_mean"].iloc[0])

left, right = st.columns(2)
with left:
    st.subheader("1. The model beats guessing the average")
    show_figure("08_model_comparison",
                "Four models compared with 5-fold cross-validation. Tuned gradient boosting "
                "was best and was scored once on the test set.")
with right:
    st.subheader("2. Brand matters most, price barely matters")
    show_figure("11_feature_importance",
                f"Shuffling the brand (store) raises the error by {store_imp:.3f} stars; "
                f"shuffling price raises it by only {price_imp:.3f}.")

left, right = st.columns(2)
with left:
    st.subheader("3. Beauty products are the hardest to predict")
    show_figure("10_residuals_by_category",
                "Errors are centred on zero in every category (no category is over- or "
                "under-predicted), but All Beauty's errors are the widest.")
with right:
    st.subheader("4. The model plays it safe")
    show_figure("09_predicted_vs_actual",
                "Predictions cluster around 4–4.5 stars, so products with very low real "
                "ratings tend to be overestimated.")

st.divider()

# --- 3. Error by category table -------------------------------------------------
st.subheader("Prediction error by category")
cat = t["category"].copy()
cat["category"] = cat["category"].map(CATEGORY_NAMES).fillna(cat["category"])
cat = cat.rename(columns={
    "category": "Category", "rows": "Test products", "rmse": "RMSE (stars)",
    "mae": "MAE (stars)", "mean_residual": "Mean error (stars)", "mean_actual": "Mean rating",
})
st.dataframe(
    cat.style.format({"Test products": "{:,.0f}", "RMSE (stars)": "{:.2f}", "MAE (stars)": "{:.2f}",
                      "Mean error (stars)": "{:+.3f}", "Mean rating": "{:.2f}"}),
    hide_index=True,
)

# --- 4. What this means for sellers -------------------------------------------------
st.subheader("What this means for sellers and category managers")
st.markdown(
    "- **Invest in brand reputation and product quality**, not price cuts: price has almost "
    "no link to ratings.\n"
    "- **Watch All Beauty closely**: it has the lowest ratings and is the least predictable.\n"
    "- **Don't rely on the listing alone to spot problem products**: the model overestimates "
    "low-rated items, so use reviews and returns as early warnings.\n"
)

with st.expander("Limits of this model"):
    st.markdown(
        "- Trained on products with **at least 5 ratings**, so not meant for brand-new listings.\n"
        "- Shows **associations, not causes**: changing a listing will not necessarily change its rating.\n"
        "- 2023 snapshot of four categories; **Toys & Games is 59%** of the data.\n"
        "- Ratings come from **self-selected reviewers** and skew high (mean 4.27).\n"
        "- Store names are used as brand and are **not verified brands**.\n\n"
        "Full details: `reports/model_card.md`."
    )
