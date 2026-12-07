"""FastAPI service for the final rating model (Person 1).

    uvicorn app.api:app --reload        # then open http://127.0.0.1:8000/docs

Endpoints:
    GET  /health              model version and test metrics
    POST /predict             one listing -> predicted rating
    POST /predict/batch       list of listings -> predictions, same order
    POST /predict/batch-csv   CSV upload -> CSV with a predicted_rating column

The model is loaded once at startup with src.models.load_model(). Features are
built with src.features.listing_to_features(), the same code used for training,
so there is no feature logic in this file.
"""
from __future__ import annotations

import io
import json
from contextlib import asynccontextmanager
from typing import Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.features import CATEGORIES, LISTING_COLUMNS, MIN_RATINGS, listing_to_features
from src.models import MODEL_CARD_PATH, MODEL_VERSION, load_model

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["model"] = load_model()
    STATE["card"] = (json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
                     if MODEL_CARD_PATH.exists() else {})
    yield
    STATE.clear()


app = FastAPI(title="Amazon Rating Predictor", version="1.0", lifespan=lifespan,
              description="Predicts a product's average star rating (1-5) from its listing.")


class Listing(BaseModel):
    """One product listing, in plain fields a user can type."""
    title: str = Field(..., examples=["Wireless Earbuds, Bluetooth 5.3, 40H Playtime"])
    store: str = Field(..., examples=["Anker"])
    category: Literal["All_Beauty", "Industrial_and_Scientific",
                      "Musical_Instruments", "Toys_and_Games"] = Field(..., examples=["All_Beauty"])
    main_category: Optional[str] = Field(None, examples=["All Beauty"])
    price: Optional[float] = Field(None, ge=0, examples=[24.99])
    price_is_from: bool = Field(False, examples=[False])
    rating_number: int = Field(..., ge=MIN_RATINGS, examples=[120],
                               description=f"number of ratings, at least {MIN_RATINGS}")
    n_features: int = Field(0, ge=0, examples=[5], description="bullet points")
    n_description: int = Field(0, ge=0, examples=[2], description="description paragraphs")
    n_categories: int = Field(0, ge=0, examples=[3])
    n_details: int = Field(0, ge=0, examples=[8])


class Prediction(BaseModel):
    predicted_rating: float
    model_version: str


def _predict(listings: pd.DataFrame) -> np.ndarray:
    """Listings -> ratings clipped to 1-5 and rounded to 2 decimals."""
    try:
        X = listing_to_features(listings)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    preds = STATE["model"].predict(X)
    return np.round(np.clip(preds, 1, 5), 2)


def _frame(items: list[Listing]) -> pd.DataFrame:
    return pd.DataFrame([i.model_dump() for i in items], columns=LISTING_COLUMNS)


@app.get("/health")
def health():
    card = STATE.get("card", {})
    return {"status": "ok",
            "model_version": card.get("model_version", MODEL_VERSION),
            "test_rmse": card.get("test_rmse"),
            "test_mae": card.get("test_mae"),
            "test_r2": card.get("test_r2"),
            "categories": CATEGORIES}


@app.post("/predict", response_model=Prediction)
def predict(listing: Listing):
    rating = float(_predict(_frame([listing]))[0])
    return Prediction(predicted_rating=rating, model_version=MODEL_VERSION)


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(listings: list[Listing]):
    if not listings:
        raise HTTPException(status_code=422, detail="send at least one listing")
    return [Prediction(predicted_rating=float(r), model_version=MODEL_VERSION)
            for r in _predict(_frame(listings))]


@app.post("/predict/batch-csv")
async def predict_batch_csv(file: UploadFile = File(...)):
    """Upload a CSV with the listing columns (see app/sample_products.csv).
    Returns the same CSV with a predicted_rating column added."""
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"could not read CSV: {e}")
    if df.empty:
        raise HTTPException(status_code=422, detail="CSV has no rows")
    df["predicted_rating"] = _predict(df)
    out = io.StringIO()
    df.to_csv(out, index=False)
    out.seek(0)
    return StreamingResponse(iter([out.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=predictions.csv"})
